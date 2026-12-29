"""GPU-accelerated NVFP4 GPTQ with exact intra-group GPTQ-aware E4M3 scale search + group-level Hessian ordering.
usage: run_gptq_gpu.py <weights dir> <capture dir> <out dir> [--mode 2] [--grp-order 1] [--damp 0.01] [--only substr] [--test]"""
import os, sys, json, struct, time, ctypes, numpy as np
from collections import defaultdict
sys.path.insert(0, os.path.expanduser("~/relay/demobuilds/nemochonk/models/nemochonk-nano-95b/tools"))
import gptq4

LIB = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), "libgptq4_gpu.so"))
LIB.gptq4_gpu_run.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_int,
    ctypes.c_void_p, ctypes.c_void_p,
]
LIB.gptq4_gpu_run.restype = ctypes.c_int

def prep_hessian(H_raw, damp, grp_order):
    k = H_raw.shape[0]
    H0 = H_raw.astype(np.float64).copy()
    dead = np.diag(H0) == 0
    H0[dead, dead] = 1.0
    H0[np.diag_indices(k)] += damp * np.mean(np.diag(H0))
    ng = k // 16
    if grp_order:
        gscore = np.diag(H0).reshape(ng, 16).sum(1)
        gperm = np.argsort(-gscore).astype(np.int64)
        inv_gperm = np.argsort(gperm).astype(np.int64)
        perm = (gperm[:, None] * 16 + np.arange(16)[None, :]).reshape(-1)
        inv_perm = np.argsort(perm).astype(np.int64)
        H = H0[np.ix_(perm, perm)]
    else:
        gperm = np.arange(ng, dtype=np.int64)
        inv_gperm = gperm
        perm = np.arange(k, dtype=np.int64)
        inv_perm = perm
        H = H0
    L = np.linalg.cholesky(H)
    Linv = np.linalg.inv(L)
    Hinv = Linv.T @ Linv
    U = np.ascontiguousarray(np.linalg.cholesky(Hinv).T.astype(np.float32))
    diagH = np.ascontiguousarray(np.diag(H).astype(np.float32))
    return U, diagH, dead, perm, inv_perm, gperm, inv_gperm

def quant_mat(W, U, diagH, dead, perm, inv_perm, inv_gperm, mode):
    n, k = W.shape
    Wf = W.astype(np.float32).copy()
    Wf[:, dead] = 0.0
    amax = float(np.abs(Wf).max())
    g = np.float32(2.0 ** np.ceil(np.log2(amax / (6.0 * 448.0)))) if amax > 0 else np.float32(1.0)
    Wp = Wf[:, perm]
    W_col = np.ascontiguousarray(Wp.T) # [k, n] float32
    codes_col = np.empty((k, n), dtype=np.uint8)
    sc_col = np.empty((k // 16, n), dtype=np.uint8)
    rc = LIB.gptq4_gpu_run(
        W_col.ctypes.data, U.ctypes.data, diagH.ctypes.data,
        n, k, float(g), mode, codes_col.ctypes.data, sc_col.ctypes.data
    )
    assert rc == 0, f"gptq4_gpu_run failed with {rc}"
    # Transpose back to [n, k] and unpermute to original column order
    codes = np.ascontiguousarray(codes_col.T[:, inv_perm])
    sc = np.ascontiguousarray(sc_col.T[:, inv_gperm])
    packed = np.ascontiguousarray((codes[:, 0::2] | (codes[:, 1::2] << 4)).astype(np.uint8))
    return packed, sc, g, codes

def dequant(codes, sc, g):
    n, k = codes.shape
    step = (gptq4.e4m3_val(sc) * g).astype(np.float64) # [n, k/16]
    mags = gptq4.MAGS[codes & 7].astype(np.float64) * np.where(codes & 8, -1.0, 1.0)
    return (mags.reshape(n, k // 16, 16) * step[:, :, None]).reshape(n, k)

def save_st(out_path, name, packed, sc, g):
    hdr = {
        f"{name}.q4codes": ("U8", list(packed.shape), packed.tobytes()),
        f"{name}.q4scales": ("U8", list(sc.shape), sc.tobytes()),
        f"{name}.q4g": ("F32", [1], np.array([g], np.float32).tobytes()),
    }
    meta, blobs, off = {}, [], 0
    for kk, (dt, sh, b) in hdr.items():
        meta[kk] = {"dtype": dt, "shape": sh, "data_offsets": [off, off + len(b)]}
        blobs.append(b); off += len(b)
    h = json.dumps(meta).encode()
    h += b" " * ((8 - len(h) % 8) % 8)
    with open(out_path, "wb") as f:
        f.write(struct.pack("<Q", len(h))); f.write(h)
        for b in blobs: f.write(b)

if __name__ == "__main__":
    a = sys.argv[1:]
    opt = lambda f, d: a[a.index(f) + 1] if f in a else d
    wdir, cdir, out = a[0], a[1], a[2]
    mode = int(opt("--mode", "2"))
    grp_order = int(opt("--grp-order", "1")) != 0
    damp = float(opt("--damp", "0.01"))
    only = opt("--only", "")
    test_only = "--test" in a
    no_err = "--no-err" in a
    st = gptq4.ST(wdir)
    meta = [l.split() for l in open(f"{cdir}/meta.txt") if l.strip()]

    if test_only:
        for name in ["layers.0.attention.wo.weight", "layers.5.attention.wo.weight", "layers.1.ffn.ffn.w1.weight", "layers.1.ffn.ffn.w2.weight", "layers.5.shared_experts.w2.weight"]:
            row = [x for x in meta if x[0] == name][0]
            _, key, k, rows = row[0], row[1], int(row[2]), int(row[3])
            W = st.get(name)
            Hu = np.fromfile(f"{cdir}/{key}.H", np.float32).reshape(k, k)
            H = (np.triu(Hu) + np.triu(Hu, 1).T).astype(np.float64) / max(rows, 1)
            def err(D): return float(((D @ H) * D).sum())
            er = err(gptq4.rtn(W).astype(np.float64) - W)
            res = []
            for m, go, tag in [(0, False, "orig"), (1, True, "m1+go"), (2, True, "m2+go")]:
                t0 = time.time()
                U, dH, dead, perm, inv_perm, gperm, inv_gperm = prep_hessian(H, damp, go)
                t1 = time.time()
                _, sc, g, codes = quant_mat(W, U, dH, dead, perm, inv_perm, inv_gperm, m)
                t2 = time.time()
                Q = dequant(codes, sc, g)
                e = err(Q - W)
                res.append(f"{tag}={e/er:.4f}({t1-t0:.2f}+{t2-t1:.2f}s)")
            print(f"{name:36s} " + "  ".join(res), flush=True)
        sys.exit(0)

    os.makedirs(out, exist_ok=True)
    # Group matrices by Hessian key so each Cholesky U is computed ONCE!
    by_key = defaultdict(list)
    for name, key, k, rows in meta:
        if only in name and not os.path.exists(f"{out}/{name}.safetensors"):
            by_key[(key, int(k), int(rows))].append(name)
    keys = sorted(by_key.keys(), key=lambda x: -x[1])
    total_mats = sum(len(v) for v in by_key.values())
    print(f"{total_mats} matrices across {len(keys)} unique Hessians (mode={mode}, grp_order={grp_order}, damp={damp})", flush=True)
    t_start = time.time()
    done = 0
    tg = tr = 0.0
    for key, k, rows in keys:
        t0 = time.time()
        Hu = np.fromfile(f"{cdir}/{key}.H", np.float32).reshape(k, k)
        H = (np.triu(Hu) + np.triu(Hu, 1).T).astype(np.float64) / max(rows, 1)
        U, dH, dead, perm, inv_perm, gperm, inv_gperm = prep_hessian(H, damp, grp_order)
        tc = time.time() - t0
        for name in by_key[(key, k, rows)]:
            t1 = time.time()
            W = st.get(name)
            packed, sc, g, codes = quant_mat(W, U, dH, dead, perm, inv_perm, inv_gperm, mode)
            save_st(f"{out}/{name}.safetensors", name, packed, sc, g)
            done += 1
            if no_err:
                if done % 20 == 0 or done == total_mats:
                    print(f"[{done:3d}/{total_mats}] {name:46s} (elapsed={time.time()-t_start:.1f}s)", flush=True)
            else:
                Q = dequant(codes, sc, g)
                D = Q - W.astype(np.float64)
                eg = float(((D @ H) * D).sum())
                Dr = gptq4.rtn(W).astype(np.float64) - W.astype(np.float64)
                er = float(((Dr @ H) * Dr).sum())
                tg += eg; tr += er
                print(f"[{done:3d}/{total_mats}] {name:46s} err/RTN={eg/max(er,1e-30):.4f}  (chol={tc:.1f}s q={time.time()-t1:.2f}s)", flush=True)
            tc = 0.0
    print(f"DONE {done} matrices in {time.time()-t_start:.1f}s | total GPTQ/RTN = {tg/max(tr,1e-30):.4f}", flush=True)
