#!/usr/bin/env python3
"""GPU GPTQ/Hessian calibration for all 376 NemoChonk-Flash-422B H16-LM3-Dual-G32 (3.25 bpw) trunk matrices!
Usage:
  run_gptq_lm3.py --selftest
  run_gptq_lm3.py <raw_bf16_dir> <act_dir> <out_safetensors> [--rtn <rtn_lm3.safetensors>] [--damp 0.01] [--rm-act]
"""
import collections, ctypes, json, math, mmap, os, struct, sys, time
import numpy as np

DIR = os.path.dirname(os.path.abspath(__file__))
LIB = ctypes.CDLL(os.path.join(DIR, "libgptq_lm3_gpu.so"))
LIB.lm3_prep_hessian_from_bf16.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int, ctypes.c_double, ctypes.c_int, ctypes.c_void_p]
LIB.lm3_prep_hessian_from_bf16.restype = ctypes.c_int
LIB.lm3_get_U_perm.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
LIB.lm3_get_U_perm.restype = ctypes.c_int
LIB.lm3_gptq_quant_bf16.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
LIB.lm3_gptq_quant_bf16.restype = ctypes.c_int
LIB.lm3_eval_hess_err.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
LIB.lm3_eval_hess_err.restype = ctypes.c_int
LIB.lm3_free_hessian.argtypes = []

def write_st(out_path, tensors, meta=None):
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    hdr = {}
    if meta: hdr["__metadata__"] = {str(k): str(v) for k, v in meta.items()}
    off = 0
    for name, dt, sh, buf in tensors:
        nb = buf.nbytes
        hdr[name] = {"dtype": dt, "shape": list(sh), "data_offsets": [off, off + nb]}
        off += nb
    hb = json.dumps(hdr, separators=(",", ":")).encode()
    hb += b" " * ((8 - len(hb) % 8) % 8)
    tmp = out_path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for _, _, _, buf in tensors:
            f.write(memoryview(buf).cast("B"))
    os.replace(tmp, out_path)
    return os.path.getsize(out_path)

class STSingle:
    def __init__(self, path):
        self.f = open(path, "rb")
        hl = struct.unpack("<Q", self.f.read(8))[0]
        self.hdr = json.loads(self.f.read(hl))
        self.base = 8 + hl
        self.mm = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)
    def has(self, k): return k in self.hdr
    def get_bytes(self, k):
        o0, o1 = self.hdr[k]["data_offsets"]
        return memoryview(self.mm)[self.base + o0 : self.base + o1]
    def get_u8(self, k): return np.frombuffer(self.get_bytes(k), dtype=np.uint8).copy()
    def get_f32(self, k): return float(np.frombuffer(self.get_bytes(k), dtype=np.float32)[0])
    def close(self): self.mm.close(); self.f.close()

class STSharded:
    def __init__(self, wdir):
        self.wdir = wdir
        self.single = os.path.isfile(wdir)
        if self.single:
            self.st_one = STSingle(wdir)
            self.wm = None
            self.cache = {}
        else:
            self.st_one = None
            self.wm = json.load(open(f"{wdir}/consolidated.safetensors.index.json"))["weight_map"]
            self.cache = {}
    def get_bf16(self, name):
        if self.single:
            st = self.st_one
        else:
            sh = self.wm[name]
            if sh not in self.cache:
                # Keep only 4 shard mmaps open at a time to avoid page cache bloat
                if len(self.cache) >= 4:
                    old_k, old_st = next(iter(self.cache.items()))
                    old_st.close()
                    del self.cache[old_k]
                self.cache[sh] = STSingle(f"{self.wdir}/{sh}")
            st = self.cache[sh]
        info = st.hdr[name]
        assert info["dtype"] == "BF16", f"{name} dtype {info['dtype']}"
        arr = np.frombuffer(st.get_bytes(name), dtype=np.uint16).copy()
        return arr, tuple(info["shape"])
    def close(self):
        if self.st_one is not None:
            self.st_one.close()
            self.st_one = None
        for st in self.cache.values(): st.close()
        self.cache.clear()

def f32_to_bf16_u16(x):
    u = x.astype(np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)

def bf16_u16_to_f32(u):
    return (u.astype(np.uint32) << 16).view(np.float32)

def selftest():
    print("=== SELFTEST: GPU Cholesky U + LM3 GPTQ Packing & Hessian Error ===", flush=True)
    rng = np.random.default_rng(42)
    T, K, N = 1024, 512, 256
    # Correlated activations so Hessian has strong off-diagonal structure!
    A = rng.standard_normal((T, 64), dtype=np.float32)
    B = rng.standard_normal((64, K), dtype=np.float32)
    X = A @ B + 0.3 * rng.standard_normal((T, K), dtype=np.float32)
    X_bf = np.ascontiguousarray(f32_to_bf16_u16(X))
    Xf = bf16_u16_to_f32(X_bf).astype(np.float64)

    rc = LIB.lm3_prep_hessian_from_bf16(X_bf.ctypes.data, T, K, 0.01, 1, 0)
    assert rc == 0, f"prep failed {rc}"
    U_gpu = np.empty((K, K), dtype=np.float32)
    perm_gpu = np.empty(K, dtype=np.int32)
    LIB.lm3_get_U_perm(U_gpu.ctypes.data, perm_gpu.ctypes.data)

    # Exact numpy reference
    H0 = (Xf.T @ Xf) / T
    H0[np.diag_indices(K)] += 0.01 * np.mean(np.diag(H0))
    Hp = H0[np.ix_(perm_gpu, perm_gpu)]
    L = np.linalg.cholesky(Hp)
    Linv = np.linalg.inv(L)
    Hinv = Linv.T @ Linv
    U_ref = np.linalg.cholesky(Hinv).T.astype(np.float32)
    max_diff = float(np.abs(U_gpu - U_ref).max())
    rel_diff = max_diff / float(np.abs(U_ref).max())
    print(f"  Cholesky U GPU vs NumPy: max_diff={max_diff:.3e}, rel={rel_diff:.3e}", flush=True)
    assert rel_diff < 1e-4, f"Cholesky mismatch: {rel_diff}"

    # Test GPTQ quantization + bit-slicing self-consistency + error vs RTN!
    W = rng.standard_normal((N, K), dtype=np.float32) * 0.05
    W_bf = np.ascontiguousarray(f32_to_bf16_u16(W))
    oc = np.empty((N, (K // 512) * 192), dtype=np.uint8)
    os_ = np.empty((N, K // 32), dtype=np.uint8)
    g = ctypes.c_float(0.0); err_g = ctypes.c_double(0.0)
    rc = LIB.lm3_gptq_quant_bf16(W_bf.ctypes.data, N, K, oc.ctypes.data, os_.ctypes.data, ctypes.byref(g), ctypes.byref(err_g))
    assert rc == 0, f"quant failed {rc}"
    # Re-evaluate packed bit-sliced codes with lm3_eval_hess_err -> MUST match err_g!
    err_check = ctypes.c_double(0.0)
    rc = LIB.lm3_eval_hess_err(W_bf.ctypes.data, oc.ctypes.data, os_.ctypes.data, g.value, N, K, ctypes.byref(err_check))
    assert rc == 0
    ediff = abs(err_g.value - err_check.value) / max(err_g.value, 1e-12)
    print(f"  Bit-sliced pack roundtrip error match: err_g={err_g.value:.6f}, check={err_check.value:.6f} (rel={ediff:.2e})", flush=True)
    assert ediff < 1e-5, f"Pack roundtrip mismatch: {ediff}"

    # Compare against RTN from libflash_upgrades.so!
    lib_up = ctypes.CDLL(os.path.join(DIR, "libflash_upgrades.so"))
    lib_up.up_bf16_to_lm3_dual_g32.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    lib_up.up_bf16_to_lm3_dual_g32.restype = ctypes.c_int
    oc_r = np.empty_like(oc); os_r = np.empty_like(os_)
    g_r = ctypes.c_float(0.0); er = ctypes.c_double(0.0); sg = ctypes.c_double(0.0); cb = ctypes.c_uint64(0)
    assert lib_up.up_bf16_to_lm3_dual_g32(W_bf.ctypes.data, N, K, oc_r.ctypes.data, os_r.ctypes.data, ctypes.byref(g_r), ctypes.byref(er), ctypes.byref(sg), ctypes.byref(cb)) == 0
    err_rtn = ctypes.c_double(0.0)
    assert LIB.lm3_eval_hess_err(W_bf.ctypes.data, oc_r.ctypes.data, os_r.ctypes.data, g_r.value, N, K, ctypes.byref(err_rtn)) == 0
    print(f"  Correlated Hessian test: GPTQ/RTN = {err_g.value / err_rtn.value:.4f} (GPTQ={err_g.value:.4f} vs RTN={err_rtn.value:.4f})", flush=True)
    assert err_g.value < err_rtn.value * 0.70, "Expected strong GPTQ gain on correlated activations!"
    LIB.lm3_free_hessian()
    print("=== SELFTEST PASSED 100%! ===", flush=True)

def main():
    a = sys.argv[1:]
    if "--selftest" in a:
        selftest()
        return
    opt = lambda f, d: a[a.index(f) + 1] if f in a else d
    raw_dir, act_dir, out_st = a[0], a[1], a[2]
    rtn_path = opt("--rtn", "")
    damp = float(opt("--damp", "0.01"))
    rm_act = "--rm-act" in a

    selftest()

    meta = [l.split() for l in open(f"{act_dir}/meta.txt") if l.strip()]
    by_key = collections.defaultdict(list)
    for name, key, k, rows in meta:
        by_key[(key, int(k), int(rows))].append(name)
    # Sort largest K first so any OOM shows immediately, and group nicely
    keys = sorted(by_key.keys(), key=lambda x: (-x[1], x[0]))
    tot_mats = sum(len(v) for v in by_key.values())
    print(f"\n=== FLASH-422B H16-LM3-Dual-G32 GPU GPTQ: {tot_mats} matrices across {len(keys)} hooks (damp={damp}) ===", flush=True)

    st_raw = STSharded(raw_dir)
    st_rtn = STSingle(rtn_path) if rtn_path and os.path.exists(rtn_path) else None

    out_tensors = []
    tot_eg = tot_er = 0.0
    done = 0
    t0 = time.time()

    for hi, (key, K, rows) in enumerate(keys):
        act_path = f"{act_dir}/{key}.act"
        t_h0 = time.time()
        act = np.fromfile(act_path, dtype=np.uint16)
        assert act.size == rows * K, f"{act_path}: size {act.size} != {rows}*{K}"
        rc = LIB.lm3_prep_hessian_from_bf16(act.ctypes.data, rows, K, damp, 1, 0)
        assert rc == 0, f"prep_hessian failed for {key} (rc={rc})"
        del act
        t_h = time.time() - t_h0

        for name in by_key[(key, K, rows)]:
            t_q0 = time.time()
            raw_bf, (N, K2) = st_raw.get_bf16(name)
            assert K2 == K, f"{name}: K={K2} != {K}"
            oc = np.empty((N, (K // 512) * 192), dtype=np.uint8)
            os_ = np.empty((N, K // 32), dtype=np.uint8)
            g = ctypes.c_float(0.0); eg = ctypes.c_double(0.0)
            rc = LIB.lm3_gptq_quant_bf16(raw_bf.ctypes.data, N, K, oc.ctypes.data, os_.ctypes.data, ctypes.byref(g), ctypes.byref(eg))
            assert rc == 0, f"gptq failed on {name} (rc={rc})"

            ratio_s = ""
            if st_rtn and st_rtn.has(f"{name}.lm3codes"):
                er = ctypes.c_double(0.0)
                rc_u8 = st_rtn.get_u8(f"{name}.lm3codes")
                rs_u8 = st_rtn.get_u8(f"{name}.lm3scales")
                rg = st_rtn.get_f32(f"{name}.lm3g")
                assert LIB.lm3_eval_hess_err(raw_bf.ctypes.data, rc_u8.ctypes.data, rs_u8.ctypes.data, rg, N, K, ctypes.byref(er)) == 0
                tot_eg += eg.value; tot_er += er.value
                ratio_s = f"GPTQ/RTN={eg.value/max(er.value,1e-30):.4f}"
            else:
                tot_eg += eg.value

            out_tensors.extend([
                (f"{name}.lm3codes", "U8", [N, (K // 512) * 192], oc),
                (f"{name}.lm3scales", "U8", [N, K // 32], os_),
                (f"{name}.lm3g", "F32", [1], np.array([g.value], dtype=np.float32)),
            ])
            done += 1
            if done <= 12 or done % 20 == 0 or done == tot_mats or K >= 8192:
                print(f"[{done:3d}/{tot_mats}] {name:46s} [{N:5d}x{K:5d}] {ratio_s} (H={t_h:.2f}s q={time.time()-t_q0:.2f}s tot={time.time()-t0:.0f}s)", flush=True)
            t_h = 0.0

        LIB.lm3_free_hessian()
        if rm_act:
            try: os.remove(act_path)
            except OSError: pass

    st_raw.close()
    if st_rtn: st_rtn.close()
    sz = write_st(out_st, out_tensors, {
        "format": "relay-flash-upgrade-trunk-h16-lm3-dual-g32-gptq",
        "damp": str(damp),
        "gptq_over_rtn": f"{tot_eg/max(tot_er,1e-30):.5f}" if tot_er > 0 else "n/a",
    })
    print(f"\n=== GPTQ LM3 COMPLETE in {time.time()-t0:.1f}s ===", flush=True)
    print(f"  Output: {out_st} ({sz/1024**3:.2f} GiB, {done} matrices)", flush=True)
    if tot_er > 0:
        print(f"  Aggregate Hessian Error GPTQ / RTN = {tot_eg/tot_er:.4f} ({(1.0 - tot_eg/tot_er)*100:.1f}% error reduction!)", flush=True)

if __name__ == "__main__":
    main()
