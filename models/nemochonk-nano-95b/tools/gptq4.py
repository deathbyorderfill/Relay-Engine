"""GPTQ for NVFP4 (own code): 16-weight groups with E4M3 scales, power-of-two global scale per matrix, error feedback
through the inverse Hessian of the captured inputs (nemo-capture). Writes <name>.q4codes/.q4scales/.q4g for NEMO_TRUNK4_GPTQ.
usage: gptq4.py <weights dir (overlays applied)> <capture dir> <out dir> [--jobs N] [--damp 0.01] [--only substr]"""
import os, sys, json, struct, time, numpy as np
from multiprocessing import Pool

MAGS = np.array([0, .5, 1, 1.5, 2, 3, 4, 6], np.float32)
def e4m3_code(x):                                     # non-negative float -> E4M3 byte (round to nearest even, saturating 448)
    x = np.minimum(np.asarray(x, np.float32), np.float32(448))
    _, e = np.frexp(x); e = np.maximum(e - 1, -6)       # x = 1.m * 2^e (normal) or subnormal at 2^-6
    step = np.ldexp(np.float32(1), e - 3).astype(np.float32)
    q = np.rint(x / step) * step
    _, e2 = np.frexp(q); e2 = np.maximum(e2 - 1, -6)   # rounding may carry into the next binade
    mant = np.rint(q / np.ldexp(np.float32(1), e2 - 3)).astype(np.int32)
    normal = q >= np.float32(2.0 ** -6)
    code = np.where(normal, ((e2 + 7) << 3) | (mant - 8), np.rint(q / np.float32(2.0 ** -9)).astype(np.int32))
    return code.astype(np.uint8)
def e4m3_val(c):
    c = c.astype(np.int32); e = (c >> 3) & 15; m = c & 7
    return np.where(e == 0, m * np.float32(2.0 ** -9), (8 + m) * np.ldexp(np.float32(1), e - 10)).astype(np.float32)
def q4(v, step):                                      # nearest E2M1 magnitude index for v / step (ties like the GPU: first best)
    st = step if v.ndim == 1 else step[:, None]
    a = np.abs(np.where(st > 0, v / np.where(st > 0, st, 1), 0)).astype(np.float32)
    i = np.abs(a[..., None] - MAGS).argmin(-1)
    return i.astype(np.uint8) | ((v < 0).astype(np.uint8) << 3)

class ST:                                             # safetensors dir, later files override (like the engine's View)
    def __init__(self, d):
        self.t = {}
        for f in sorted(x for x in os.listdir(d) if x.endswith(".safetensors")):
            p = os.path.realpath(os.path.join(d, f)); fh = open(p, "rb"); n, = struct.unpack("<Q", fh.read(8)); h = json.loads(fh.read(n))
            for k, v in h.items():
                if k != "__metadata__": self.t[k] = (p, v["dtype"], v["shape"], 8 + n + v["data_offsets"][0], v["data_offsets"][1] - v["data_offsets"][0])
    def get(self, k):
        p, dt, sh, off, nb = self.t[k]
        with open(p, "rb") as fh: fh.seek(off); b = fh.read(nb)
        assert dt == "BF16", (k, dt)
        return (np.frombuffer(b, np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(sh)

def gptq(W, H, damp, block=128):
    n, k = W.shape; W = W.astype(np.float64).copy(); H = H.astype(np.float64).copy()
    dead = np.diag(H) == 0; H[dead, dead] = 1; W[:, dead] = 0
    H[np.diag_indices(k)] += damp * np.mean(np.diag(H))
    L = np.linalg.cholesky(H); Linv = np.linalg.inv(L); Hinv = Linv.T @ Linv          # H^-1
    U = np.linalg.cholesky(Hinv).T                                                    # upper U with H^-1 = U^T U
    amax = np.abs(W).max(); g = np.float32(2.0 ** np.ceil(np.log2(amax / (6 * 448)))) if amax > 0 else np.float32(1)
    codes = np.zeros((n, k), np.uint8); sc = np.zeros((n, k // 16), np.uint8); Q = np.zeros_like(W)
    for b0 in range(0, k, block):
        b1 = min(b0 + block, k); Wb = W[:, b0:b1].copy(); Eb = np.zeros_like(Wb); Ub = U[b0:b1, b0:b1]
        for j in range(b1 - b0):
            c = b0 + j
            if c % 16 == 0:                                                          # group scale from the current (updated) weights
                a16 = np.abs(Wb[:, j:j + 16]).max(1).astype(np.float32)
                code = e4m3_code(a16 / np.float32(6) / g); sc[:, c // 16] = code
                step = (e4m3_val(code) * g).astype(np.float64)
            w = Wb[:, j]; qc = q4(w.astype(np.float32), step.astype(np.float32)); codes[:, c] = qc
            dq = MAGS[qc & 7].astype(np.float64) * step * np.where(qc & 8, -1, 1); Q[:, c] = dq
            e = (w - dq) / Ub[j, j]; Eb[:, j] = e
            Wb[:, j + 1:] -= np.outer(e, Ub[j, j + 1:])
        W[:, b1:] -= Eb @ U[b0:b1, b1:]
    packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).astype(np.uint8)
    return packed, sc, g, Q

def rtn(W):                                            # the engine's round-to-nearest, for comparison
    n, k = W.shape; amax = np.abs(W).max(); g = np.float32(2.0 ** np.ceil(np.log2(amax / (6 * 448))))
    Wg = W.reshape(n, k // 16, 16); code = e4m3_code(np.abs(Wg).max(-1) / np.float32(6) / g)
    step = (e4m3_val(code) * g)
    qc = q4(Wg.reshape(n * k // 16, 16), step.reshape(-1)).reshape(n, k // 16, 16)
    return (MAGS[qc & 7] * np.where(qc & 8, -1, 1) * step[..., None]).reshape(n, k)

def job(a):
    name, key, k, rows, wdir, cdir, out, damp = a
    t0 = time.time()
    W = ST(wdir).get(name)
    Hu = np.fromfile(f"{cdir}/{key}.H", np.float32).reshape(k, k); H = np.triu(Hu) + np.triu(Hu, 1).T
    H /= max(rows, 1)
    packed, sc, g, Q = gptq(W, H, damp)
    def err(D): return float(np.einsum("ij,jk,ik->", D, H, D))
    e_g, e_r = err(Q - W), err(rtn(W).astype(np.float64) - W)
    hdr = {f"{name}.q4codes": ("U8", list(packed.shape), packed.tobytes()), f"{name}.q4scales": ("U8", list(sc.shape), sc.tobytes()),
           f"{name}.q4g": ("F32", [1], np.array([g], np.float32).tobytes())}
    meta, blobs, off = {}, [], 0
    for kk, (dt, sh, b) in hdr.items(): meta[kk] = {"dtype": dt, "shape": sh, "data_offsets": [off, off + len(b)]}; blobs.append(b); off += len(b)
    h = json.dumps(meta).encode(); h += b" " * ((8 - len(h) % 8) % 8)
    with open(f"{out}/{name}.safetensors", "wb") as f:
        f.write(struct.pack("<Q", len(h))); f.write(h); [f.write(b) for b in blobs]
    return name, e_g, e_r, time.time() - t0

if __name__ == "__main__":
    a = sys.argv[1:]; opt = lambda f, d: a[a.index(f) + 1] if f in a else d
    wdir, cdir, out = a[0], a[1], a[2]; jobs, damp, only = int(opt("--jobs", "6")), float(opt("--damp", "0.01")), opt("--only", "")
    os.makedirs(out, exist_ok=True)
    meta = [l.split() for l in open(f"{cdir}/meta.txt") if l.strip()]
    todo = [(n, kn, int(k), int(r), wdir, cdir, out, damp) for n, kn, k, r in meta if only in n and not os.path.exists(f"{out}/{n}.safetensors")]
    todo.sort(key=lambda x: -x[2])
    print(f"{len(todo)} matrices", flush=True)
    tg = tr = 0
    with Pool(jobs) as p:
        for name, eg, er, dt in p.imap_unordered(job, todo):
            tg += eg; tr += er
            print(f"{name:50s} output error vs RTN {eg / er:6.3f}  ({dt:.0f} s)", flush=True)
    print(f"total output error GPTQ / RTN = {tg / max(tr, 1e-30):.3f}")
