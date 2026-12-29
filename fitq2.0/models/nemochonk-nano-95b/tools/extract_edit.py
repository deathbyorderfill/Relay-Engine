"""Recover a rank-one residual-direction edit from an edited GGUF against the base checkpoint, and write it as a safetensors
overlay of the edited base tensors (own code). Model: W' = W - alpha * d d^T W for every residual writer (d unit, 3072).
usage: extract_edit.py <base dir> <gguf shard> [<gguf shard> ...] --out <overlay.safetensors>"""
import sys, os, json, struct, re, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gguf_read import Reader

args = sys.argv[1:]; out = args[args.index("--out") + 1]; args = args[:args.index("--out")]
base_dir, shards = args[0], args[1:]

# ---- base safetensors (own parser)
class ST:
    def __init__(self, d):
        self.t = {}
        for f in sorted(x for x in os.listdir(d) if x.endswith(".safetensors")):
            p = os.path.join(d, f); fh = open(p, "rb"); n, = struct.unpack("<Q", fh.read(8)); h = json.loads(fh.read(n))
            for k, v in h.items():
                if k != "__metadata__": self.t[k] = (p, v["dtype"], v["shape"], 8 + n + v["data_offsets"][0], v["data_offsets"][1] - v["data_offsets"][0])
    def raw(self, k):
        p, dt, sh, off, nb = self.t[k]
        with open(p, "rb") as fh: fh.seek(off); b = fh.read(nb)
        return np.frombuffer(b, np.uint8), dt, sh
    def get(self, k):
        b, dt, sh = self.raw(k)
        if dt == "BF16": x = (b.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
        elif dt == "F32": x = b.view(np.float32)
        else: raise NotImplementedError(dt)
        return x.reshape(sh)
base = ST(base_dir)
g = [Reader(s) for s in shards]
def gget(name):
    for r in g:
        if name in r.tensors: return r.get(name)
    raise KeyError(name)
gnames = {n for r in g for n in r.tensors}

writers = sorted([n for n in gnames if re.match(r"blk\.\d+\.(attn_output|ffn_down|ffn_down_shexp|ffn_latent_up)\.weight$", n)],
                 key=lambda n: (int(n.split(".")[1]), n))
cands = [k for k in base.t if re.search(r"(attention\.wo|ffn\.ffn\.w2|shared_experts\.w2|routed_expert_up_proj)\.weight$", k) and k.startswith("layers.")]
print(f"{len(writers)} GGUF residual writers, {len(cands)} base candidates", flush=True)
# ---- pair by content
sig, sub = {}, {}
for k in cands:
    x = base.get(k); sig.setdefault(tuple(x.shape), []).append(k); sub[k] = x[::7].ravel().copy()
pairs = []
used = set()
for n in writers:
    G = gget(n)
    best = None
    for k in sig.get(tuple(G.shape), []):
        if k in used: continue
        gs, bs = G[::7].ravel(), sub[k]
        c = float(np.dot(gs, bs) / (np.linalg.norm(gs) * np.linalg.norm(bs) + 1e-30))
        if best is None or c > best[0]: best = (c, k)
    used.add(best[1]); pairs.append((n, best[1], best[0]))
    print(f"  {n:34s} -> {best[1]:45s} cos {best[0]:.5f}", flush=True)
# ---- direction: top eigenvector of sum of D D^T
M = np.zeros((3072, 3072))
for n, k, _ in pairs:
    D = (gget(n) - base.get(k)).astype(np.float64); M += D @ D.T
w, V = np.linalg.eigh(M)
d = V[:, -1]
print(f"top eigenvalues share: {w[-1] / w.sum():.4f}, next {w[-2] / w.sum():.4f}, median {np.median(w) / w.sum():.2e}")
# ---- per-matrix strength and how much of the difference the rank-one model explains
alphas = []
for n, k, _ in pairs:
    B = base.get(k).astype(np.float64); D = gget(n).astype(np.float64) - B
    u = d @ B; ud = d @ D
    a = -float(ud @ u / (u @ u)); alphas.append(a)
    R = D + a * np.outer(d, u)
    print(f"  {n:34s} alpha {a:7.4f}   |D|/|B| {np.linalg.norm(D) / np.linalg.norm(B):.4f}   residual/|D| {np.linalg.norm(R) / np.linalg.norm(D):.3f}")
alpha = float(np.median(alphas))
print(f"alpha median {alpha:.4f}  (min {min(alphas):.4f}, max {max(alphas):.4f})")
# ---- write overlay: edited base tensors, bf16, same names
hdr, blobs, off = {}, [], 0
for n, k, _ in pairs:
    B = base.get(k).astype(np.float32)
    E = B - alpha * np.outer(d, d @ B).astype(np.float32)
    u = E.view(np.uint32); r = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)       # round to nearest even
    b = r.tobytes(); hdr[k] = {"dtype": "BF16", "shape": list(E.shape), "data_offsets": [off, off + len(b)]}; blobs.append(b); off += len(b)
hdr["__metadata__"] = {"edit": "rank-one residual direction removal recovered from AtomicChat Uncensored Q4_K_M GGUF", "alpha": f"{alpha:.6f}"}
h = json.dumps(hdr).encode(); h += b" " * ((8 - len(h) % 8) % 8)
with open(out, "wb") as f:
    f.write(struct.pack("<Q", len(h))); f.write(h)
    for b in blobs: f.write(b)
np.save(os.path.splitext(out)[0] + "_dir.npy", d.astype(np.float32))
print("wrote", out, f"{off / 1e9:.2f} GB")
