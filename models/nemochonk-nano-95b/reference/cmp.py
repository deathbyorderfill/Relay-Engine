"""Compare engine taps (R after each block) with the numpy reference. usage: cmp.py <tapdir> <ids csv> <nblocks>"""
import sys, numpy as np
from nemo_ref import Model
d, ids, nb = sys.argv[1], [int(x) for x in sys.argv[2].split(',')], int(sys.argv[3])
m = Model(); m.blocks = m.blocks[:nb]
taps = {}
m.forward(ids, taps=taps)
for bi in range(nb):
    ref = taps[f"b{bi}.R"].reshape(len(ids), -1)
    got = np.fromfile(f"{d}/R{bi}.bin", dtype=np.float32).reshape(len(ids), -1)
    err = np.abs(got - ref)
    rel = err.max() / (np.abs(ref).max() + 1e-9)
    cos = (got * ref).sum() / np.sqrt((got * got).sum() * (ref * ref).sum())
    print(f"block {bi:2d} {m.blocks[bi]['mixer']}/{m.blocks[bi]['ffn']:5s} max|err| {err.max():.5f}  rel {rel:.2e}  mean|err| {err.mean():.2e}  cos {cos:.7f}  exact {100*(got==ref).mean():.1f}%")
