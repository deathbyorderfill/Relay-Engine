"""Teacher-forced accuracy of the MTP head under the open wiring choices (which hidden feeds step 1 / steps 2-3)."""
import numpy as np, tk
from nemo_ref import Model
text = ("The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris, France. It is named after the engineer "
        "Gustave Eiffel, whose company designed and built the tower from 1887 to 1889. Locally nicknamed La dame de fer, it was "
        "constructed as the centerpiece of the 1889 World's Fair.")
ids = [1] + tk.enc(text); T = len(ids); print(T, "tokens", flush=True)
m = Model()
h = m.forward(ids); mix = m.last_mix
am = lambda hh: np.argmax(m.logits(hh), 1)
print("backbone next-token acc:", (am(h)[:-1] == np.array(ids[1:])).mean(), flush=True)
nxt = ids[1:]                                        # token at q+1 for q = 0..T-2
for name, h0 in (("post-norm", h), ("pre-norm", mix)):
    m.att.pop("mtp", None)
    h1, r1 = m.mtp(nxt, h0[:-1], raw=True)           # fills the MTP cache with real entries for positions 0..T-2
    p1 = am(h1)                                       # predicts token q+2
    print(f"step1 [{name}] acc:", (p1[:-1] == np.array(ids[2:])).mean(), flush=True)
    for fb, hfb in (("fb post-norm", h1), ("fb pre-norm", r1)):
        # step 2 at position q+1: input (emb[tok q+2], step-1 output of q), context = real entries 0..q + own
        n2 = T - 3
        h2, r2 = m.mtp(ids[2:2 + n2], hfb[:n2], ctx=[q + 1 for q in range(n2)], raw=True)
        p2 = am(h2)                                   # predicts token q+3
        print(f"   step2 [{fb}] acc:", (p2 == np.array(ids[3:3 + n2])).mean(), flush=True)
        n3 = T - 4
        h3 = m.mtp(ids[3:3 + n3], (h2 if fb == "fb post-norm" else r2)[:n3], ctx=[q + 1 for q in range(n3)])
        print(f"   step3 [{fb}] acc:", (am(h3) == np.array(ids[4:4 + n3])).mean(), flush=True)
