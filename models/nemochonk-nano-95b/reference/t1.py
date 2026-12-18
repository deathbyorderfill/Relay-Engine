import sys, time, numpy as np
from nemo_ref import Model
import tk
text = sys.argv[1] if len(sys.argv) > 1 else "The capital of France is"
ids = [1] + tk.enc(text)
print(ids, [tk.dec([i]) for i in ids])
m = Model(); t0 = time.time()
h = m.forward(ids, verbose=True)
lg = m.logits(h)
for p in range(len(ids)):
    top = np.argsort(-lg[p])[:5]
    pr = np.exp(lg[p] - lg[p].max()); pr /= pr.sum()
    print(p, repr(tk.dec([ids[p]])), '->', [(tk.dec([int(i)]), round(float(pr[i]), 3)) for i in top])
print("time", time.time() - t0)
