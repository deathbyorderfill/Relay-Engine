import numpy as np, tk
from nemo_ref import Model
ids = [1] + tk.enc("The capital of France is")
m = Model()
h = m.forward(ids)
t1 = int(np.argmax(m.logits(h[-1:])[0])); print("main:", repr(tk.dec([t1])), flush=True)
hm = m.mtp(ids[1:] + [t1], h)
drafts = []; hk = hm[-1:]
for k in range(3):
    lg = m.logits(hk)[0]; t = int(np.argmax(lg)); pr = np.exp(lg - lg.max()); pr /= pr.sum()
    drafts.append(t); print("draft", k + 1, repr(tk.dec([t])), round(float(pr[t]), 3), flush=True)
    if k < 2: hk = m.mtp([t], hk)
# what the backbone really says
real = []; cur = t1
for k in range(3):
    hh = m.forward([cur]); cur = int(np.argmax(m.logits(hh)[0])); real.append(cur)
print("drafts:", repr(tk.dec(drafts)), drafts); print("real:  ", repr(tk.dec(real)), real)
