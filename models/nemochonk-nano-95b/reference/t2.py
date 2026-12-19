import sys, time, numpy as np
from nemo_ref import Model
import tk
S = tk.SPECIAL
def chat(user, effort):
    ids = [S['<s>']]
    if effort: ids += [S['[MODEL_SETTINGS]']] + tk.enc('{"reasoning_effort": "%s"}' % effort) + [S['[/MODEL_SETTINGS]']]
    return ids + [S['[INST]']] + tk.enc(user) + [S['[/INST]']]
effort = sys.argv[1] if len(sys.argv) > 1 else "low"
n = int(sys.argv[2]) if len(sys.argv) > 2 else 10
ids = chat("What is 17 + 25? Answer with just the number.", None if effort == "none" else effort)
print(ids, flush=True)
m = Model(); out = []
chunk = ids
for i in range(n):
    h = m.forward(chunk)
    lg = m.logits(h[-1:])[0]
    top = np.argsort(-lg)[:5]; pr = np.exp(lg - lg.max()); pr /= pr.sum()
    print(i, [(tk.dec([int(t)]), round(float(pr[t]), 3)) for t in top], flush=True)
    nxt = int(top[0]); out.append(nxt); chunk = [nxt]
    if nxt == 2: break
print(repr(tk.dec(out)))
