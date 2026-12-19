"""Throughput probe for the NemoChonk server: single stream per task, then N concurrent streams."""
import json, sys, time, threading, urllib.request
import os
URL = "http://127.0.0.1:%s/v1/chat/completions" % os.environ.get("PORT", "30001")
TASKS = {
 "prose": "Write a 300-word essay on why the Roman Empire fell.",
 "code":  "Write a Python class implementing an LRU cache with get and put in O(1), with type hints and a short usage example.",
 "math":  "A train leaves at 9:15 and travels 240 km at 80 km/h, stops 25 minutes, then travels 150 km at 100 km/h. When does it arrive? Show the steps.",
}
def run(prompt, max_tokens=400, temperature=0.0, effort="low"):
    body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens, "temperature": temperature, "reasoning_effort": effort}
    t0 = time.time()
    r = json.load(urllib.request.urlopen(urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=1800))
    r["wall"] = time.time() - t0
    return r
def line(name, r):
    u, t = r["usage"], r["tensorfold"]
    n = u["completion_tokens"]
    print(f"{name:8s} prompt {u['prompt_tokens']:4d}  gen {n:4d}  prefill {t['prefill_s']:.2f}s  decode {t['decode_s']:.2f}s  {n / max(t['decode_s'], 1e-9):6.1f} tok/s  "
          f"rounds {t['rounds']}  tok/round {n / max(t['rounds'], 1):.2f}  draft accept {t['accepted']}/{t['drafted']}  finish {r['choices'][0]['finish_reason']}", flush=True)
temp = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0
nconc = int(sys.argv[2]) if len(sys.argv) > 2 else 4
out = {}
for k, p in TASKS.items():
    out[k] = run(p, temperature=temp); line(k, out[k])
print(f"--- {nconc} concurrent streams (prose/code/math/prose)")
res = [None] * nconc; names = [list(TASKS)[i % 3] for i in range(nconc)]
def w(i): res[i] = run(TASKS[names[i]], temperature=temp)
t0 = time.time(); th = [threading.Thread(target=w, args=(i,)) for i in range(nconc)]
[t.start() for t in th]; [t.join() for t in th]; wall = time.time() - t0
tot = sum(r["usage"]["completion_tokens"] for r in res)
for i, r in enumerate(res): line(names[i], r)
print(f"aggregate: {tot} tokens in {wall:.1f}s wall = {tot / wall:.1f} tok/s")
json.dump({"single": out, "conc": res}, open(f"tp_t{temp}.json", "w"))
