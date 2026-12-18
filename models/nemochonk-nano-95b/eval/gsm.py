"""GSM8K accuracy through the NemoChonk server. usage: gsm.py <n problems> <out json> [concurrency]"""
import json, re, sys, time, threading, urllib.request, pandas as pd
URL = "http://127.0.0.1:30001/v1/chat/completions"
n, out, conc = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 4
# dataset: hf download openai/gsm8k --repo-type dataset --local-dir gsm8k   (kept out of git)
df = pd.read_parquet("gsm8k/main/test-00000-of-00001.parquet").head(n)
num = lambda s: re.sub(r"[,$]", "", s)
gold = [num(a.split("####")[-1].strip()) for a in df["answer"]]
res = [None] * n; lock = threading.Lock(); nxt = [0]
def work():
    while True:
        with lock:
            i = nxt[0]; nxt[0] += 1
        if i >= n: return
        body = {"messages": [{"role": "user", "content": df["question"][i] + "\n\nSolve it, then give the final numeric answer on the last line as: #### <number>"}],
                "max_tokens": 1500, "temperature": 0, "reasoning_effort": "low"}
        try:
            r = json.load(urllib.request.urlopen(urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=1800))
            txt = r["choices"][0]["message"].get("content") or ""
            m = re.findall(r"####\s*\$?(-?[\d,]*\.?\d+)", txt) or re.findall(r"-?[\d,]*\.?\d+", txt)
            pred = num(m[-1]) if m else ""
            try: ok = abs(float(pred) - float(gold[i])) < 1e-6
            except ValueError: ok = False
            res[i] = {"ok": ok, "pred": pred, "gold": gold[i], "tokens": r["usage"]["completion_tokens"], "finish": r["choices"][0]["finish_reason"], "stats": r["tensorfold"]}
        except Exception as e:
            res[i] = {"ok": False, "err": str(e), "gold": gold[i], "tokens": 0, "finish": "error", "stats": {}}
t0 = time.time(); th = [threading.Thread(target=work) for _ in range(conc)]; [t.start() for t in th]; [t.join() for t in th]; wall = time.time() - t0
acc = sum(r["ok"] for r in res); tok = sum(r["tokens"] for r in res)
print(f"GSM8K-{n}: {acc}/{n} = {100 * acc / n:.1f}%   {tok} tokens in {wall:.0f}s = {tok / wall:.1f} tok/s aggregate   length-cut {sum(r['finish'] == 'length' for r in res)}  errors {sum(r['finish'] == 'error' for r in res)}", flush=True)
json.dump(res, open(out, "w"))
