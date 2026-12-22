"""Long-context, repeatability and agent-loop checks through the Glimmer server. usage: gates.py [longest needle prompt, thousands of tokens]"""
import json, random, re, sys, time, urllib.request
URL = "http://127.0.0.1:30000/v1/chat/completions"
def post(b, t=900): return json.load(urllib.request.urlopen(urllib.request.Request(URL, json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=t))
rnd = random.Random(5); W = "river stone market lantern copper winter harbor signal garden thread mirror engine valley paper orchard cloud bridge candle forest anchor".split()
def filler(n): return "\n".join(f"Entry {i}: the {rnd.choice(W)} {rnd.choice(W)} was moved near the {rnd.choice(W)} on day {rnd.randrange(400)}." for i in range(n))
top = int(sys.argv[1]) if len(sys.argv) > 1 else 100; ok = True
for k in [x for x in (2, 8, 30, 60, 100) if x <= top]:
    n = k * 1000 // 17; codes = [str(rnd.randrange(10**6, 10**7)) for _ in range(3)]; parts = [filler(n // 4) for _ in range(4)]
    doc = parts[0] + f"\nThe vault code of Alder is {codes[0]}.\n" + parts[1] + f"\nThe vault code of Birch is {codes[1]}.\n" + parts[2] + f"\nThe vault code of Cedar is {codes[2]}.\n" + parts[3]
    b = {"messages": [{"role": "user", "content": doc + "\n\nList the vault codes of Alder, Birch and Cedar, in that order, separated by spaces. Nothing else."}], "temperature": 0, "max_tokens": 1500, "reasoning_effort": "low"}
    t = time.time(); r = post(b); w = time.time() - t; r2 = post(b); a = r["choices"][0]["message"]["content"] or ""; s = r["tensorfold"]
    good = all(c in a for c in codes); same = r2["choices"][0]["message"].get("content") == a; ok &= good
    print(f"needle {r['usage']['prompt_tokens']:6} tokens: {'found all' if good else 'MISSED ' + a[:80]!r}, prefill {s['prefill_s']:.1f}s ({r['usage']['prompt_tokens'] / s['prefill_s']:.0f} tok/s), decode {r['usage']['completion_tokens'] / max(s['decode_s'], 1e-9):.0f} tok/s; repeat from cache: {r2['usage']['prompt_tokens_details']['cached_tokens']} cached, same answer {same}", flush=True)
tool = lambda n, d, p: {"type": "function", "function": {"name": n, "description": d, "parameters": {"type": "object", "properties": {k: {"type": "string"} for k in p}, "required": p}}}
T = [tool("list_dir", "List a directory", ["path"]), tool("read_file", "Read a file", ["path"]), tool("write_file", "Replace a file's content", ["path", "content"]), tool("run_tests", "Run the test suite", [])]
def agent(seed, temp):
    fs = {"calc/ops.py": "def add(a, b):\n    return a - b\n\ndef mul(a, b):\n    return a * b\n\ndef clamp(x, lo, hi):\n    return max(lo, max(x, hi))\n", "calc/test_ops.py": "from ops import *\nassert add(2, 3) == 5\nassert mul(4, 5) == 20\nassert clamp(9, 0, 5) == 5\nassert clamp(-1, 0, 5) == 0\nassert clamp(3, 0, 5) == 3\n", "README.md": "calc: small helpers. Tests: calc/test_ops.py\n"}
    def call(n, a):
        if n == "list_dir": p = a.get("path", "").strip("./"); return "\n".join(sorted({f[len(p):].strip("/").split("/")[0] for f in fs if f.startswith(p)})) or "empty"
        if n == "read_file": return fs.get(a.get("path", "").removeprefix("./").lstrip("/"), "error: no such file")
        if n == "write_file": fs[a.get("path", "").removeprefix("./").lstrip("/")] = a.get("content", ""); return "written"
        # the model's code is only pattern-checked, never executed
        s = re.sub(r"\s", "", fs.get("calc/ops.py", "")); bad = [m for m, x in (("add(2,3)", "returna+b" in s or "returnb+a" in s), ("clamp(9,0,5)", bool(re.search(r"max\(lo,min\((x,hi|hi,x)\)\)|min\(hi,max\((x,lo|lo,x)\)\)|max\(min\((x,hi|hi,x)\),lo\)|min\(max\((x,lo|lo,x)\),hi\)", s)) or "ifx<lo" in s)) if not x]
        return "FAILED: " + ", ".join(bad) if bad else "all tests passed"
    m = [{"role": "system", "content": "You are a coding agent. Use the tools. Finish with a short summary once the tests pass."}, {"role": "user", "content": "The tests in this project fail. Find and fix the bugs, then run the tests."}]
    seen, passed, rep = [], False, 0
    for step in range(16):
        r = post({"messages": m, "tools": T, "temperature": temp, "seed": seed, "max_tokens": 3000, "reasoning_effort": "low"}); c = r["choices"][0]["message"]; tc = c.get("tool_calls") or []
        m.append({k: v for k, v in c.items() if k in ("role", "content", "tool_calls", "reasoning")})
        if not tc: return passed, step + 1, rep, r["choices"][0]["finish_reason"]
        for x in tc:
            f = x["function"]; key = f["name"] + f["arguments"]; rep += key in seen[-4:] and f["name"] != "run_tests"; seen.append(key)
            o = call(f["name"], json.loads(f["arguments"] or "{}")); passed = o == "all tests passed" if f["name"] == "run_tests" else passed; m.append({"role": "tool", "tool_call_id": x["id"], "content": o})
    return passed, 16, rep, "step limit"
g = [agent(s, 0.0 if s == 0 else 1.0) for s in range(6)]
for s, x in enumerate(g): print(f"agent run {s}: tests pass {x[0]}, {x[1]} turns, {x[2]} repeated calls, end {x[3]}", flush=True)
print("ALL PASS" if ok and all(x[0] and x[3] == "stop" for x in g) else "SOME FAILED")
