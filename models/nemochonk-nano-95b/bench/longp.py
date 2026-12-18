"""Long-prompt probe: prefill time for prompts of roughly N tokens (distinct text so nothing is cached), plus a recall check."""
import json, sys, time, random, urllib.request
URL = "http://127.0.0.1:30001/v1/chat/completions"
random.seed(7)
words = "river stone lantern orchard copper winter harbor violin meadow granite ember falcon cedar marble thunder willow saddle compass anchor velvet".split()
def doc(n_tok, tag):
    out = []; i = 0
    while len(out) * 1.35 < n_tok:
        i += 1
        out.append(f"Record {tag}-{i}: the {random.choice(words)} {random.choice(words)} was moved to shelf {random.randint(1, 999)} by clerk {random.choice(words)}.")
    k = len(out) // 3
    out.insert(k, f"Record {tag}-SECRET: the passcode for the vault is {tag}7391.")
    return "\n".join(out)
for n in [int(x) for x in sys.argv[1:]]:
    tag = f"Q{n}"
    body = {"messages": [{"role": "user", "content": doc(n, tag) + "\n\nWhat is the passcode for the vault? Answer with the passcode only."}], "max_tokens": 200, "temperature": 0, "reasoning_effort": "low"}
    t0 = time.time()
    r = json.load(urllib.request.urlopen(urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=3600))
    u, t = r["usage"], r["tensorfold"]
    print(f"prompt {u['prompt_tokens']:6d} tok  prefill {t['prefill_s']:7.2f}s = {u['prompt_tokens'] / t['prefill_s']:6.0f} tok/s  decode {u['completion_tokens']} tok in {t['decode_s']:.2f}s  answer: {r['choices'][0]['message']['content']!r} (expect {tag}7391)", flush=True)
