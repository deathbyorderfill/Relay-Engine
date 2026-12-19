#!/usr/bin/env python3
"""Reference vectors for `relay mistral-test <model dir> <vectors.jsonl>`.

Encodes a few hundred varied strings with the pure-Python model of the Tekken tokenizer from Appendix A of
spec/tokenizer_chat.md (copied verbatim below) and writes one {"text", "ids"} object per line. This checks the Rust
port against the spec's own model, not against tiktoken: swap in vectors from the real encoder when available
(same file format).

Usage: python3 make_vectors.py <tekken.json> <out.jsonl> [more text files to sample...]
"""
import json, base64, random, sys, unicodedata

# ---- Appendix A, verbatim ----
WS = {0x9,0xA,0xB,0xC,0xD,0x20,0x85,0xA0,0x1680,0x2028,0x2029,0x202F,0x205F,0x3000} | set(range(0x2000,0x200B))
cat = unicodedata.category
def is_ws(c): return ord(c) in WS
def is_L(c): return cat(c)[0] == 'L'
def is_N(c): return cat(c)[0] == 'N'
def is_U(c): k = cat(c); return k in ('Lu','Lt','Lm','Lo') or k[0] == 'M'
def is_W(c): k = cat(c); return k in ('Ll','Lm','Lo') or k[0] == 'M'
def is_X(c): return c not in '\r\n' and not is_L(c) and not is_N(c)
def is_P(c): return not is_ws(c) and not is_L(c) and not is_N(c)
def run(s, i, f):
    while i < len(s) and f(s[i]): i += 1
    return i
def match_at(s, p):
    n = len(s)
    starts = ([p + 1] if is_X(s[p]) else []) + [p]
    for q in starts:                                   # alt 1: X? U* W+
        ue = run(s, q, is_U)
        for k in range(ue, q - 1, -1):
            we = run(s, k, is_W)
            if we > k: return we
    for q in starts:                                   # alt 2: X? U+ W*
        ue = run(s, q, is_U)
        if ue > q: return run(s, ue, is_W)
    if is_N(s[p]):                                     # alt 3 (alt 4 unreachable)
        cnt = run(s, p, is_N) - p
        return p + ((cnt - 1) % 3) + 1
    for q in ([p + 1] if s[p] == ' ' else []) + [p]:   # alt 5: space? P+ [\r\n/]*
        pe = run(s, q, is_P)
        if pe > q: return run(s, pe, lambda c: c in '\r\n/')
    we = run(s, p, is_ws)
    for k in range(we - 1, p - 1, -1):                 # alt 6: \s*[\r\n]+
        if s[k] in '\r\n': return k + 1
    if we == n: return we                              # alt 7: \s+(?!\S)
    if we - p >= 2: return we - 1
    return we                                          # alt 8: \s+
def pieces(s):
    out, p = [], 0
    while p < len(s):
        e = match_at(s, p); out.append(s[p:e]); p = e
    return out
class Tek:
    def __init__(self, path):
        d = json.load(open(path, 'rb'))
        self.ns = d['config']['default_num_special_tokens']
        inner = d['config']['default_vocab_size'] - self.ns
        self.bytes = [base64.b64decode(x['token_bytes']) for x in d['vocab'][:inner]]
        self.rank = {b: i for i, b in enumerate(self.bytes)}
    def bpe(self, b):
        if b in self.rank: return [self.rank[b]]
        parts = [bytes([x]) for x in b]
        while True:
            best = None
            for i in range(len(parts) - 1):
                r = self.rank.get(parts[i] + parts[i + 1])
                if r is not None and (best is None or r < best[0]): best = (r, i)
            if best is None: break
            i = best[1]; parts[i:i + 2] = [parts[i] + parts[i + 1]]
        return [self.rank[x] for x in parts]
    def enc(self, s):
        return [t + self.ns for pc in pieces(s) for t in self.bpe(pc.encode('utf-8'))]
# ---- end of Appendix A ----

def corpus(rng, files):
    out = [
        "", " ", "\n", "\r\n", "Hello, how are you?", " Hello", "HTMLParser camelCase HELLO", "1234567 12 3.14159",
        "  indented\n\n\tx = 1  \n", "a//b */\n", '{"city": "Paris"}', "日本語のテキスト", "[INST]<s>[THINK]", "🙂 emoji\r\nCRLF",
        "<s>[INST]</s>[/INST][TOOL_CALLS][ARGS][THINK][/THINK][MODEL_SETTINGS]", "e\u0301a\u0308\u0300 \u0300x \u20dd",
        "ǅ ǈ ǋ ǲ ᾈ ʰ ˈ ª º ƻ ǀ Ⅻ ⅓ ² ١٢٣٤٥ ௧௨௩ 〇 〡", "x\u00a0y\u2003z\u3000w\u0085v\u2028u\u2029t\u200bs\ufeffr\u001cq",
        "9" * 1, "9" * 2, "9" * 3, "9" * 4, "9" * 5, "9" * 6, "9" * 7, "9" * 100, "٣" * 7 + "9" * 4, "1,234,567.891011",
        "=" * 2000, " " * 2500, "\n" * 300, "ab" * 900, "é" * 700, "語" * 500, "🙂" * 300, "-=" * 800, "\u200b" * 400, "\t" * 257,
        "a" * 1500, "A" * 1500, "Aa" * 600, "aA" * 600, "x " * 500, " \n" * 200 + "end", "/" * 50 + "\n/\r/",
    ]
    # Random strings over an alphabet that covers every character class of the pattern, with class-dense mixing.
    by_cat = {}
    for cp in list(range(0x3000)) + list(range(0x3040, 0x3100)) + list(range(0x4e00, 0x4e80)) + list(range(0xac00, 0xac40)) + \
              list(range(0xfe00, 0xff70)) + list(range(0x1f600, 0x1f650)) + list(range(0x1d400, 0x1d440)) + list(range(0x10400, 0x10450)):
        if 0xd800 <= cp < 0xe000: continue
        by_cat.setdefault(unicodedata.category(chr(cp)), []).append(chr(cp))
    cats = sorted(by_cat)
    ascii_pool = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789      \n\n\t\r.,;:!?'\"()[]{}<>/\\|_-+=*&^%$#@~`"
    for i in range(260):
        n = rng.choice([1, 2, 3, 5, 8, 13, 30, 60, 120])
        mode = i % 4
        chars = []
        for _ in range(n):
            if mode == 0: chars.append(rng.choice(ascii_pool))
            elif mode == 1: chars.append(rng.choice(by_cat[rng.choice(cats)]))                       # uniform over categories
            elif mode == 2: chars.append(rng.choice(by_cat[rng.choice(cats)]) if rng.random() < 0.3 else rng.choice(ascii_pool))
            else:                                                                                    # runs of one class
                k = rng.choice(["Lu", "Ll", "Lt", "Lm", "Lo", "Mn", "Mc", "Nd", "Nl", "No", "Zs", "Po", "Sm", "Cc", "Cf"])
                chars.append("".join(rng.choice(by_cat[k]) for _ in range(rng.randint(1, 6))))
                if rng.random() < 0.3: chars.append(rng.choice(" \n\r\t/"))
        out.append("".join(chars))
    # Slices of real text (code, prose, JSON).
    for f in files:
        text = open(f, encoding="utf-8", errors="replace").read()
        for _ in range(25):
            a = rng.randrange(max(1, len(text) - 1)); out.append(text[a:a + rng.choice([40, 200, 1000, 4000])])
    return out

def main():
    tek_path, out_path, files = sys.argv[1], sys.argv[2], sys.argv[3:]
    tek, rng = Tek(tek_path), random.Random(20261217)
    texts = corpus(rng, files)
    with open(out_path, "w", encoding="utf-8") as f:
        for t in texts:
            ids = tek.enc(t)
            assert b"".join(tek.bytes[i - tek.ns] for i in ids).decode("utf-8") == t
            f.write(json.dumps({"text": t, "ids": ids}, ensure_ascii=True) + "\n")
    print(f"{len(texts)} vectors ({sum(len(t) for t in texts)} chars) written to {out_path} (unicodedata {unicodedata.unidata_version})")

if __name__ == "__main__":
    main()
