"""Quick test tokenizer for the numpy reference (ASCII-only regex approximation of the tekken pattern)."""
import json, base64, re
from wts import MODEL
_d = json.load(open(MODEL + "/tekken.json"))
NSPEC = _d["config"]["default_num_special_tokens"]
VOC = [base64.b64decode(v["token_bytes"]) for v in _d["vocab"]]
RANK = {b: i for i, b in enumerate(VOC)}
SPECIAL = {s["token_str"]: s["rank"] for s in _d["special_tokens"]}
_pat = re.compile(r"[^\r\nA-Za-z0-9]?[A-Za-z]+|\d{1,3}| ?[^\sA-Za-z0-9]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+")

def _bpe(piece):
    parts = [bytes([b]) for b in piece]
    while len(parts) > 1:
        best, bi = None, -1
        for i in range(len(parts) - 1):
            r = RANK.get(parts[i] + parts[i + 1])
            if r is not None and (best is None or r < best):
                best, bi = r, i
        if best is None:
            break
        parts[bi:bi + 2] = [parts[bi] + parts[bi + 1]]
    return [RANK[p] + NSPEC for p in parts]

def enc(text):
    out = []
    for m in _pat.finditer(text):
        out += _bpe(m.group(0).encode())
    return out

def dec(ids):
    b = b"".join(VOC[i - NSPEC] if i >= NSPEC else ("<%s>" % _d["special_tokens"][i]["token_str"]).encode() for i in ids)
    return b.decode("utf-8", "replace")
