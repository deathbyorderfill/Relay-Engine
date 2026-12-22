"""Small reference encoder for the Glimmer tokenizer.json (regex split + byte-level BPE with whole-piece lookup), used to make test vectors."""
import json, regex, sys
class Tok:
    def __init__(s, d):
        j = json.load(open(f'{d}/tokenizer.json')); m = j['model']; s.v = m['vocab']
        s.r = {tuple(x if isinstance(x, list) else x.split(' ')): i for i, x in enumerate(m['merges'])}
        s.rx = regex.compile(j['pre_tokenizer']['pretokenizers'][0]['pattern']['Regex']); s.a = {t['content']: t['id'] for t in j['added_tokens']}
        s.ax = regex.compile('|'.join(regex.escape(k) for k in sorted(s.a, key=len, reverse=True)))
        bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256)); cs = bs[:]; n = 0
        for b in range(256):
            if b not in bs: bs.append(b); cs.append(256 + n); n += 1
        s.b = dict(zip(bs, map(chr, cs))); s.inv = {i: t for t, i in s.v.items()}; s.ub = {c: b for b, c in s.b.items()}; s.ia = {i: t for t, i in s.a.items()}
    def piece(s, p):
        w = ''.join(s.b[x] for x in p.encode())
        if w in s.v: return [s.v[w]]
        w = list(w)
        while len(w) > 1:
            c = min(((s.r.get((w[i], w[i + 1]), 1 << 60), i) for i in range(len(w) - 1)))
            if c[0] == 1 << 60: break
            a, b = w[c[1]], w[c[1] + 1]; o = []; i = 0
            while i < len(w):
                if i + 1 < len(w) and w[i] == a and w[i + 1] == b: o.append(a + b); i += 2
                else: o.append(w[i]); i += 1
            w = o
        return [s.v[x] for x in w]
    def plain(s, t): return [i for m in s.rx.finditer(t) for i in s.piece(m.group())]
    def enc(s, t):
        o = []; p = 0
        for m in s.ax.finditer(t): o += s.plain(t[p:m.start()]) + [s.a[m.group()]]; p = m.end()
        return o + s.plain(t[p:])
    def dec(s, ids): return b''.join(s.ia[i].encode() if i in s.ia else bytes(s.ub[c] for c in s.inv[i]) for i in ids).decode(errors='replace')
