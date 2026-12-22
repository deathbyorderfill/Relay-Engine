#!/usr/bin/env python3
"""NumPy reference for Muse Glimmer 1.5 30B (text), written from the published config and maths. Ground truth for the CUDA port.
Weights: the NVFP4 package, dequantised layer by layer to float32. MLP inputs optionally NVFP4-snapped per token (the trained W4A4
recipe, --a4). Slow; for short prompts.
usage: glimmer_ref.py <model dir> <ids comma list | @file> <out.npz> [--layers N] [--a4 0|1]"""
import sys, json, struct, os, argparse
import numpy as np
ap = argparse.ArgumentParser()
ap.add_argument('dir'); ap.add_argument('ids'); ap.add_argument('out')
ap.add_argument('--layers', type=int, default=52); ap.add_argument('--a4', type=int, default=1)
a = ap.parse_args()
idx = json.load(open(f'{a.dir}/model.safetensors.index.json'))['weight_map']
H = {}
def hdr(f):
    if f not in H:
        with open(f'{a.dir}/{f}', 'rb') as h:
            n = struct.unpack('<Q', h.read(8))[0]; H[f] = (json.loads(h.read(n)), 8 + n)
    return H[f]
def raw(name):
    f = idx[name]; h, base = hdr(f); t = h[name]; o0, o1 = t['data_offsets']
    return np.fromfile(f'{a.dir}/{f}', np.uint8, o1 - o0, offset=base + o0), t['dtype'], t['shape']
def bf(name):
    b, d, s = raw(name); assert d == 'BF16'
    return (b.view(np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(s)
E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], np.float32)
def e4m3_tab():
    t = np.zeros(256, np.float32)
    for i in range(256):
        s = -1. if i & 128 else 1.; e = (i >> 3) & 15; m = i & 7
        t[i] = s * (m / 8 * 2.**-6 if e == 0 else (np.nan if e == 15 and m == 7 else (1 + m / 8) * 2.**(e - 7)))
    return t
from concurrent.futures import ThreadPoolExecutor
POOL = ThreadPoolExecutor(8); AHEAD = ThreadPoolExecutor(1)
PAIR = np.stack([E2M1[np.arange(256) & 15], E2M1[np.arange(256) >> 4]], 1).copy().view(np.float64)[:, 0]   # byte -> two floats
E4M3 = e4m3_tab(); POS = E4M3[1:127]          # positive finite codes, ascending (code i+1)
def fp4(name, rows=None):
    """NVFP4: two codes per byte, low nibble first; fp8 scale per 16; one fp32 scale per tensor."""
    b, _, s = raw(name + '.weight'); sc, _, ss = raw(name + '.weight_scale'); g, _, _ = raw(name + '.weight_scale_2')
    b = b.reshape(s); sc = sc.reshape(ss); g = g.view(np.float32)[0]
    if rows is not None: b = b[rows]; sc = sc[rows]
    w = np.empty((b.shape[0], b.shape[1] * 2), np.float32)
    def part(r):    # 1024 rows at a time: stays in cache, and the chunks run on threads
        x = PAIR[b[r]].view(np.float32).reshape(-1, sc.shape[1], 16); x *= (E4M3[sc[r]] )[:, :, None]; x *= g; w[r] = x.reshape(x.shape[0], -1)
    list(POOL.map(part, [slice(i, i + 1024) for i in range(0, b.shape[0], 1024)]))
    return w
def rbf16(x):
    u = np.asarray(x, np.float32).view(np.uint32).astype(np.uint64)
    r = (u + 0x7fff + ((u >> 16) & 1)) >> 16
    return (r.astype(np.uint32) << 16).view(np.float32)
def snap_e4m3(x):   # nearest, ties to even code; clamp to [2^-9, 448]
    x = np.clip(x, 2.**-9, 448.); i = np.clip(np.searchsorted(POS, x), 1, len(POS) - 1)
    lo, hi = POS[i - 1], POS[i]; mid = (lo + hi) / 2
    up = (x > mid) | ((x == mid) & (((i + 1) & 1) == 0))
    return np.where(up, hi, lo)
LV = np.array([0, .5, 1, 1.5, 2, 3, 4, 6], np.float32); MID = (LV[1:] + LV[:-1]) / 2
def snap4(x):
    """per-token global scale g = amax/2688; per-16 fp8 scale; e2m1 rtne"""
    n, k = x.shape; am = np.maximum(np.abs(x).max(1, keepdims=True), 1e-12); g = am / 2688.
    y = (x / g).reshape(n, k // 16, 16); s = snap_e4m3(np.abs(y).max(2, keepdims=True) / 6.)
    v = np.abs(y) / s; i = np.searchsorted(MID, v.ravel(), side='left')
    tie = (i < 7) & (MID[np.minimum(i, 6)] == v.ravel()); i = np.where(tie & ((i & 1) == 1), i + 1, i)
    q = LV[i].reshape(v.shape) * np.sign(y) * s
    return q.reshape(n, k) * g
def rms(x, eps): return x / np.sqrt((x.astype(np.float64)**2).mean(-1, keepdims=True) + eps).astype(np.float32)
def cnorm(x, w, eps): return rbf16(rms(x, eps) * (1 + w))
def rope(x, pos):   # x [n, h, 128], NeoX halves, theta 5e5
    f = 500000. ** (-np.arange(0, 128, 2) / 128.); ang = np.outer(pos, f); c = np.cos(ang)[:, None].astype(np.float32); s = np.sin(ang)[:, None].astype(np.float32)
    x1, x2 = x[..., :64], x[..., 64:]
    return np.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], -1)
ids = open(a.ids[1:]).read() if a.ids[0] == '@' else a.ids
ids = np.array([int(t) for t in ids.replace(',', ' ').split()]); n = len(ids); pos = np.arange(n)
P = 'model.language_model.'
r = rbf16(rms(rbf16(fp4(P + 'embed_tokens', ids)), 1e-5)); taps = {'embed': r}
ATT = ['self_attn.' + t for t in ('q_proj', 'k_proj', 'v_proj', 'gate_proj', 'o_proj')]; FFN = ['mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj']
fp4_ = fp4
def layer(li): return {f'{P}layers.{li}.{t}': fp4_(f'{P}layers.{li}.{t}') for t in ATT + FFN}
fut = AHEAD.submit(layer, 0)
for li in range(a.layers):
    L = f'{P}layers.{li}.'; A = L + 'self_attn.'; glob = li % 4 == 3
    W = fut.result(); fut = AHEAD.submit(layer, li + 1) if li + 1 < a.layers else None
    fp4 = W.__getitem__
    x = cnorm(r, bf(L + 'input_layernorm.weight'), 1e-5)
    q = (x @ fp4(A + 'q_proj').T).reshape(n, 32, 128); k = (x @ fp4(A + 'k_proj').T).reshape(n, 2, 128); v = rbf16(x @ fp4(A + 'v_proj').T).reshape(n, 2, 128)
    g = rbf16(x @ fp4(A + 'gate_proj').T)
    q = rbf16(rms(rbf16(q), 1e-5) * 3.87); k = rbf16(rms(rbf16(k), 1e-5))
    if not glob: q, k = rbf16(rope(q, pos)), rbf16(rope(k, pos))
    m = np.tril(np.ones((n, n), bool))
    if not glob: m &= ~np.tril(np.ones((n, n), bool), -2048)
    out = np.empty((n, 32, 128), np.float32)
    for h in range(32):
        s = (q[:, h] @ k[:, h // 16].T) / np.sqrt(128.); s = np.where(m, s, -np.inf); s -= s.max(1, keepdims=True); e = np.exp(s); e /= e.sum(1, keepdims=True)
        out[:, h] = e @ v[:, h // 16]
    o = rbf16(rbf16(out.reshape(n, 4096)) * (1 / (1 + np.exp(-g)))) @ fp4(A + 'o_proj').T
    r = rbf16(r + cnorm(rbf16(o), bf(L + 'post_attention_layernorm.weight'), 1e-8)); taps[f'attn{li}'] = r
    x = cnorm(r, bf(L + 'pre_feedforward_layernorm.weight'), 1e-5)
    if a.a4: x = snap4(x)
    gt = rbf16(x @ fp4(L + 'mlp.gate_proj').T); up = rbf16(x @ fp4(L + 'mlp.up_proj').T)
    act = rbf16(rbf16(gt / (1 + np.exp(-gt))) * up)
    if a.a4: act = snap4(act)
    r = rbf16(r + cnorm(rbf16(act @ fp4(L + 'mlp.down_proj').T), bf(L + 'post_feedforward_layernorm.weight'), 1e-8)); taps[f'l{li}'] = r
    print(li, float(np.abs(r).mean()), flush=True)
hn = rbf16(rms(r, 1e-5) * bf(P + 'norm.weight')); taps['hn'] = hn
lg = np.empty((n, 202048), np.float32)
for i in range(0, 202048, 16384): lg[:, i:i + 16384] = hn @ fp4_('lm_head', slice(i, min(202048, i + 16384))).T
lg = 20 * np.tanh(lg * 0.19611613513818404 / 20); taps['logits'] = lg
np.savez(a.out, ids=ids, **taps)
for t in range(max(0, n - 4), n):
    o = np.argsort(-lg[t])[:5]; e = np.exp(lg[t] - lg[t].max()); e /= e.sum(); print(t, ids[t], [(int(i), round(float(e[i]), 3)) for i in o])
