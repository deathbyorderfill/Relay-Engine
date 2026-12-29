"""numpy reference of the DFlash2 block drafter on NemoChonk target taps (own code; maths from the checkpoint's config and
the earlier DFlash2 reference). Measures per-slot draft accuracy against the real next tokens, for tap/conv variants.
usage: dflash_ref.py <taps dir (R{b}.bin from nemo-taps)> <ids file> <n tokens> [positions]
env: DF_TAP=mix|read|mean   DF_CONV=new|old (tap 0 = current row | tap 0 = oldest)   DF_L4=full|window   DF_BLOCK=16"""
import os, sys, json, struct, numpy as np
from wts import Wts, bf16_round as bf16

DR = os.path.expanduser("~/relay/weights/NemoChonk-Nano-95B-A7B-DFlash2")
cfg = json.load(open(f"{DR}/config.json")); dc = cfg["dflash_config"]
D, HD, H, HKV, EPS = cfg["hidden_size"], cfg["head_dim"], cfg["num_attention_heads"], cfg["num_key_value_heads"], np.float32(cfg["rms_norm_eps"])
GS, KS, MASK, TL = dc["conv_group_size"], dc["conv_kernel_size"], dc["mask_token_id"], dc["target_layer_ids"]
G = D // GS
TAP, CONV, L4 = os.environ.get("DF_TAP", "mix"), os.environ.get("DF_CONV", "new"), os.environ.get("DF_L4", "full")
BLOCK = int(os.environ.get("DF_BLOCK", "16"))

class ST:
    def __init__(self, p):
        self.f = open(p, "rb"); n, = struct.unpack("<Q", self.f.read(8)); self.h = json.loads(self.f.read(n)); self.base = 8 + n
    def __call__(self, k):
        v = self.h[k]; a, b = v["data_offsets"]; self.f.seek(self.base + a)
        x = np.frombuffer(self.f.read(b - a), np.uint16).astype(np.uint32) << 16
        return x.view(np.float32).reshape(v["shape"])
dw = ST(f"{DR}/model.safetensors")
W = {k: dw(k) for k in dw.h if k != "__metadata__" and "codebook" not in k}
tw = Wts()

def rms(x, w): return bf16(x / np.sqrt((x * x).mean(-1, keepdims=True) + EPS) * w)
def rope(x, pos):                                     # x [heads, rows, HD], rotate-half
    inv = 1.0 / (cfg["rope_theta"] ** (np.arange(HD // 2, dtype=np.float32) * 2 / HD))
    ph = pos[:, None].astype(np.float32) * inv[None, :]; c, s = np.cos(ph), np.sin(ph)
    a, b = x[..., :HD // 2], x[..., HD // 2:]
    return bf16(np.concatenate([a * c - b * s, b * c + a * s], -1))
DYN = os.environ.get("DF_DYN", "bkg")
def dynview(d):                                       # kernel_projection output [rows, 2*KS*G] -> [rows, 2, KS, G]
    r = d.shape[0]
    if DYN == "bkg": return d.reshape(r, 2, KS, G)
    if DYN == "kbg": return d.reshape(r, KS, 2, G).transpose(0, 2, 1, 3)
    if DYN == "bgk": return d.reshape(r, 2, G, KS).transpose(0, 1, 3, 2)
    if DYN == "gbk": return d.reshape(r, G, 2, KS).transpose(0, 2, 3, 1)
    if DYN == "gkb": return d.reshape(r, G, KS, 2).transpose(0, 3, 2, 1)
    if DYN == "kgb": return d.reshape(r, KS, G, 2).transpose(0, 3, 1, 2)
def conv(x, dyn, base, br):                           # x [rows, D]; dyn [rows, 2, KS, G]; base [2, KS, D]
    y = np.zeros_like(x)
    for j in range(KS):
        k = bf16(base[br, j][None, :] + np.repeat(dyn[:, br, j], GS, axis=1))
        jj = j if CONV == "new" else KS - 1 - j       # which row offset tap j reads
        sh = np.zeros_like(x); sh[jj:] = x[:len(x) - jj] if jj else x
        y += sh * k
    return bf16(y)
def lin(x, n): return bf16(x @ W[n].T)

def taps_for(R):                                      # R [m, 3, D]
    if TAP == "mean": return bf16(R.mean(1))
    aa = bf16(1 / (1 + np.exp(-tw.f("wide_residual_readout.read_logit"))))
    mix = bf16(aa[0] * R[:, 0] + aa[1] * R[:, 1] + aa[2] * R[:, 2])
    if TAP == "readnw": return rms(mix, np.float32(1))
    return mix if TAP == "mix" else rms(mix, tw.f("norm.weight"))

def run(tapdir, ids, n, positions):
    SH = int(os.environ.get("DF_SHIFT", "0"))
    T = np.concatenate([taps_for(np.fromfile(f"{tapdir}/R{max(0, b - SH)}.bin", np.float32).reshape(-1, 3, D)[:n]) for b in TL], 1)
    proj = rms(bf16(T @ W["fc.weight"].T), W["hidden_norm.weight"])        # [n, D] context features
    ctxK, ctxV = [], []
    for l in range(cfg["num_hidden_layers"]):
        p = f"layers.{l}.self_attn."
        k = lin(proj, p + "k_proj.weight").reshape(n, HKV, HD).transpose(1, 0, 2)
        k = rms(k, W[p + "k_norm.weight"]); v = lin(proj, p + "v_proj.weight").reshape(n, HKV, HD).transpose(1, 0, 2)
        if l not in cfg.get("no_rope_layers", []): k = rope(k, np.arange(n))
        ctxK.append(k); ctxV.append(v)
    emb = tw.f("tok_embeddings.weight"); head = tw.f("output.weight"); acc = np.zeros(BLOCK - 1); cnt = 0
    # target greedy next-token at every position (final readout of block 39)
    R39 = np.fromfile(f"{tapdir}/R39.bin", np.float32).reshape(-1, 3, D)[:n]
    aa = bf16(1 / (1 + np.exp(-tw.f("wide_residual_readout.read_logit"))))
    hf = rms(bf16(aa[0] * R39[:, 0] + aa[1] * R39[:, 1] + aa[2] * R39[:, 2]), tw.f("norm.weight"))
    tgt = np.concatenate([(hf[i:i + 64] @ head.T).argmax(-1) for i in range(0, n, 64)])     # tgt[q] = prediction for token q+1
    global TGT_ACC; TGT_ACC = float((tgt[:-1] == np.array(ids[1:n])).mean())
    for p0 in positions:                                    # pending token = ids[p0], context = rows < p0
        x = bf16(emb[[ids[p0]] + [MASK] * (BLOCK - 1)])
        pos = np.arange(p0, p0 + BLOCK)
        for l in range(cfg["num_hidden_layers"]):
            b = f"layers.{l}."; full = cfg["layer_types"][l] == "full_attention"
            lo = 0 if (full and L4 == "full") else max(0, p0 - (cfg["sliding_window"] - 1))
            res = x; h = rms(x, W[b + "input_layernorm.weight"])
            dyn = dynview(lin(h, b + "attention_conv.kernel_projection.weight"))
            h = conv(h, dyn, W[b + "attention_conv.base_kernel"], 0)
            pa = b + "self_attn."
            q = rms(lin(h, pa + "q_proj.weight").reshape(BLOCK, H, HD).transpose(1, 0, 2), W[pa + "q_norm.weight"])
            k = rms(lin(h, pa + "k_proj.weight").reshape(BLOCK, HKV, HD).transpose(1, 0, 2), W[pa + "k_norm.weight"])
            v = lin(h, pa + "v_proj.weight").reshape(BLOCK, HKV, HD).transpose(1, 0, 2)
            if l not in cfg.get("no_rope_layers", []): q, k = rope(q, pos), rope(k, pos)
            K = np.concatenate([ctxK[l][:, lo:p0], k], 1); V = np.concatenate([ctxV[l][:, lo:p0], v], 1)
            K = np.repeat(K, H // HKV, 0); V = np.repeat(V, H // HKV, 0)
            s = q @ K.transpose(0, 2, 1) / np.sqrt(HD); s -= s.max(-1, keepdims=True); e = np.exp(s); a = e / e.sum(-1, keepdims=True)
            o = bf16((a @ V).transpose(1, 0, 2).reshape(BLOCK, H * HD))
            x = bf16(res + conv(lin(o, pa + "o_proj.weight"), dyn, W[b + "attention_conv.base_kernel"], 1))
            res = x; h = rms(x, W[b + "post_attention_layernorm.weight"])
            dyn = dynview(lin(h, b + "mlp_conv.kernel_projection.weight"))
            h = conv(h, dyn, W[b + "mlp_conv.base_kernel"], 0)
            g = lin(h, b + "mlp.gate_proj.weight"); u = lin(h, b + "mlp.up_proj.weight")
            m = lin(bf16(g / (1 + np.exp(-g)) * u), b + "mlp.down_proj.weight")
            x = bf16(res + conv(m, dyn, W[b + "mlp_conv.base_kernel"], 1))
        hh = rms(x[1:], W["norm.weight"])
        pred = (hh @ head.T).argmax(-1)
        truth = np.array(ids[p0 + 1:p0 + BLOCK]) if os.environ.get("DF_TRUTH", "target") == "text" else tgt[p0:p0 + BLOCK - 1]
        ok = pred[:len(truth)] == truth
        acc[:len(ok)] += ok; cnt += 1
    return acc / cnt

if __name__ == "__main__":
    tapdir, idf, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
    ids = [int(t) for t in open(idf).read().replace("\n", " ").replace(",", " ").split()][:n]
    positions = list(range(64, n - BLOCK, max(1, (n - BLOCK - 64) // int(sys.argv[4] if len(sys.argv) > 4 else 24))))
    a = run(tapdir, ids, n, positions)
    print(f"TAP={TAP} CONV={CONV} DYN={DYN}: slot accuracy s0..s5 " + " ".join(f"{x * 100:.1f}" for x in a[:6]) +
          f"   ~{1 + np.cumprod(a).sum():.2f} tok/round greedy   (target top-1 vs real text {TGT_ACC * 100:.1f}%)")
