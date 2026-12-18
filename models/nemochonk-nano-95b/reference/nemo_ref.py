"""Plain numpy reference of the NemoChonk Nano text forward (our own code, written from spec/*.md).
Slow and simple on purpose: it is the ground truth the Rust/CUDA engine is checked against.

Processes chunks of tokens layer by layer with persistent state, so prefill and step-by-step decode
go through the same code.  Switches (env):
  NEMO_EXPERT_A8=1/0   MXFP8-quantize expert inputs (Blackwell reference mode) or keep BF16
  NEMO_EXPERT_A8_2=1/0 also re-quantize the post-activation vector before W2
  NEMO_TRUNK_Q8=1/0    FP8 weights+activations on the trunk MXFP8 linears (0 = use raw BF16, for ablation)
  NEMO_KV8=1/0         FP8 round trip of attention K/V
"""
import os, sys, time
import numpy as np
from wts import Wts, bf16_round as bf16, f32

PATTERN = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
EPS = f32(1e-5)
EXPERT_A8 = os.environ.get("NEMO_EXPERT_A8", "1") == "1"
EXPERT_A8_2 = os.environ.get("NEMO_EXPERT_A8_2", "1") == "1"
TRUNK_Q8 = os.environ.get("NEMO_TRUNK_Q8", "1") == "1"
KV8 = os.environ.get("NEMO_KV8", "1") == "1"
TOPK_ATT = 2048
E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], dtype=np.float32)


def sig(x):
    x = np.asarray(x, dtype=np.float32)
    return (f32(1) / (f32(1) + np.exp(-x))).astype(np.float32)


def silu(x):
    return (x / (f32(1) + np.exp(-x))).astype(np.float32)


def e4m3(v):
    """Round-to-nearest-even onto the FP8 E4M3 grid, saturating at +-448."""
    v = np.clip(np.asarray(v, dtype=np.float32), f32(-448), f32(448))
    _, e = np.frexp(v)                                  # |v| = m * 2^e, m in [0.5, 1)
    step = np.ldexp(f32(1), np.maximum(e - 4, -9)).astype(np.float32)
    return (np.rint(v / step) * step).astype(np.float32)


def pow2_ceil(z):
    """Smallest power of two >= z (fp32 bit trick of the spec); 0 -> 0."""
    b = np.asarray(z, dtype=np.float32).view(np.uint32)
    return ((b + np.uint32(0x007FFFFF)) & np.uint32(0x7F800000)).view(np.float32)


def q8(y, group=32):
    """Dynamic power-of-two block FP8 quantization along the last axis; returns dequantized fp32."""
    y = np.asarray(y, dtype=np.float32)
    g = y.reshape(*y.shape[:-1], -1, group)
    amax = np.abs(g).max(-1, keepdims=True)
    s = pow2_ceil(amax * f32(1.0 / 448.0)) if group == 32 else pow2_ceil(amax / f32(448))
    inv = np.where(s == 0, f32(0), f32(1) / np.where(s == 0, f32(1), s)).astype(np.float32)
    return (e4m3(g * inv) * s).reshape(y.shape)


def rmsnorm(x, w):
    x = np.asarray(x, dtype=np.float32)
    var = (x * x).mean(-1, keepdims=True, dtype=np.float32)
    return bf16(x * (f32(1) / np.sqrt(var + EPS)) * w)


def layernorm(x, w, b, eps=f32(1e-6)):
    x = np.asarray(x, dtype=np.float32)
    mu = x.mean(-1, keepdims=True, dtype=np.float32)
    d = x - mu
    var = (d * d).mean(-1, keepdims=True, dtype=np.float32)
    return bf16(d * (f32(1) / np.sqrt(var + eps)) * w + b)


def act(x):
    x = np.asarray(x, dtype=np.float32)
    c = np.maximum(f32(0), f32(16) * np.tanh(x * f32(0.0625)))
    return bf16(c * c)


def softplus(z):
    return np.where(z > 20, z, np.log(f32(1) + np.exp(np.minimum(z, f32(20))))).astype(np.float32)


class Model:
    def __init__(self, w=None):
        self.w = w or Wts()
        self.blocks = []
        i = 0
        while i < len(PATTERN):
            c = PATTERN[i]
            assert c in "M*"
            blk = {"m": i, "mixer": "gdp" if c == "M" else "att", "ffn": "none", "f": None}
            if i + 1 < len(PATTERN) and PATTERN[i + 1] in "-E":
                blk["ffn"] = "dense" if PATTERN[i + 1] == "-" else "moe"
                blk["f"] = i + 1 if PATTERN[i + 1] == "-" else i
                i += 1
            i += 1
            self.blocks.append(blk)
        assert len(self.blocks) == 40
        self.reset()

    def reset(self):
        self.pos = 0
        self.gdp = {}      # block -> dict(conv [3,16896], S [24,64,128])
        self.att = {}      # block or 'mtp' -> dict(K, V, IK lists)

    # ---------- linears ----------
    def lin16(self, name, x):
        return bf16(x @ self.w.f(name, keep=False).T)

    def wq8(self, name):
        W = self.w.f(name + ".weight", keep=False)
        if not TRUNK_Q8:
            return W
        s = self.w.f(name + ".qscale_weight", keep=False)
        o, n = W.shape
        Wb = W.reshape(o, n // 32, 32)
        return (e4m3(Wb / s[:, :, None]) * s[:, :, None]).reshape(o, n)

    def lin8(self, name, x):
        xq = q8(x) if TRUNK_Q8 else x
        return bf16(xq @ self.wq8(name).T)

    # ---------- wide residual ----------
    def read(self, R, logit_name, norm_name):
        a = bf16(sig(self.w.f(logit_name)))
        mix = a[0] * R[:, 0] + a[1] * R[:, 1] + a[2] * R[:, 2]
        return rmsnorm(bf16(mix), self.w.f(norm_name))

    def write(self, R, pfx, u):
        wr = f32(2) * sig(self.w.f(pfx + ".writer.write_logit"))
        ret = f32(1) - f32(0.1) * sig(-self.w.f(pfx + ".writer.discount.retention_logit"))
        return bf16(u[:, None, :] * wr[None, :, None] + R * ret[None, :, None])

    # ---------- GDP mixer ----------
    def gdp_mix(self, key, pfx, x):
        T = x.shape[0]
        H, DK, DV, NH = 24, 128, 64, 3
        st = self.gdp.setdefault(key, {"conv": np.zeros((3, 16896), np.float32), "S": np.zeros((H, DV, DK), np.float32)})
        Wqkvg = np.concatenate([self.w.f(pfx + n + ".weight", keep=False) for n in ("wq", "wk", "wv", "wo_gate")], 0)
        u = bf16(x @ Wqkvg.T)
        del Wqkvg
        raw, gate = u[:, :16896], u[:, 16896:]
        Wab = np.concatenate([self.w.f(pfx + "w_decay.weight"), self.w.f(pfx + "w_beta.weight")], 0)
        ab = bf16(x @ Wab.T)
        a, b = ab[:, :H], ab[:, H:].reshape(T, H, NH)
        Wc = np.concatenate([self.w.f(pfx + n + "_conv1d.weight") for n in ("q", "k", "v")], 0)   # [16896, 4]
        ext = np.concatenate([st["conv"], raw], 0)                                            # [3+T, 16896]
        acc = np.zeros((T, 16896), np.float32)
        for tap in range(4):
            acc += ext[tap:tap + T] * Wc[:, tap]
        y = bf16(silu(acc))
        st["conv"] = ext[-3:].copy()
        q = y[:, :3072].reshape(T, H, DK)
        k = y[:, 3072:12288].reshape(T, H, NH, DK)
        v = y[:, 12288:].reshape(T, H, NH, DV)
        g = -np.exp(self.w.f(pfx + "decay.A_log")) * softplus(a + self.w.f(pfx + "decay.dt_bias"))
        alpha = np.exp(g).astype(np.float32)
        beta = sig(b)
        qh = q * (f32(1) / np.sqrt((q * q).sum(-1, keepdims=True, dtype=np.float32) + f32(1e-6)))
        kh = k * (f32(1) / np.sqrt((k * k).sum(-1, keepdims=True, dtype=np.float32) + f32(1e-6)))
        S = st["S"]
        o = np.empty((T, H, DV), np.float32)
        scale = f32(DK ** -0.5)
        for t in range(T):
            S = S * alpha[t][:, None, None]
            for j in range(NH):
                r = v[t, :, j] - np.einsum("hvk,hk->hv", S, kh[t, :, j])
                S = S + (beta[t, :, j][:, None] * r)[:, :, None] * kh[t, :, j][:, None, :]
            o[t] = np.einsum("hvk,hk->hv", S, qh[t]) * scale
        st["S"] = S.astype(np.float32)
        o = bf16(o.reshape(T, H * DV))
        yy = (o * silu(gate)).reshape(T, H, DV)
        ms = (yy * yy).mean(-1, keepdims=True, dtype=np.float32)
        n = bf16((yy * (f32(1) / np.sqrt(ms + EPS))).reshape(T, H * DV) * self.w.f(pfx + "o_norm.weight"))
        return self.lin16(pfx + "wo.weight", n)

    # ---------- sparse attention ----------
    def att_mix(self, key, pfx, x, fp8_kv=True, ctx=None):
        T = x.shape[0]
        st = self.att.setdefault(key, {"K": [], "V": [], "IK": []})
        W = np.concatenate([self.wq8(pfx + n) for n in ("wq", "wk", "wv")], 0)
        qkv = bf16((q8(x) if TRUNK_Q8 else x) @ W.T)
        q, k, v = qkv[:, :4096].reshape(T, 16, 256), qkv[:, 4096:4352], qkv[:, 4352:4608]
        q_in = layernorm(x, self.w.f(pfx + "indexer.q_input_norm.weight"), self.w.f(pfx + "indexer.q_input_norm.bias"))
        iq = self.lin8(pfx + "indexer.wq_b", q_in).reshape(T, 4, 128)
        kw = bf16(x @ np.concatenate([self.w.f(pfx + "indexer.wk.weight"), self.w.f(pfx + "indexer.weights_proj.weight")], 0).T)
        ik, iw = kw[:, :128], kw[:, 128:132]
        ikn = layernorm(ik, self.w.f(pfx + "indexer.k_norm.weight"), self.w.f(pfx + "indexer.k_norm.bias"))
        iq_t = q8(iq, 128)
        kc = q8(k, 128) if (fp8_kv and KV8) else k
        vc = q8(v, 128) if (fp8_kv and KV8) else v
        ikc = q8(ikn, 128)
        base = len(st["K"])
        if ctx is None:
            st["K"].extend(kc); st["V"].extend(vc); st["IK"].extend(ikc)
        K = np.stack(st["K"]); V = np.stack(st["V"])
        out = np.empty((T, 16, 256), np.float32)
        c_idx = f32(128 ** -0.5 * 4 ** -0.5)
        for i in range(T):
            t = base + i
            if ctx is not None:
                Ks, Vs = np.concatenate([K[:ctx[i]], kc[i:i + 1]]), np.concatenate([V[:ctx[i]], vc[i:i + 1]])
            elif t + 1 <= TOPK_ATT:
                Ks, Vs = K[:t + 1], V[:t + 1]
            else:
                IK = np.stack(st["IK"][:t + 1])
                S = c_idx * (iw[i][:, None] * np.maximum(iq_t[i] @ IK.T, 0)).sum(0)
                sel = np.argpartition(-S, TOPK_ATT - 1)[:TOPK_ATT]
                Ks, Vs = K[sel], V[sel]
            lg = (q[i] @ Ks.T) * f32(0.0625)
            lg = lg - lg.max(-1, keepdims=True)
            p = np.exp(lg); p = p / p.sum(-1, keepdims=True, dtype=np.float32)
            out[i] = p @ Vs
        return self.lin8(pfx + "wo", bf16(out.reshape(T, 4096)))

    # ---------- MoE ----------
    def expert_w(self, pfx, e, which):
        b = self.w.u8(f"{pfx}experts.{e}.{which}.weight")
        s = self.w.u8(f"{pfx}experts.{e}.{which}.weight_scale")
        o, half = b.shape
        codes = np.empty((o, half * 2), np.uint8)
        codes[:, 0::2] = b & 15
        codes[:, 1::2] = b >> 4
        sc = np.ldexp(f32(1), s.astype(np.int32) - 127).astype(np.float32)        # [o, in/32]
        return (E2M1[codes].reshape(o, -1, 32) * sc[:, :, None]).reshape(o, half * 2)

    def routed(self, pfx, x_sc, info=None):
        T = x_sc.shape[0]
        logit = x_sc @ self.w.f(pfx + "gate.weight").T
        score = sig(logit)
        keyv = score + self.w.f(pfx + "router_biases")
        z = self.lin16(pfx + "routed_expert_down_proj.weight", x_sc)
        zq = q8(z) if EXPERT_A8 else z
        y = np.zeros((T, 768), np.float32)
        cache = {}
        for t in range(T):
            ids = np.argsort(-keyv[t], kind="stable")[:10]
            s = score[t, ids]
            wgt = s / s.sum(dtype=np.float32) * f32(3.16)
            if info is not None:
                info.append(ids.tolist())
            for kk, e in enumerate(ids):
                if e not in cache:
                    cache[e] = (self.expert_w(pfx, e, "w1"), self.expert_w(pfx, e, "w2"))
                w1, w2 = cache[e]
                a = act(w1 @ zq[t])
                if EXPERT_A8 and EXPERT_A8_2:
                    a = q8(a)
                y[t] += wgt[kk] * (w2 @ a)
        yn = rmsnorm(bf16(y), self.w.f(pfx + "routed_expert_norm.weight"))
        return self.lin16(pfx + "routed_expert_up_proj.weight", yn)

    def ffn(self, pfx, x):
        return self.lin8(pfx + "w2", act(self.lin8(pfx + "w1", x)))

    # ---------- backbone ----------
    def forward(self, tokens, taps=None, verbose=False):
        """Process a chunk of tokens after everything processed before. Returns final-normed hidden [T, 3072]."""
        tokens = np.asarray(tokens)
        emb, _ = self.w.raw("tok_embeddings.weight")
        e = (emb[tokens].astype(np.uint32) << np.uint32(16)).view(np.float32)
        R = np.repeat(e[:, None, :], 3, axis=1).copy()
        for bi, b in enumerate(self.blocks):
            t0 = time.time()
            m = f"layers.{b['m']}."
            x_mix = self.read(R, m + "attention_connection.reader.read_logit", m + "attention_norm.weight")
            if b["ffn"] == "moe":
                x_sc = self.read(R, m + "shortcut_moe_reader.read_logit", m + "shortcut_moe_pre_norm.weight")
            if b["mixer"] == "gdp":
                mo = self.gdp_mix(bi, m + "attention.", x_mix)
            else:
                mo = self.att_mix(bi, m + "attention.", x_mix)
            R = self.write(R, m + "attention_connection", mo)
            if taps is not None:
                taps[f"b{bi}.mix"] = mo
            if b["ffn"] != "none":
                f = f"layers.{b['f']}."
                x_ffn = self.read(R, f + "ffn_connection.reader.read_logit", f + "ffn_norm.weight")
                if b["ffn"] == "dense":
                    u = self.ffn(f + "ffn.ffn.", x_ffn)
                else:
                    ids = [] if taps is not None else None
                    u = self.routed(m, x_sc, ids) + self.ffn(m + "shared_experts.", x_ffn)
                    if taps is not None:
                        taps[f"b{bi}.ids"] = ids
                R = self.write(R, f + "ffn_connection", u)
                if taps is not None:
                    taps[f"b{bi}.ffn"] = np.asarray(u, dtype=np.float32)
            if taps is not None:
                taps[f"b{bi}.R"] = R.copy()
            if verbose:
                print(f"  block {bi:2d} {b['mixer']}/{b['ffn']:5s} {time.time() - t0:6.2f}s  |R| {np.abs(R).mean():.4f}", file=sys.stderr)
        self.pos += len(tokens)
        aa = bf16(sig(self.w.f("wide_residual_readout.read_logit")))
        self.last_mix = bf16(aa[0] * R[:, 0] + aa[1] * R[:, 1] + aa[2] * R[:, 2])
        return self.read(R, "wide_residual_readout.read_logit", "norm.weight")

    # ---------- MTP head (one plain-residual block: attention + shortcut MoE) ----------
    def mtp(self, next_toks, h, ctx=None, raw=False):
        """Rows at consecutive positions: h [T, 3072] hidden of position q, next_toks[T] the token at q+1.
        Returns the MTP hidden [T, 3072] whose logits predict the token at q+2."""
        emb, _ = self.w.raw("tok_embeddings.weight")
        e = (emb[np.asarray(next_toks)].astype(np.uint32) << np.uint32(16)).view(np.float32)
        x = self.lin8("mtp_linear", np.concatenate([rmsnorm(e, self.w.f("mtp_norm_e.weight")), rmsnorm(h, self.w.f("mtp_norm_h.weight"))], 1))
        L = "mtp_layers.0."
        r0 = x
        a = self.att_mix("mtp", L + "attention.", rmsnorm(r0, self.w.f(L + "attention_norm.weight")), fp8_kv=False, ctx=ctx)
        r1 = bf16(a + r0)
        f = bf16(self.routed(L, rmsnorm(r0, self.w.f(L + "shortcut_moe_pre_norm.weight"))) + self.ffn(L + "shared_experts.", rmsnorm(r1, self.w.f(L + "ffn_norm.weight"))))
        r2 = bf16(f + r1)
        hn = rmsnorm(r2, self.w.f("mtp_norm.weight"))
        return (hn, r2) if raw else hn

    def logits(self, h):
        """fp32 logits for hidden rows h [n, 3072]."""
        out, _ = self.w.raw("output.weight")
        res = np.empty((h.shape[0], out.shape[0]), np.float32)
        CH = 16384
        for a in range(0, out.shape[0], CH):
            W = (out[a:a + CH].astype(np.uint32) << np.uint32(16)).view(np.float32)
            res[:, a:a + CH] = h @ W.T
        return res
