# NemoChonk Nano — attention mixer (`*`): DSA sparse multi-query attention + top-k indexer

Math spec for one `*` sublayer, prefill and decode. Paths are relative to
`/tmp/claude-1000/s/572662617245/scratchpad/nemochonk/ref/`. Short names used below:

| short | file |
|---|---|
| `SMQA` | `vllm/models/mistral/mistral_large5/nvidia/sparse_mqa.py` |
| `TRI` | `vllm/models/mistral/mistral_large5/nvidia/sparse_mqa_triton.py` |
| `KVC` | `vllm/models/mistral/mistral_large5/nvidia/sparse_mqa_fp8_cache.py` |
| `IDX` | `vllm/models/mistral/mistral_large5/nvidia/indexer.py` |
| `MODEL` | `vllm/models/mistral/mistral_large5/nvidia/model.py` |
| `MTP` | `vllm/models/mistral/mistral_large5/nvidia/mtp.py` |
| `WR` | `vllm/models/mistral/mistral_large5/nvidia/wide_residual.py` |
| `PAT` | `vllm/models/mistral/common/layer_pattern.py` |
| `CFG` | `vllm/transformers_utils/configs/mistral.py` |
| `T_FUSED` | `tests/models/mistral/test_fused_ops.py` |
| `T_ML5` | `tests/models/mistral/test_mistral_large5.py` |

**Confidence markers.** `[REF]` = read directly in the reference snapshot. `[CKPT]` = measured on the
checkpoint tensors. `[UPSTREAM]` = the code is *not in the snapshot* (it lives in stock vLLM / DeepGEMM /
FlashInfer); what is written is the call contract visible from the snapshot plus recollection of upstream,
and must be confirmed (section 10). Nothing in the reference was executed.

---

## 0. Summary of the layer

Input: `x[T, 3072]` bf16 = the RMSNorm'd wide-residual read for this mixer (the "normed mixer input").
Output: `y[T, 3072]` bf16, the mixer update handed to the wide-residual write.

```
q[T,16,256], k[T,256], v[T,256] = split( Linear_fp8([wq;wk;wv])(x) )        # one shared K/V head
iq[T,4,128]                     = Linear_fp8(wq_b)( LayerNorm_q(x) )        # indexer query
ik[T,128], iw[T,4]              = split( Linear_bf16([wk_idx; weights_proj])(x) )
ikn[T,128]                      = LayerNorm_k(ik)
store per token:  fp8(k), fp8(v), fp8(ikn)
S[t,s]  = sum_h iw'[t,h] * relu( iq8[t,h] . ikn8[s] )        for s <= t    # index score
sel(t)  = exact top-2048 of S[t, 0..t]   (all of 0..t when t+1 <= 2048)
a[t,h]  = softmax_{s in sel(t)} ( q[t,h] . k~[s] / 16 )
o[t,h]  = sum_{s in sel(t)} a[t,h,s] * v~[s]
y[t]    = Linear_fp8(wo)( concat_h o[t,h] )                                 # [4096] -> [3072]
```
`k~, v~` are the fp8-round-tripped cached K/V — **including the current token's own K/V** (section 5.3).

Dimensions `[CKPT]`: `wq[4096,3072]`, `wk[256,3072]`, `wv[256,3072]`, `wo[3072,4096]`,
`indexer.wq_b[512,3072]`, `indexer.wk[128,3072]`, `indexer.weights_proj[4,3072]`,
`indexer.k_norm.{weight,bias}[128]`, `indexer.q_input_norm.{weight,bias}[3072]`. No linear has a bias.

---

## 1. Dense semantics

`[REF]` `SMQA:740-767, 796-813`.

- `qkv = x @ [wq; wk; wv]^T` → split along the last axis into `q` (4096), `k` (256), `v` (256)
  (`SMQA:801-802`). Row order of the fused projection is q, then k, then v (`MODEL:1043`, `MODEL:1180-1182`).
- `q` is viewed as `[T, 16, 256]`, head-major: head `h` = columns `256h .. 256h+255` of `wq`'s output
  (kernel addressing `q[token, head, :]`, `TRI:83-90`).
- One K head and one V head of width 256 shared by all 16 query heads (multi-query attention);
  `num_kv_heads` must be 1 and head size must be 256 (`SMQA:456-464`).
- Scaling: logits are `(q[t,h] . k[s]) * 256^-0.5 = (q.k)/16` (`SMQA:757`, passed as `self.scale` at `SMQA:617`).
- Mask: causal, `s <= t`, by construction of the selected index set (section 3); there is no additive mask.
- Softmax over the allowed keys, per (t, h), natural exponent (the kernel works in base 2 with the scale
  premultiplied by log2(e): `TRI:823`, `TRI:48-57` — mathematically the ordinary softmax).
- `o[t,h,:] = sum_s a[t,h,s] * v[s,:]`, 256 wide.
- `y[t] = wo @ flatten(o[t])` where `flatten` is head-major `[16*256] = [4096]`: column `256h+d` of `wo`
  multiplies `o[t,h,d]` (`SMQA:811-812`).
- No logit soft cap, no ALiBi, no sliding window (`SMQA:446-449`); `softmax_tanh_gating`, `ssmax_scaling`,
  `llama_4_scaling` are null/false in `params.json`.

### No positional encoding — confirmed
- `MistralSparseMQAAttention.forward(hidden_states, normed_hidden_states)` takes no positions (`SMQA:796-813`);
  the class docstring says "(NoPE)" (`SMQA:719`).
- The config adapter *requires* `nope == "nope"` for this architecture and raises otherwise (`CFG:522-529`).
- The ML5 indexer forward takes only `hidden_states` (`IDX:657`) and is documented "NoPE, no SSMax"
  (`IDX:571`). `dsa.rope_head_dim` (0) and `dsa.match_nope` (true) are not even read by the ML5 adapter
  (`CFG:599-617` reads only topk, n_heads, head_dim, norm_eps, fp8 flags, floors, ssmax_scaling, sharing).
- `rope_theta` in `params.json` is unused by this path. `dsa.ssmax_scaling` is false and the ML5 indexer
  class has no SSMax branch at all.
- Therefore the only position dependence is (a) causality and (b) which keys survive top-k.

---

## 2. The indexer

`[REF]` `IDX:570-704`.

### 2.1 Inputs
Every projection of the indexer reads the **same `x`** as the q/k/v projection: the bf16 RMSNorm'd mixer
input. In `MODEL`, a `*` block with an indexer reads the residual with a plain `WideRead(connection,
input_layernorm)` (`MODEL:430-434`), giving `normed` and `linear_input` as the same bf16 tensor
(`MODEL:491`), and calls `self_attn(linear_input, normed_hidden_states=normed)` (`MODEL:530`); the
attention forwards `normed_hidden_states` to the indexer (`SMQA:803-810`).

### 2.2 Formula
```
q_in[T,3072] = LayerNorm(x; q_input_norm.weight, q_input_norm.bias, eps=1e-6)          # IDX:608, 658
iq  [T,4,128] = reshape( q_in @ wq_b^T , [T, 4, 128] )      # head h = columns 128h..128h+127   IDX:659-660
kw  [T,132]   = x @ [indexer.wk ; indexer.weights_proj]^T   # NOT normed by q_input_norm        IDX:661
ik  [T,128], iw[T,4] = kw[:, :128], kw[:, 128:132]                                               IDX:662
ikn [T,128]   = LayerNorm(ik; k_norm.weight, k_norm.bias, eps=1e-6)                             IDX:624, 340-345

c = 128^-0.5 * 4^-0.5 = 1 / (sqrt(128) * 2) = 0.04419417...                                     IDX:625

S[t,s] = c * sum_{h=0..3} iw[t,h] * relu( sum_{d=0..127} iq[t,h,d] * ikn[s,d] )                 (ideal, unquantized)
```
- `relu` is applied to the per-head dot product **before** the per-head weight. `iw` is an unconstrained
  linear output (it can be negative), so `S` can be negative. Plain-torch reference of exactly this shape:
  `ref = (q[row] @ k[:last+1].T).relu(); ref = (ref * weights[row,:,None]).sum(0)` (`T_FUSED:416-421`).
- The per-head weights are a function of the **query** token `t` (they come from `x[t]`), not the key.
- Both LayerNorms are true LayerNorms **with weight and bias** (mean-subtracting, not RMSNorm):
  `mean = sum(x)/n; var = sum((x-mean)^2)/n` (biased); `out = (x-mean) * rsqrt(var + eps) * w + b`
  (`IDX:340-344` for `k_norm`; the sibling one-launch norm for `q_input_norm` is the same formula,
  `vllm/models/mistral/nvidia/ops/layernorm.py:26-32`). eps is `dsa.norm_eps = 1e-6` for both
  (`CFG:604`, `IDX:606`) — not the model's `norm_eps = 1e-5`.
- `[CKPT]` both norms have non-trivial learned biases (layer 5: `k_norm.bias` std 0.074, range
  −0.146..0.175; `q_input_norm.bias` std 0.028; MTP: std 0.11 / 0.13), so the bias cannot be dropped.
- `eps`, `c` and no other constants: there is no temperature, no per-head `head_dim^-0.5` applied separately.

### 2.3 Quantized form actually scored (fp8 indexer, `dsa.fp8_indexer = true`)
What the reference scores is the same formula on fp8-rounded operands:
```
for each (t,h):   sq[t,h] = pow2_ceil( max(amax_d |iq[t,h,d]|, q_floor) / 448 )         # one scale per head
                  iq8[t,h,:] = e4m3( clamp(iq[t,h,:] / sq[t,h], -448, 448) )            # IDX:140-150
                  iw'[t,h] = iw[t,h] * sq[t,h] * c        (fp32, in that order)          # IDX:151-155
for each s:       sk[s] = pow2_ceil( max(amax_d |ikn[s,d]|, k_floor) / 448 )            # one scale per key
                  ik8[s,:] = e4m3( clamp(ikn[s,:] / sk[s], -448, 448) )                  # IDX:276-281

S[t,s] = sk[s] * sum_h iw'[t,h] * relu( sum_d iq8[t,h,d] * ik8[s,d] )
```
- `pow2_ceil(z)`: the smallest power of two >= z, computed on the fp32 bit pattern as
  `bits = (bits(z) + 0x007FFFFF) & 0x7F800000` (`IDX:99-103`); `z = 0` gives scale 0, and then the
  quantized vector is all zeros (`quant_scale = 0 if scale == 0`, `IDX:104`).
- `q_floor`, `k_floor`: `dsa.fp8_indexer_{q,k}_amax_floor`, absent in this `params.json` → 0.0
  (`CFG:610-615`). (The class defaults of 1e-10 at `IDX:55-56` are overridden by the adapter's 0.0.)
- `ikn` is rounded to bf16 *before* its amax/quantization (`IDX:345`); `iq` is the bf16 output of the
  `wq_b` GEMM (`IDX:141-143`).
- `sk[s] >= 0` so it commutes with `relu`; where it is applied is an implementation choice.
- The reference pads the 4 heads to 32 with zero queries and zero weights when its GEMM library needs it
  (`IDX:82-89, 156-159`). No numeric effect; do not reproduce.

The scoring GEMM itself and the top-k are outside the snapshot (`SparseAttnIndexer`, `IDX:644-655, 683`)
— see `[UPSTREAM]` notes in section 3 and item A in section 10.

---

## 3. Top-k selection

Call contract `[REF]`: the indexer fills `topk_indices_buffer[token, 0..2047]` (int32) with
**request-relative key positions, −1 padded** (`SMQA:5-7`, buffer `[max_tokens, index_topk]` at
`MODEL:711-719`); the attention kernel then ignores any entry that is `< 0` or `>= seq_kv`
(`TRI:99-100, 167-168`) and attends exactly the remaining set.

- **K = 2048** (`dsa.topk`, `CFG:601`).
- **Candidate set for query position `t`: keys `0..t` inclusive.** The current token's indexer key is
  written to the key cache before scoring (`IDX:674-683`: the K write op precedes `indexer_op`), and the
  plain-torch reference scores row `t` against keys `[: t+1]` (`T_FUSED:414-422`, "the row's own position").
  For a multi-token step (chunked prefill, or a speculative verify block of `next_n` rows) each row is
  causal on its own position.
- **`t + 1 <= 2048`: every causal position is selected**, the rest of the row is −1. The layer then equals
  dense causal attention over the cached (fp8-round-tripped) K/V, and the index scores have **no effect on
  the output**. The indexer key must still be computed and cached for these tokens, because later queries
  score against it.
- **`t + 1 > 2048`: the 2048 keys with the largest `S[t,s]`** among `s in [0, t]`.
- **The current token is not forced in.** It is included only if its own score ranks in the top 2048.
  Nothing in `SMQA`/`IDX` adds position `t` to the set. (The sibling family has an explicit, optional
  "insert the row's own position" step for MTP index sharing —
  `vllm/models/nemotron_shortcut/nvidia/sdsa/attention.py:84-110` — ML5 has no counterpart.)
- **Order of the selected indices is irrelevant**: softmax-weighted sum over a set.
- **Exact vs approximate.** `[UPSTREAM]` The selection is an exact top-k of the computed scores
  (stock vLLM `top_k_per_row_prefill` / `top_k_per_row_decode`). The snapshot only corroborates this
  indirectly: the DCP path is described as producing "the exact softmax over the whole top-k"
  (`SMQA:656-663`) from a merged "global top-k" (`SMQA:21-25`), and the sibling family states "each query
  row's exact Top-K keys" for both its dense and its sampled-threshold selector
  (`sdsa/prefill.py:3-14`, `sdsa/prefill.py:236-237`). No approximate selection is part of the model
  definition; any threshold/sampling trick is a kernel shortcut that must return the exact set.
- **Tie-breaking: not determined by the snapshot.** It only matters for exactly equal fp32 scores straddling
  rank 2048. Note the *score arithmetic* is not bit-defined either (fp8 GEMM accumulation order), so the
  selected set near the rank-2048 boundary is inherently implementation-dependent; treat boundary flips as
  acceptable noise, not as a mismatch.
- A row with no valid key produces output 0 (`TRI:277-283`); cannot happen for a real token since `s = t`
  is always a candidate.

Then attention is the section-1 formula with the softmax and the sum restricted to `sel(t)`.

---

## 4. `sharing`

`[REF]` `CFG:618-632`, `PAT:97-124`, test `T_ML5:359-378`.

`dsa.sharing` is a comma list with **one entry per sublayer character** of `hybrid_layer_pattern`
(72 entries for 72 characters). The adapter keeps only the entries at mixer characters (`M`, `*`) to get a
per-block list (`CFG:623-627`) and maps `full→F`, `shared→S`, `off→D` (`CFG:628-630`). Meaning per block
(`PAT:108-111`):

| mode | sparse top-k attention | owns an indexer |
|---|---|---|
| `full` (`F`) | yes | yes — computes its own indices |
| `shared` (`S`) | yes | no — reuses the indices most recently written to the model-wide top-k buffer, i.e. those of the nearest preceding `full` layer, for the same query tokens (`MODEL:711-719, 742`; `SMQA:578`) |
| `off` (`D`) | not a sparse layer | no |

For this model, the `*` characters sit at sublayer indices 5, 12, 21, 30, 39, 48, 57, 64, and the `full`
entries of the sharing list sit at exactly the same indices; every other entry is `off` and falls on an
`M`, `E` or `-` sublayer, where it is meaningless (GDP mixers and FFNs have no indexer).

| sublayer idx (checkpoint `layers.N`) | block idx (reference `model.layers.B`) | sharing | indexer | following FFN |
|---|---|---|---|---|
| 5  | 3  | full | own | E |
| 12 | 7  | full | own | E |
| 21 | 12 | full | own | E |
| 30 | 17 | full | own | E |
| 39 | 22 | full | own | E |
| 48 | 27 | full | own | E |
| 57 | 32 | full | own | E |
| 64 | 36 | full | own | E |

(40 blocks total: 32 `M`, 8 `*`; 28 `E`, 4 `-`.) **All 8 attention layers own an independent indexer; no
layer reuses another's indices.** `[CKPT]` consistent: indexer tensors exist for exactly sublayers
5, 12, 21, 30, 39, 48, 57, 64. The reference test for this model size asserts 8 `F` entries (`T_ML5:273`).

---

## 5. Quantization that changes numerics

`params.json` `quantization` = fp8_e4m3 weights, BLOCK 1x32, ue8m0 scales, dynamic BLOCK fp8 activations.
The adapter recognises this as OCP "MXFP8" (`CFG:277-284`) and builds an MXFP8 config excluding only
`lm_head`/`output`; `indexer.wq_b` stays quantized because `quantize_indexer_q_projection` is true
(`CFG:327-329`).

### 5.1 Which linears
| linear | weights | input activation |
|---|---|---|
| `wq`, `wk`, `wv` (fused q/k/v projection) | fp8 block 1x32 | **fp8 dynamic, block 32** of `x` |
| `wo` | fp8 block 1x32 | **fp8 dynamic, block 32** of the 4096-wide attention output |
| `indexer.wq_b` | fp8 block 1x32 | **fp8 dynamic, block 32** of `LayerNorm_q(x)` |
| `indexer.wk`, `indexer.weights_proj` | **bf16, unquantized** (`quant_config=None`, `IDX:616-623`) | bf16 `x`, unquantized |

`[CKPT]` confirms the split: `qscale_weight` exists for `wq[4096,96]`, `wk[256,96]`, `wv[256,96]`,
`wo[3072,128]`, `indexer.wq_b[512,96]` and **not** for `indexer.wk` / `indexer.weights_proj`. There are no
`qscale_act` tensors (activation scales are dynamic).

### 5.2 Weights
`[CKPT]` (layer 5 and MTP, all five quantized tensors):
- `qscale_weight[r, j]` is fp32, an exact power of two (observed 2^-14 .. 2^-7), one per row `r` and per
  block of 32 consecutive **input** columns `32j .. 32j+31`.
- The stored BF16 weights are **not** pre-rounded to the fp8 grid: only ~6 % of `W/scale` values land on an
  e4m3 code. Every block has `max|W/scale|` in (224, 448], i.e. `scale = pow2_ceil(amax_block / 448)`.

So the loader must quantize (`MODEL:152-181`):
```
W8[r, c] = e4m3_rtne( clamp( W[r,c] / qscale[r, c // 32], -448, 448 ) )
W~[r, c] = W8[r,c] * qscale[r, c // 32]            # effective weight used by the GEMM
```
The clamp never binds for these tensors (max ratio is exactly 448). The scale is kept as an E8M0 byte
(`biased exponent = (bits >> 23) & 0xFF`, `MODEL:133-149`).

### 5.3 Dynamic activation quant (inputs of the quantized linears)
Per token, per block of 32 consecutive features of the bf16 input (`WR:83-98` shows the exact formula in
the snapshot, there fused into the RMSNorm read; the stand-alone quantizer inside the MXFP8 linear is
`[UPSTREAM]` and assumed identical):
```
a      = max_{i in block} |x_i|                      (fp32)
z      = a * (1/448)                                 (fp32 multiply)
e8m0   = biased_exponent(z) + (mantissa(z) != 0)     # = ceil to next power of two; capped at 254
         special: z subnormal -> e8m0 = 1 if mantissa > 0x400000 else 0
scale  = 2^(e8m0 - 127);   e8m0 == 0  ->  whole block quantizes to 0
x8_i   = e4m3_rtne( clamp( x_i * 2^(127 - e8m0), -448, 448 ) )
x~_i   = x8_i * scale
```
Layer output: `y = sum_c x~_c * W~[r,c]`, result bf16. (3072 = 96 blocks; 4096 = 128 blocks.)

For `*` layers that own an indexer the residual read does **not** pre-quantize (`MODEL:430-434`: no linear
attached to the read), so `x` exists in bf16 and each quantized linear quantizes its own input; the
unquantized bf16 `x` feeds `q_input_norm` and `indexer.wk/weights_proj`.

e4m3 = 1 sign, 4 exponent (bias 7), 3 mantissa bits, max finite 448, subnormals at 2^-9 steps;
round-to-nearest-even (`WR:95` requests `rtne` explicitly).

### 5.4 FP8 KV cache (`dsa.fp8_kv_cache = true`, main model)
`[REF]` `KVC:5-7, 46-67`. Per token, K and V (each 256 bf16) are split into **groups of 128**; each group has
its own power-of-two scale:
```
for part in (K, V): for g in (0, 1):
    xg     = part[128g : 128g+128]                         (fp32 from bf16)
    amax   = max( max|xg|, 448 * scale_floor )             # scale_floor = dsa.fp8_kv_cache_scale_floor -> 0.0
    scale  = pow2_ceil( amax / 448 )                        # fp32 divide, then the bit trick of 2.3
    x8     = e4m3( clamp( xg * (scale == 0 ? 0 : 1/scale), -448, 448 ) )
    x~     = x8 * scale
```
- Stored row = 528 bytes: `[K e4m3 x256 | V e4m3 x256 | 4 x fp32 scale: K0, K1, V0, V1]`. Scales are plain
  fp32 here (powers of two; E8M0 packing would be lossless).
- **The attention reads every key from the cache, including the query token's own K/V.** The backend
  declares `forward_includes_kv_cache_update = False` (`SMQA:176`), the write is `do_kv_cache_update`
  (`SMQA:531-547`), and `forward` uses only `query` plus cache rows addressed by the top-k indices — its
  `key`/`value` arguments are never read (`SMQA:560-644`). So `k~, v~` in section 0 are always the
  fp8-round-tripped values; there is no "fresh bf16 self key". (That the generic layer performs the write
  before the forward is `[UPSTREAM]`, item C in section 10.)
- Dequantization is exact in bf16: an e4m3 value times a power of two fits bf16 (`TRI:697-712`).
- The docstring states this mode is "for checkpoints trained with an FP8 KV cache" (`SMQA:13-14`).

### 5.5 FP8 indexer caches
Section 2.3. Key cache row: 128 e4m3 bytes + one scale (4 bytes; fp32 or packed E8M0, platform choice)
= 132 bytes per token (`IDX:459-464`, `IDX:288-296`, `T_ML5:686-688`). The query side is quantized per
(token, head) transiently and never cached.

### 5.6 Required vs optional
| item | needed to reproduce the reference's numbers? |
|---|---|
| fp8 rounding of `wq/wk/wv/wo/wq_b` at load (5.2) | **Yes.** Weights are stored unrounded; the reference always rounds them. ~3-bit mantissa, so a large effect. |
| fp8 block-32 rounding of the inputs of those linears (5.3) | **Yes.** Same magnitude of effect; declared in `params.json` (`qdynamic_act`, `qscheme_act: BLOCK`). |
| fp8 KV round trip, per-128 scales (5.4) | **Yes** for the main model (`fp8_kv_cache: true`); **No** for MTP (`false`). Not just a memory optimisation: it changes every attention logit and value. |
| fp8 indexer q/k (5.5) | Only affects *which* keys are selected, and only once `t + 1 > 2048`. Needed for the same selection as the reference near the boundary; irrelevant to outputs for contexts <= 2048 tokens. |
| 528-byte row layout, 132-byte key row, paging, head padding to 32, fp32-vs-E8M0 scale storage, bf16 prefill workspace, split-K, base-2 softmax | No. Serving implementation only. |
| Probabilities rounded to bf16 before the P·V product (section 6) | Kernel artefact, small (bf16 relative 2^-9 per weight). Optional; reproduce only if chasing bit-level agreement. |

---

## 6. Precision map and constants

| quantity | precision in the reference |
|---|---|
| `x`, GEMM outputs (`q`, `k`, `v`, `iq`, `kw`, `y`), cached-K/V after dequant | bf16 |
| MXFP8 GEMM operands | e4m3 x e4m3 with power-of-two block scales; accumulation precision `[UPSTREAM]` (item B) |
| `q_input_norm`, `k_norm` | statistics and affine in fp32, result rounded to bf16 (`IDX:332-345`; `ops/layernorm.py:3, 26-33`; `T_FUSED:262-277` allows 1 bf16 ulp vs the stock module) |
| indexer weights `iw'` | fp32 (`IDX:151-155`) |
| index scores `S` | fp32 (`T_FUSED:416-423` compares at 1e-3) |
| attention logits `q.k~` | bf16 operands, fp32 accumulation; group scales applied in fp32: `(q0.k0)*sk0 + (q1.k1)*sk1` (`TRI:195-197`) |
| softmax | fp32 (`TRI:48-57`) |
| probabilities entering P·V | **rounded to bf16** (`TRI:118`, `TRI:212-213`: `(p * sv).to(bf16)`), accumulated in fp32 |
| `o = acc / sum` | fp32 divide, stored bf16 (`TRI:281-283`) |
| top-k indices | int32, −1 = empty |

Constants: attention scale `256^-0.5 = 0.0625`; indexer scale `128^-0.5 * 4^-0.5 ≈ 0.0441942`; indexer
LayerNorm eps `1e-6` (both); fp8 max `448`; amax floors all `0.0`; KV scale floor `0.0`; top-k `2048`;
activation/weight block `32`; KV and indexer scale group `128`. The mixer-input RMSNorm (eps `1e-5`,
`params.json norm_eps`) belongs to the residual-read spec, not here.

---

## 7. Per-token cache for decode

Per `*` layer, per token position:

| item | logical | as stored by the reference |
|---|---|---|
| attention key `k` | 256 values | 256 x e4m3 + 2 x fp32 pow2 scale (groups of 128) |
| attention value `v` | 256 values | 256 x e4m3 + 2 x fp32 pow2 scale |
| indexer key `ikn` | 128 values (post-`k_norm`) | 128 x e4m3 + 1 x 4-byte pow2 scale |

= 528 + 132 = **660 bytes/token/layer**, x 8 layers = 5280 bytes/token for the main model.
Not cached: `q`, `iq`, `iw` (query-side, recomputed for the current token only); no positions.
The MTP layer keeps its own separate set (section 8).

Decode step for token `t` in one layer: compute `q, k, v, iq, iw, ikn` from `x[t]`; append fp8(`k`), fp8(`v`),
fp8(`ikn`) at position `t`; score `S[t, 0..t]`; select; attend over selected cached rows; project with `wo`.

---

## 8. MTP head (`mtp_layers.0.attention.*`)

`[REF]` `MTP:120-200, 244-266`, `CFG:902-936`.

- Same module (`MistralSparseMQAAttention`) with `has_indexer=True` (`MTP:141-147`); same tensor shapes
  `[CKPT]`; same fp8 weight + fp8 activation scheme (`qscale_weight` present for the same five tensors;
  `indexer.wk/weights_proj` bf16).
- `mtp.dsa`: topk 2048, 4 heads x 128, norm_eps 1e-6, `fp8_indexer: true` → **identical indexer math**,
  including fp8 keys/queries.
- `mtp.dsa.fp8_kv_cache: false` → **K and V are cached as plain bf16** `[K | V]` rows (1024 bytes/token),
  no rounding; attention uses the bf16 kernel path (`SMQA:548-558`, `TRI:62-120`). The adapter copies the
  flag onto the draft config (`CFG:927-928`). This is the only numeric difference inside the attention.
- `mtp.dsa.sharing: null` → every MTP layer is `full` (`CFG:924`); a non-null value is rejected
  (`CFG:904-907`). `index_share_for_mtp_iteration` is rejected (`CFG:641-644`): the MTP indexer runs on
  every MTP iteration and does not reuse the trunk's indices.
- The MTP has its **own** top-k buffer, KV cache and indexer key cache (`MTP:244-250`).
- Input wiring differs: single residual stream; `normed = RMSNorm(input_layernorm)(hidden)` and
  `self_attn(normed)` with no separate `normed_hidden_states`, so the indexer again reads the same normed
  tensor as q/k/v (`MTP:167-180`, `SMQA:803-808`).
- One module applied sequentially per speculative step (`n_predict = 1`, `mtp_depth = 3`; `CFG:893-894`).
  Which positions each MTP step writes/reads in its caches is outside this component (item G).

---

## 9. Pseudocode (numpy style)

```python
FP8_MAX = 448.0

def pow2_ceil(z):                      # fp32 z >= 0 -> smallest power of two >= z ; 0 -> 0
    b = (float32_bits(z) + 0x007FFFFF) & 0x7F800000
    return bits_to_float32(b)

def e4m3(v):                           # round-to-nearest-even onto the e4m3 grid, |v| <= 448
    ...

def group_quant(v, group):             # v[..., n], n % group == 0 ; returns dequantized values
    g = v.reshape(*v.shape[:-1], -1, group).astype(f32)
    s = pow2_ceil(abs(g).max(-1, keepdims=True) / FP8_MAX)
    inv = where(s == 0, 0, 1 / s)
    return (e4m3(clip(g * inv, -FP8_MAX, FP8_MAX)) * s).reshape(v.shape), s

def linear_fp8(xin, W, qscale):        # xin[T, n] bf16 ; W[m, n] bf16 ; qscale[m, n/32] pow2
    x_t, _ = group_quant(xin, 32)                                  # section 5.3
    Wq = e4m3(clip(W.reshape(m, n//32, 32) / qscale[:, :, None], -448, 448)) * qscale[:, :, None]
    return bf16(x_t @ Wq.reshape(m, n).T)                          # section 5.2

def layer_norm(v, w, b, eps=1e-6):     # fp32 inside, bf16 out
    v = v.astype(f32); mu = v.mean(-1, keepdims=True)
    var = ((v - mu) ** 2).mean(-1, keepdims=True)
    return bf16((v - mu) / sqrt(var + eps) * w + b)

# ---- per-token projections (prefill: all rows at once; decode: one row) -------------------------
def project(x, P):                     # x[T, 3072] bf16 = RMSNorm'd mixer input
    qkv = linear_fp8(x, concat([P.wq, P.wk, P.wv]), concat([P.wq_s, P.wk_s, P.wv_s]))
    q, k, v = qkv[:, :4096].reshape(T, 16, 256), qkv[:, 4096:4352], qkv[:, 4352:4608]

    q_in = layer_norm(x, P.qn_w, P.qn_b)
    iq   = linear_fp8(q_in, P.wq_b, P.wq_b_s).reshape(T, 4, 128)
    kw   = bf16(x @ concat([P.idx_wk, P.weights_proj]).T)          # unquantized bf16 GEMM
    ik, iw = kw[:, :128], kw[:, 128:132].astype(f32)
    ikn  = layer_norm(ik, P.kn_w, P.kn_b)

    iq_t, sq = group_quant(iq, 128)    # one scale per (token, head); iq_t = iq8 * sq
    # reference keeps iq8 and folds sq into the weights:  iw' = iw * sq * c ; identical math
    return q, k, v, iq_t, iw, ikn

def to_cache(k, v, ikn, fp8_kv):       # what later queries will see
    k_c  = group_quant(k, 128)[0] if fp8_kv else k                 # main: True ; MTP: False
    v_c  = group_quant(v, 128)[0] if fp8_kv else v
    ik_c = group_quant(ikn, 128)[0]                                # always fp8 (fp8_indexer)
    return k_c, v_c, ik_c

# ---- one query row t against cached rows 0..t (row t already appended) --------------------------
C_IDX  = 128 ** -0.5 * 4 ** -0.5
C_ATTN = 256 ** -0.5
TOPK   = 2048

def select(t, iq_t_row, iw_row, IK):   # iq_t_row[4,128], iw_row[4], IK[t+1, 128]
    if t + 1 <= TOPK:
        return arange(t + 1)                                       # dense; scores unused
    dots = iq_t_row.astype(f32) @ IK[: t + 1].astype(f32).T        # [4, t+1]
    S = C_IDX * (iw_row[:, None] * maximum(dots, 0)).sum(0)        # [t+1] fp32
    return argpartition(-S, TOPK - 1)[:TOPK]                       # exact top-k, any order

def attend(t, q_row, K, V, sel):       # q_row[16,256], K/V[t+1,256] cached
    logits = (q_row.astype(f32) @ K[sel].astype(f32).T) * C_ATTN   # [16, |sel|]
    a = softmax(logits, axis=-1)                                   # fp32
    return bf16(a @ V[sel].astype(f32))                            # [16, 256]  (ref rounds a to bf16 first)

def layer(x, P, cache, fp8_kv=True):   # cache holds K, V, IK of earlier positions for this layer
    q, k, v, iq_t, iw, ikn = project(x, P)
    cache.append(*to_cache(k, v, ikn, fp8_kv))                     # BEFORE scoring/attending
    out = zeros([T, 16, 256])
    for i, t in enumerate(positions_of(x)):
        sel = select(t, iq_t[i], iw[i], cache.IK)
        out[i] = attend(t, q[i], cache.K, cache.V, sel)
    return linear_fp8(out.reshape(T, 4096), P.wo, P.wo_s)          # [T, 3072]
```
Dense form = `select` always returning `arange(t+1)`.

---

## 10. Open / undetermined items

**A. Index-score GEMM and the top-k routine are not in the snapshot.** `IDX:25` imports
`vllm.model_executor.layers.sparse_attn_indexer.SparseAttnIndexer` and `IDX:683/693/704` call it with
`(hidden_states, q_fp8, k_or_None, weights)`; the file is absent, as are the DeepGEMM `fp8_mqa_logits` /
`fp8_paged_mqa_logits` kernels and the `top_k_per_row_*` ops. What is established from inside the snapshot:
the score formula (`T_FUSED:416-423`), the weight/scale folding (`IDX:151-155, 625`), the causal range
including the row's own position (`T_FUSED:414-422`), the −1-padded int32 `[tokens, 2048]` output
(`SMQA:5-7`). Not established: accumulation precision of the fp8 dot product, where `sk[s]` is applied,
tie-breaking, and the literal exactness of the top-k (section 3 gives the indirect evidence).
Recommendation: implement exact top-k on fp32 scores; accept boundary differences.

**B. MXFP8 linear internals are not in the snapshot.** `ModelOptMxFp8` linear method (input quantizer and
GEMM) is stock vLLM. The activation formula in 5.3 is taken from the fused read kernel `WR:83-98`, which the
file header describes as "RMSNorm + MXFP8 input quantization" feeding those same linears; it is assumed
that the stand-alone quantizer used for `x → qkv_proj`, `LayerNorm_q(x) → wq_b` and `attn_out → wo`
matches it bit-for-bit (in particular `a * (1/448)` vs `a / 448`, which differ only at exact
power-of-two boundaries, and the subnormal rule). GEMM accumulation precision and summation order unknown.

**C. Write-before-read ordering of the attention KV cache.** `SMQA:176`
(`forward_includes_kv_cache_update = False`) plus `SMQA:531-547` say the write is a separate step; the
generic `Attention` layer that sequences write-then-forward (`SMQA:42, 780-791`) is not in the snapshot.
The forward provably reads only cache rows (`SMQA:578-644`), so the self key *must* already be in the
cache for the row to be correct; treated as settled, but unverified by direct reading.

**D. How `dsa.fp8_kv_cache` selects the cache dtype.** The adapter sets `config.dsa_fp8_kv_cache`
(`CFG:606`, `CFG:927-928`) and the backend switches on `kv_cache_dtype == "fp8_ds_mla"` (`SMQA:471`); the
glue that maps one to the other is not in the snapshot (no other reference to `dsa_fp8_kv_cache` exists in
it). Assumed: true → fp8 rows for the main model, false → bf16 rows for MTP, as `SMQA:13-14` describes.

**E. fp8 cast rounding in the KV and indexer writers.** `KVC:63` and `IDX:147-149, 281` cast with
`.to(float8e4nv)` without naming a rounding mode (only `WR:95` says `rtne`). Assumed round-to-nearest-even.

**F. Stock `LayerNorm` module.** `IDX:608, 624` use `vllm.model_executor.layers.layernorm.LayerNorm`
(not in snapshot). The fused `k_norm` path that is actually active on CUDA is in the snapshot
(`IDX:340-345`, fp32 → bf16); `q_input_norm` goes through the stock module. `T_FUSED:262-277` shows the
stock module agrees with the fp32-statistics formula to within 1 bf16 ulp on <1 % of elements, so the
section-2.2 formula is safe; exact rounding of `q_input_norm` is unverified.

**G. MTP cache positions.** Which sequence positions the MTP layer's K/V/indexer-key caches hold across
the 3 sequential draft steps (and whether rejected drafts are overwritten) is scheduler behaviour outside
these files (`MTP:327-329` only says the draft shares the target's attention metadata).

**H. `off` on a `*` sublayer** (not used by this model). `PAT:108-111` marks it `use_sparse=False`, but
`MODEL:381-392` still builds the sparse attention module with `has_indexer=False`, which would read the
shared top-k buffer exactly like `shared`. The test at `T_ML5:364-378` checks only the flags. Irrelevant
here (all 8 are `full`); do not rely on a dense-attention code path existing.

**I. Unused-looking params.** `dsa.rope_head_dim: 0`, `dsa.match_nope: true`, `rope_theta`,
`quantization.quantize_kv_a: false`, `quantization.quantize_attn_projections: true` are not read by the
ML5 adapter path (`CFG:319-340, 599-617`); the last one is consistent with what the checkpoint ships
(scales for wq/wk/wv/wo) but nothing in the snapshot branches on it.

**J. Sibling cross-check is limited.** `vllm/models/nemotron_shortcut/nvidia/sdsa/` is the same idea
(top-2048 over 64-key pages, exact top-k, 256-wide shared K/V head, scale `256^-0.5` at
`sdsa/attention.py:383`) but a different indexer: single 128-dim `q_proj`/`k_proj` with no per-head
weights (`nemotron_shortcut/nvidia/model.py:176-213`) and NVFP4/BF16 key formats
(`sdsa/prefill.py:49-55`). It corroborates the selection semantics, not the ML5 score formula.
