# NemoChonk Nano 95B-A7B — backbone wiring and feed-forward math spec

Scope: top-level forward, wide residual streams, block structure (shortcut MoE), router, latent
routed experts (packed MXFP4), shared expert, dense MLP, trunk MXFP8 semantics, LM head, MTP head.
The GDP mixer and the sparse attention + indexer are black boxes `mixer(x)` here.

Reference paths are relative to
`/tmp/claude-1000/s/572662617245/scratchpad/nemochonk/ref/`. Short names used below:

| Short | File |
| --- | --- |
| `model.py` | `vllm/models/mistral/mistral_large5/nvidia/model.py` |
| `wide.py` | `vllm/models/mistral/mistral_large5/nvidia/wide_residual.py` |
| `moe.py` | `vllm/models/mistral/mistral_large5/nvidia/moe.py` |
| `mlp.py` | `vllm/models/mistral/mistral_large5/nvidia/mlp.py` |
| `mtp.py` | `vllm/models/mistral/mistral_large5/nvidia/mtp.py` |
| `mxfp4.py` | `vllm/models/mistral/mistral_large5/nvidia/mxfp4_routed_experts.py` |
| `cute.py` | `vllm/models/mistral/mistral_large5/nvidia/flashinfer_cutedsl_mxfp4_moe.py` |
| `fp8s.py` | `vllm/models/mistral/mistral_large5/nvidia/fp8_scales.py` |
| `pattern.py` | `vllm/models/mistral/common/layer_pattern.py` |
| `cfg.py` | `vllm/transformers_utils/configs/mistral.py` |
| `refmx.py` | `tests/quantization/reference_mxfp4.py` |
| `sibling` | `vllm/models/nemotron_shortcut/nvidia/model.py` |

Status tags: **[REF]** read directly in the snapshot; **[CKPT]** measured on our checkpoint files;
**[CORE]** behaviour of upstream vLLM / FlashInfer code that is *not* in the snapshot (stated from
knowledge of upstream, must be treated as an assumption — all collected again in section 13).

Notation: `bf16(x)` = round an fp32 value to bfloat16 (round-to-nearest-even); `f32(x)` = exact
widening. `sigmoid(x) = 1/(1+exp(-x))`. Model dims: `H = 3072`, streams `S = 3`, latent `L = 768`,
expert hidden `N = 4096`, dense hidden `12288`, experts `E = 512`, `top_k = 10`, vocab `262144`.

---

## 0. Corrections to the working assumptions

1. **MoE tensors are stored under the MIXER sublayer index, not the `E` index.** All 28 `E`
   sublayer indices (6, 8, 10, 13, ...) are empty in the checkpoint; `gate`, `experts`,
   `shared_experts`, `ffn_norm`, `ffn_connection`, `shortcut_moe_*`, `routed_expert_*`,
   `router_biases` sit next to the mixer tensors under the `M`/`*` index. **[CKPT]** Dense FFN
   tensors, in contrast, are under their own `-` index. The reference loader maps both indices of a
   block to the same block so it does not care (`model.py:291-301`, `pattern.py:44-52`).
2. **`routed_expert_norm` is applied AFTER the experts**, on the weighted sum of expert outputs in
   latent space, just before `routed_expert_up_proj`. It is not applied to the experts' input.
   (`moe.py:447-451`, `moe.py:421-429`)
3. **The activation order is tanh soft-clamp first, then ReLU, then square**:
   `relu(16 * tanh(x / 16))^2` (`mlp.py:32-35`, `moe.py:195-199`).
4. **Stored trunk BF16 weights are un-quantized values, not FP8 codes and not dequantized FP8.**
   Only ~6 % of `weight / qscale_weight` values land on the E4M3 grid. The FP8 rounding must be
   performed at load. **[CKPT]** (section 8)
5. **Residual streams are BF16**, not FP32, for Nano: `residual_in_fp32` is absent from our
   `params.json` so it defaults to false (`model.py:700`; Nano test fixture sets it false,
   `tests/models/mistral/test_mistral_large5.py:619-628`).
6. **The routed-expert input is not read from the mixer output at all** and the expert *input
   activations* are MXFP8 (FP8 E4M3 block-32) quantized on the Blackwell path, not MXFP4.
   `experts_fake_quant: mxfp4` describes the expert *weights* only. (section 6)

---

## 1. Checkpoint name -> role

### 1.1 Sublayers and blocks

`hybrid_layer_pattern` (72 chars) is scanned left to right: `M` (GDP) or `*` (attention) opens a new
block; a following `-` (dense FFN) or `E` (MoE) attaches to that block; a mixer followed by a mixer
has no FFN (`pattern.py:19-41`). Result: **40 blocks** = 20 GDP+MoE, 8 ATT+MoE, 4 GDP+dense,
8 GDP with no FFN.

| block | mixer idx | mixer | ffn | ffn sublayer idx | idx holding FFN tensors |
| --- | --- | --- | --- | --- | --- |
| 0 | 0 | GDP | dense | 1 | 1 |
| 1 | 2 | GDP | dense | 3 | 3 |
| 2 | 4 | GDP | none | - | - |
| 3 | 5 | ATT | moe | 6 | 5 |
| 4 | 7 | GDP | moe | 8 | 7 |
| 5 | 9 | GDP | moe | 10 | 9 |
| 6 | 11 | GDP | none | - | - |
| 7 | 12 | ATT | moe | 13 | 12 |
| 8 | 14 | GDP | moe | 15 | 14 |
| 9 | 16 | GDP | moe | 17 | 16 |
| 10 | 18 | GDP | moe | 19 | 18 |
| 11 | 20 | GDP | none | - | - |
| 12 | 21 | ATT | moe | 22 | 21 |
| 13 | 23 | GDP | moe | 24 | 23 |
| 14 | 25 | GDP | moe | 26 | 25 |
| 15 | 27 | GDP | moe | 28 | 27 |
| 16 | 29 | GDP | none | - | - |
| 17 | 30 | ATT | moe | 31 | 30 |
| 18 | 32 | GDP | moe | 33 | 32 |
| 19 | 34 | GDP | moe | 35 | 34 |
| 20 | 36 | GDP | moe | 37 | 36 |
| 21 | 38 | GDP | none | - | - |
| 22 | 39 | ATT | moe | 40 | 39 |
| 23 | 41 | GDP | moe | 42 | 41 |
| 24 | 43 | GDP | moe | 44 | 43 |
| 25 | 45 | GDP | moe | 46 | 45 |
| 26 | 47 | GDP | none | - | - |
| 27 | 48 | ATT | moe | 49 | 48 |
| 28 | 50 | GDP | moe | 51 | 50 |
| 29 | 52 | GDP | moe | 53 | 52 |
| 30 | 54 | GDP | moe | 55 | 54 |
| 31 | 56 | GDP | none | - | - |
| 32 | 57 | ATT | moe | 58 | 57 |
| 33 | 59 | GDP | moe | 60 | 59 |
| 34 | 61 | GDP | moe | 62 | 61 |
| 35 | 63 | GDP | none | - | - |
| 36 | 64 | ATT | moe | 65 | 64 |
| 37 | 66 | GDP | moe | 67 | 66 |
| 38 | 68 | GDP | dense | 69 | 69 |
| 39 | 70 | GDP | dense | 71 | 71 |

Loader rule to implement: resolve `layers.N.<rest>` to `block = number of mixers at index <= N, minus 1`
and accept FFN tensors from either index of the block.

### 1.2 Per-block tensors (non-mixer)

`m` = mixer sublayer index, `f` = index holding FFN tensors (table above). Name mapping:
`model.py:234-273`, test `tests/models/mistral/test_mistral_large5.py:276-335`.

| Checkpoint name | dtype, shape | Role |
| --- | --- | --- |
| `layers.m.attention_norm.weight` | BF16 [3072] | RMSNorm gain on the mixer's stream read (`input_layernorm`) |
| `layers.m.attention_connection.reader.read_logit` | BF16 [3] | mixer read logits `r_att` |
| `layers.m.attention_connection.writer.write_logit` | BF16 [3] | mixer write logits `w_att` |
| `layers.m.attention_connection.writer.discount.retention_logit` | BF16 [3] | mixer retention logits `g_att` |
| `layers.m.attention.*` | | mixer internals (not in this spec) |
| `layers.f.ffn_norm.weight` | BF16 [3072] | RMSNorm gain on the FFN read taken AFTER the mixer write (`post_attention_layernorm`); input of dense MLP / shared expert only |
| `layers.f.ffn_connection.reader.read_logit` | BF16 [3] | FFN read logits `r_ffn` |
| `layers.f.ffn_connection.writer.write_logit` | BF16 [3] | FFN write logits `w_ffn` |
| `layers.f.ffn_connection.writer.discount.retention_logit` | BF16 [3] | FFN retention logits `g_ffn` |
| `layers.f.ffn.ffn.w1.weight` (+`.qscale_weight`) | BF16 [12288,3072] + F32 [12288,96] | dense MLP up (MXFP8) |
| `layers.f.ffn.ffn.w2.weight` (+`.qscale_weight`) | BF16 [3072,12288] + F32 [3072,384] | dense MLP down (MXFP8) |
| `layers.m.shortcut_moe_reader.read_logit` | BF16 [3] | shortcut read logits `r_sc` (read only, no write/retention) |
| `layers.m.shortcut_moe_pre_norm.weight` | BF16 [3072] | RMSNorm gain on the shortcut read taken BEFORE the mixer write; feeds router and `routed_expert_down_proj` |
| `layers.m.gate.weight` | BF16 [512,3072] | router linear, no bias, FP32 compute |
| `layers.m.router_biases` | F32 [512] | load-balancing bias, score space, selection only |
| `layers.m.routed_expert_down_proj.weight` | BF16 [768,3072] | latent down projection, BF16, no bias, not quantized |
| `layers.m.experts.e.w1.weight` / `.weight_scale` | U8 [4096,384] / U8 [4096,24] | expert `e` up weights, packed MXFP4 (768 -> 4096) |
| `layers.m.experts.e.w2.weight` / `.weight_scale` | U8 [768,2048] / U8 [768,128] | expert `e` down weights, packed MXFP4 (4096 -> 768) |
| `layers.m.routed_expert_norm.weight` | BF16 [768] | RMSNorm gain on the summed routed output (latent), before up proj |
| `layers.m.routed_expert_up_proj.weight` | BF16 [3072,768] | latent up projection, BF16, no bias, not quantized |
| `layers.m.shared_experts.w1.weight` (+`.qscale_weight`) | BF16 [4096,3072] + F32 [4096,96] | shared expert up (MXFP8) |
| `layers.m.shared_experts.w2.weight` (+`.qscale_weight`) | BF16 [3072,4096] + F32 [3072,128] | shared expert down (MXFP8) |

### 1.3 Global tensors

| Checkpoint name | dtype, shape | Role |
| --- | --- | --- |
| `tok_embeddings.weight` | BF16 [262144,3072] | input embedding (`model.py:282-283`) |
| `wide_residual_readout.read_logit` | BF16 [3] | final readout logits |
| `norm.weight` | BF16 [3072] | final RMSNorm gain |
| `output.weight` | BF16 [262144,3072] | LM head, untied (`tied_embeddings: false`), never quantized |
| `mtp_norm_e/h.weight`, `mtp_linear.*`, `mtp_layers.0.*`, `mtp_norm.weight` | | MTP head (section 10) |
| `vision_encoder.*`, `patch_merger.*`, `pre_mm_projector_norm.*`, `vision_language_adapter.*` | | image input only (section 11) |

No tensor in the text path has a bias (the only biases are in the indexer norms).

---

## 2. Primitive operations

### 2.1 RMSNorm (trunk, fused with the stream read)

For a mixed vector `mix` (fp32, length n) and gain `w` (BF16) with `eps`:

```
x   = f32(bf16(mix))                 # the mix is rounded to bf16 FIRST
var = sum(x*x) / n                   # fp32
out = bf16( x * rsqrt(var + eps) * f32(w) )     # evaluated left to right
```

(`wide.py:76-81`.) `eps = norm_eps = 1e-5` for every norm in this spec: `attention_norm`,
`ffn_norm`, `shortcut_moe_pre_norm`, `routed_expert_norm`, `norm`, and all `mtp_norm*`
(`model.py:333`, `model.py:340-342`, `model.py:752`, `moe.py:303-305`, `moe.py:326`,
`mtp.py:133-136`, `mtp.py:230-231`, `mtp.py:268`). The DSA value `1e-6` is for the indexer only.
No mean subtraction, no bias.

`routed_expert_norm` and the MTP norms go through the generic vLLM `RMSNorm` module **[CORE]**:
same formula (fp32 variance over the input, `bf16(x * rsqrt(var+eps) * w)`), input already BF16.

### 2.2 Clamped squared ReLU, `c = 16`

```
act(x) = bf16( max(0, 16 * tanh(f32(x) * 0.0625))^2 )
```

fp32 throughout, one BF16 rounding at the end; `max` propagates NaN (`mlp.py:32-35`,
docstring `mlp.py:39`). Range `[0, 256)`. Used by the dense MLP and the shared expert.

For the routed experts the non-Blackwell torch fallback rounds earlier:
`c = bf16(16*tanh(f32(x)/16)); relu(c)^2` computed in BF16 (`moe.py:195-199`, docstring: "with its
BF16 rounding point"). The Blackwell kernel's rounding point is inside FlashInfer (not visible).

### 2.3 MXFP8 dynamic activation quantization (block 32)

Applied to the input vector `y` (BF16, length a multiple of 32) of every MXFP8 linear and of the
routed experts. Per token, per group `g` of 32 consecutive features (`wide.py:84-101`):

```
amax = max_j |y[32g + j]|
t    = f32(amax) * f32(1/448)                 # multiply by reciprocal, fp32
E,M  = biased exponent (8 bit), mantissa (23 bit) of t
up   = (M != 0) and (E != 0 or M > 0x400000)
e    = min(E + up, 254)                       # UE8M0 code; scale s = 2^(e-127)
inv  = 0 if e == 0 else 2^(127 - e)
q[j] = fp8_e4m3_rne( clamp(f32(y[32g+j]) * inv, -448, +448) )
```

So `s` is the smallest power of two `>= amax/448` (a block with `amax == 0` gets `e = 0`, all
codes 0). The value seen by the GEMM is `q[j] * 2^(e-127)`. Rounding to E4M3 is round-to-nearest-
even, saturating at +-448. The scale storage order used by the reference (tiled 128x4) is a kernel
layout detail and carries no math.

FP8 E4M3: 1 sign, 4 exponent (bias 7), 3 mantissa; normal `(1+m/8)*2^(e-7)`, subnormal
`(m/8)*2^-6`, largest finite 448, no infinities.

### 2.4 Linear kinds

- **BF16 linear**: `y = bf16( sum_j f32(W[i,j]) * f32(x[j]) )`.
- **MXFP8 linear**: `y = bf16( sum_j Wq[i,j] * xq[j] )` with `Wq` from section 8 and `xq` the
  dequantized result of 2.3 applied to the linear's own input. Accumulation precision is the
  kernel's (fp32). **[CORE]** for the GEMM itself.
- **FP32 linear** (router only): `y = sum_j f32(W[i,j]) * f32(x[j])`, fp32 output
  (`moe.py:307-313`: `out_dtype=float32, force_fp32_compute=True`).

---

## 3. Wide residual streams

State per token: `R` = 3 streams x 3072, **BF16**, stored as one row of width 9216 laid out
`[stream0 | stream1 | stream2]` (`model.py:798`, `wide.py:442`).

Parameters are vectors of 3 (one scalar per stream), stored BF16, used as fp32.

### 3.1 Read (`read_logit` -> one 3072 vector)

```
a_s  = bf16( sigmoid(f32(read_logit[s])) )          # coefficient rounded to the stream dtype
mix  = sum_{s=0..2} f32(a_s) * f32(R[s])            # fp32, FMA accumulate, s ascending
x    = RMSNorm(mix; norm weight, eps)               # section 2.1
```

(`wide.py:192-196`, fallback `wide.py:441-447`.) Reads are **not** normalised to sum to 1; each
coefficient is an independent sigmoid.

### 3.2 Write (`write_logit`, `retention_logit`, update `u` of width 3072)

```
wr_s  = 2 * sigmoid(write_logit[s])                               # in (0, 2)
ret_s = 1 - max_forget * sigmoid(-retention_logit[s])             # max_forget = 0.1 -> in (0.9, 1)
R[s] <- bf16( f32(u) * wr_s + f32(R[s]) * ret_s )                 # same u added to all 3 streams
```

(`wide.py:178-190`, fallback `wide.py:473-484`.) When a block's update is the sum of two tensors
(MoE: routed + shared), the fused path adds them in fp32 before the write:
`u = f32(routed) + f32(shared)` (`wide.py:165-173`).

`write_init_scale: 0.01` and `retention.init: 0.999` in `params.json` are training
initialisations only; they do not appear at inference. Only `max_forget` is read (`cfg.py:575-576`).

Coefficient precision: the production (fused CUDA) path keeps `wr_s`, `ret_s` in fp32 and rounds
the stream once. The plain-torch fallback rounds `wr_s` and `ret_s` to BF16 and does the
multiply/add in BF16 (`wide.py:476-484`). The two differ in the last BF16 bit. Implement the fused
form.

Sample values **[CKPT]**: many logits are strongly negative (for example `write_logit = -34.75`
gives `wr ~ 1.6e-15`, effectively a closed port), so do not clamp or approximate sigmoid.

### 3.3 Readout

`wide_residual_readout.read_logit` is a read (3.1) followed by RMSNorm with `norm.weight`
(`model.py:766-768`, `wide.py:446-447`). There is no separate "weighted sum then different norm"
step: readout + final norm is exactly one read operation.

---

## 4. Block forward

`R` = streams entering the block. All reads listed "from R" see the same, pre-mixer state.

### 4.1 Mixer + shortcut MoE block (`ME` or `*E`), 28 blocks

```
x_mix = read(R; r_att, attention_norm)                    # mixer input
x_sc  = read(R; r_sc,  shortcut_moe_pre_norm)             # shortcut input, PRE-mixer state
m     = mixer(x_mix)                                      # GDP or sparse attention, BF16 [3072]
R1    = write(R; w_att, g_att, u = m)
x_ffn = read(R1; r_ffn, ffn_norm)                         # POST-mixer state
routed = routed_branch(x_sc)                              # section 5 + 6, BF16 [3072]
shared = shared_expert(x_ffn)                             # section 9,     BF16 [3072]
R2    = write(R1; w_ffn, g_ffn, u = f32(routed) + f32(shared))
```

- Both reads at the top come from the identical stream state (`model.py:415-445`; the previous
  block's write and these two reads run as one fused op, `model.py:679-685`).
- The router and the routed experts see only `x_sc`; they never see the mixer output of their own
  block (`model.py:650-659`, `moe.py:445-447`; stated in `sibling:404-405`, order `sibling:462-481`).
- The shared expert sees only `x_ffn` (`model.py:558-568`, `moe.py:452`).
- There is no post-norm on the combined MoE output and no extra scaling: routed and shared are
  simply added and written through the `ffn_connection` writer (`model.py:664-685`).

### 4.2 Mixer + dense block (`M-`), 4 blocks

```
x_mix = read(R; r_att, attention_norm)
m     = mixer(x_mix)
R1    = write(R; w_att, g_att, m)
x_ffn = read(R1; r_ffn, ffn_norm)
R2    = write(R1; w_ffn, g_ffn, dense_mlp(x_ffn))
```

(`model.py:549-575`, `model.py:668-671`.) In this checkpoint all dense blocks have a GDP mixer.

### 4.3 FFN-less block (`M` followed by a mixer), 8 blocks

```
x_mix = read(R; r_att, attention_norm)
R1    = write(R; w_att, g_att, mixer(x_mix))
```

No `ffn_norm`, `ffn_connection` tensors exist for these blocks (`model.py:336-343`).

### 4.4 Input to the mixers (interface with the other two specs)

- GDP mixer: receives `x_mix` in BF16. The GDP projections are BF16 in this checkpoint (no
  `qscale_weight`), so no input quantization (`fp8s.py:159-172`).
- Attention mixer: all 8 attention blocks have an indexer (`dsa.sharing` is `full` exactly at the
  `*` sublayers, `cfg.py:618-630`), so the block hands over the BF16 normed `x_mix` only; the
  attention module quantizes for its own MXFP8 `wq/wk/wv` (`model.py:430-434`, `model.py:530`).

---

## 5. Router

Input `x_sc` (BF16 [3072]).

```
logit[e] = sum_j f32(gate.weight[e,j]) * f32(x_sc[j])          # fp32, no bias
score[e] = sigmoid(logit[e])                                    # fp32
key[e]   = score[e] + router_biases[e]                          # fp32, "score" space
ids      = the 10 experts with the largest key
s_k      = score[ids[k]]                                        # WITHOUT the bias
w_k      = s_k / (sum over the 10 of s) * 3.16                  # fp32, divide then multiply
```

- Bias is added to the sigmoid score (`router_bias_space: score`), used for selection only; the
  mixing weights are recomputed from the raw logits (`moe.py:74`, `moe.py:94-96`; torch form
  `moe.py:179-188`).
- `NORMALIZED_SIGMOID` -> sigmoid scoring with renormalisation over the selected 10
  (`cfg.py:589-596`). The weights sum to `routed_scale = 3.16`, applied here in the router
  weights and nowhere else (`moe.py:366`, `RoutedScaleMode.ROUTER`).
- Tie-break: equal keys -> the **lower expert index wins** (`moe.py:76-79`: the sort key is
  `(ordered float bits, 511 - index)`). A NaN key is treated as `+inf` (`moe.py:75`). Order
  comparison is on the fp32 bit pattern, so `-0.0 < +0.0`.
- Output order is descending key; it only matters for floating-point summation order.
- No expert groups (`num_expert_groups = 1`), every MoE block routes (`route_every_n = 1`).

Sample **[CKPT]**: `router_biases` of sublayer 5 range -0.180 .. +0.049, mean 0.

---

## 6. Latent routed experts

```
z    = BF16linear(routed_expert_down_proj, x_sc)              # [768], BF16, no quantization
zq   = mxfp8_dynamic(z)                                       # section 2.3, 24 blocks of 32
for k in 0..9, e = ids[k]:
    h_k = W1_e @ zq                                           # [4096], W1_e decoded MXFP4 (section 7)
    a_k = clamped_relu2(h_k)                                  # relu(16*tanh(h/16))^2
    aq_k = mxfp8_dynamic(a_k)                                 # 128 blocks of 32  (see note A)
    o_k = W2_e @ aq_k                                         # [768]
y    = bf16( sum_k w_k * o_k )                                # router weights applied AFTER W2
yn   = RMSNorm(y; routed_expert_norm, eps 1e-5)               # [768]
routed = BF16linear(routed_expert_up_proj, yn)                # [3072], BF16
```

- Order down_proj -> experts -> norm -> up_proj: `moe.py:445-451`, `moe.py:421-429`.
- Experts are non-gated: one up matrix `w1`, one down matrix `w2`, no gate/up pair, no bias
  (`mxfp4.py:218`, `moe.py:364-366`, `cute.py:264-265`).
- Router weights multiply the expert outputs after the second GEMM (`cute.py:325-327`), in fp32
  (`cute.py:339`), output BF16 (`cute.py:233`). Per-expert extra scale `alpha` is 1 (`cute.py:106-110`).
- `routed_scale` 3.16 is inside `w_k` (section 5); it is not applied again.
- Input activation quantization: on Blackwell the experts run "W4A8": MXFP4 weights x MXFP8
  activations. The expert kernel requires FP8 inputs with one UE8M0 scale per 32 features
  (`mxfp4.py:165`, `cute.py:267-271`, `cute.py:328-331`, `cute.py:337`, `cute.py:241`). The
  quantizer is the dynamic MXFP8 of 2.3 (the snapshot shows the same quantizer being
  interchangeable between the fused read and `mxfp8_e4m3_quantize`,
  `sp_residual.py:162-177`). **[CORE]** for the exact call site.
- Note A: whether the 4096-wide post-activation tensor is re-quantized to MXFP8 before `W2`, and
  where the BF16 rounding of `h_k` / `a_k` happens, is inside FlashInfer's `cute_dsl_fused_moe`
  (`quant_mode="w4a8"`) and is not in the snapshot. "A8" for both GEMMs is the natural reading.
  Make it a switch.
- The reference has a second, numerically different serving mode: on Hopper the same checkpoint
  runs MXFP4 weights with unquantized BF16 activations (`mxfp4.py:400-404` sets
  `activation_quant_key=None`; `mxfp4.py:502-505`). So activation quantization is a kernel choice,
  not part of the weights; the published scores were measured on Blackwell (README "Reference
  results").
- `routed_expert_norm` gains are ~1.73 .. 2.03 on sublayer 5 **[CKPT]**.

---

## 7. Packed MXFP4 expert weights (byte-exact)

Per expert, per matrix (`mxfp4.py:89-94`, `mxfp4.py:258`, `refmx.py:39-117`):

- `weight`: U8 `[out, in/2]`, row-major. Byte `b` at `[i, c]` holds two 4-bit codes:
  element `[i, 2c]` = **low** nibble `b & 0x0F`, element `[i, 2c+1]` = **high** nibble `b >> 4`
  (`refmx.py:47-48`).
- `weight_scale`: U8 `[out, in/32]`, row-major. One UE8M0 exponent per 32 consecutive input
  columns of one output row, i.e. per 16 consecutive bytes (`refmx.py:113-114`,
  `mxfp4.py:147-151`).
- 4-bit code `n` (E2M1): bit 3 = sign, bits 2..1 = exponent `x`, bit 0 = mantissa `m`
  (`refmx.py:53-56`, `refmx.py:64-70`):

| n & 7 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| magnitude | 0 | 0.5 | 1 | 1.5 | 2 | 3 | 4 | 6 |

  (`x == 0`: `0.5*m`; else `(1 + m/2) * 2^(x-1)`.) Code 8 is `-0`.
- Scale: `2^(s - 127)` for the stored byte `s` (`refmx.py:28-36`).

Decode:

```
W[i, j] = sign(n) * mag[n & 7] * 2^(weight_scale[i, j // 32] - 127)
    where  b = weight[i, j // 2],  n = (b >> 4) if (j & 1) else (b & 15)
```

Shapes: `w1` `[4096, 384]` + `[4096, 24]` (in = 768); `w2` `[768, 2048]` + `[768, 128]`
(in = 4096). Codes are used as stored; the loader only re-tiles the scales for its kernel
(`mxfp4.py:92-94`). Stored `qscale_*` tensors do not exist for experts.

**[CKPT]** sanity: on `layers.5.experts.0`, scale bytes are 77..122 for `w1`, 119..122 for `w2`
(scales `2^-50 .. 2^-5`); nibble histograms are sign-symmetric with code 7 the rarest in both
nibble positions, consistent with the table. (The histogram cannot confirm low/high nibble order;
that rests on `refmx.py:47-48`.)

---

## 8. Trunk MXFP8 weights

### 8.1 What is stored

`X.weight` BF16 `[out, in]` and `X.qscale_weight` F32 `[out, in/32]`.

- `qscale_weight` values are exact powers of two (`use_ue8m0_for_qscales`); UE8M0 means an
  unsigned 8-bit exponent with no mantissa, value `2^(e-127)`; the byte `e` is the biased
  exponent field of the fp32 scale (`model.py:133-149`). **[CKPT]** all checked tensors are
  exact powers of two, exponents roughly -14 .. -7 (down to -71 for near-empty blocks).
- One scale per output row per 32 consecutive input columns (`block_size_out: 1`,
  `block_size_in: 32`, `cfg.py:277-284`).
- `weight` is the full-precision BF16 weight. **[CKPT]** `weight/scale` has block maxima in
  (224, 448] (scale = smallest power of two with `amax/scale <= 448`) but only ~6 % of values are
  on the E4M3 grid, so the file holds neither FP8 codes nor a dequantized FP8 tensor.

### 8.2 Load-time conversion (`model.py:152-181`)

```
c[i,j]  = f32(weight[i,j]) / qscale_weight[i, j // 32]        # exact (power-of-two divide)
q[i,j]  = fp8_e4m3( clamp(c[i,j], -448, +448) )               # torch cast, round-to-nearest-even [CORE]
Wq[i,j] = q[i,j] * qscale_weight[i, j // 32]                  # effective weight used by the GEMM
```

To match the reference bit-for-bit an implementation must use `Wq`, not the stored BF16 value.
An engine with no FP8 storage can precompute `Wq` (it is exactly representable in BF16: 4
significant bits times a power of two) and still match, as long as the activations get 2.3.

`qscale_act` tensors are ignored if present (`model.py:944-945`); none exist in our files.

### 8.3 Which linears are MXFP8 in this checkpoint

Rule: MXFP8 for every linear except the excluded ones; excluded = `lm_head`/`output`
(`cfg.py:327`), plus, because the checkpoint has no scales for them, every linear inside GDP
mixers and the two latent projections (`fp8s.py:26-27`, `fp8s.py:159-172`). `indexer.wq_b` stays
quantized because `quantize_indexer_q_projection: true` (`cfg.py:328-329`).

| Linear | Weights | Input activation |
| --- | --- | --- |
| `ffn.ffn.w1`, `ffn.ffn.w2` (dense MLP) | MXFP8 | MXFP8 dynamic (2.3) |
| `shared_experts.w1`, `shared_experts.w2` | MXFP8 | MXFP8 dynamic |
| `mtp_linear` | MXFP8 (scale [3072,192]) | MXFP8 dynamic |
| attention `wq`, `wk`, `wv`, `wo`, `indexer.wq_b` (trunk and MTP) | MXFP8 | MXFP8 dynamic (attention spec) |
| `experts.*.w1/w2` | packed MXFP4 | MXFP8 dynamic on Blackwell (section 6) |
| `gate` | BF16 stored, FP32 compute | none |
| `routed_expert_down_proj`, `routed_expert_up_proj` | BF16 | none |
| all GDP projections / convs | BF16 | none |
| `indexer.wk`, `indexer.weights_proj` | BF16 in file (no scale) | see section 13, item 9 |
| `output` (LM head), `tok_embeddings` | BF16 | none |
| vision tower / adapter | BF16 | none |

For `w1` of the dense MLP and of the shared expert the input quantization is done on `x_ffn`
right after its RMSNorm (`model.py:558-568`, `wide.py:529-535`); for `w2` on the activation
output; same algorithm either way.

---

## 9. Dense MLP and shared expert

Identical structure, different widths (`mlp.py:72-109`, `moe.py:374-381`):

```
ffn(x) = MXFP8linear(w2,  act( MXFP8linear(w1, x) ))
```

- Dense MLP: `w1` 3072 -> 12288, `w2` 12288 -> 3072 (`ffn.ffn.w1/w2`).
- Shared expert: `w1` 3072 -> 4096, `w2` 4096 -> 3072 (`shared_experts.w1/w2`); one shared expert,
  width `expert_hidden_dim * num_shared_experts`.
- `act` = section 2.2 (fp32, one BF16 rounding). No gate branch, no bias, no scaling of the
  shared output (not multiplied by `routed_scale`).
- Each linear output is BF16; `w2`'s input is the BF16 activation, MXFP8-quantized per 2.3.

---

## 10. MTP head

Config: 1 layer, depth 3, `norm_strategy: megatron`, MoE with shortcut, own sparse attention with
indexer (`topk 2048`, `fp8_kv_cache: false`), single plain residual (no wide streams, no
read/write/retention logits) (`cfg.py:850-939`, `mtp.py:120-192`).

### 10.1 One MTP forward, per token position

Inputs: `e` = embedding of the token that FOLLOWS the position (BF16, from the shared
`tok_embeddings`), `h` = hidden state of the position (BF16 [3072]).

```
e'  = RMSNorm(e; mtp_norm_e)                         # megatron strategy only
h'  = RMSNorm(h; mtp_norm_h)
x   = MXFP8linear(mtp_linear, concat[e', h'])        # input order: embedding FIRST, hidden second
                                                     # columns 0..3071 = e', 3072..6143 = h'
# block mtp_layers.0, plain residual r:
r0  = x
a   = attention( RMSNorm(r0; attention_norm) )       # mtp_layers.0.attention.*, black box
r1  = bf16(a + r0)
x_ffn = RMSNorm(r1; ffn_norm)
x_sc  = RMSNorm(r0; shortcut_moe_pre_norm)           # PRE-attention residual
routed = routed_branch(x_sc)                         # sections 5-6 with mtp_layers.0.* tensors
shared = shared_expert(x_ffn)
f   = bf16(routed + shared)
r2  = bf16(f + r1)
h_mtp = RMSNorm(r2; mtp_norm)
logits = lm_head(h_mtp)                              # shared `output.weight`, fp32 logits
```

Sources: norms and concat `mtp.py:281-288`, `mtp.py:104-117`; block `mtp.py:167-192`; final norm
`mtp.py:293-297`; name mapping `mtp.py:52-79`; shared embedding and head `mtp.py:219-224`,
`mtp.py:360-366`. The "add residual then norm" steps use vLLM's fused add+RMSNorm **[CORE]**:
the add is done in BF16 and its result is both the new residual and the norm input.

The shortcut is an identity read of the plain residual (no logits exist for it); routing never
sees the MTP attention output (`mtp.py:178`, `mtp.py:183-188`).

The MTP MoE has its own 512 experts, gate, biases, latent projections and shared expert
(`mtp_layers.0.*`), same formats and math as the trunk.

### 10.2 Depth-3 recursion **[CORE]**

The driver loop is vLLM's sequential MTP proposer and is not in the snapshot. The snapshot fixes:
one shared module applied `num_speculative_tokens` times (`cfg.py:890-894`,
`"n_predict": 1`, `"mtp_depth": 3`), signature `(input_ids, positions, hidden_states)`
(`mtp.py:273-279`). Upstream behaviour:

```
h_0 = backbone output at the last position p      # AFTER the wide readout + final `norm` (section 3.3),
                                                  # i.e. the same vector the LM head consumes
t_1 = token sampled by the main model for position p+1
for k = 1..3:
    h_k   = MTP(e = tok_embeddings[t_k], h = h_{k-1})      # runs at position p + k - 1
    t_{k+1} = argmax( lm_head(h_k) )                        # draft token for position p + k + 1
```

So step 1 uses the backbone hidden state; steps 2 and 3 feed the MTP's own output `h_mtp`
(post `mtp_norm`) back as `h`, with the embedding of the previously drafted token. Draft tokens
are greedy.

### 10.3 MTP attention state **[CORE]**

The MTP block's attention is a full sparse-MQA layer with its own KV cache and indexer cache,
one entry per sequence position, where the entry at position `q` is computed from
`(tok_embeddings[token_{q+1}], h_q)`. Consequences:

- The MTP must be run over every position of the sequence (prompt included, in the same batched
  step as the main model, using the backbone hidden state of each position and the next token),
  not only at speculation time, so that its cache is complete.
- During speculation steps 2 and 3 it writes cache entries at positions `p+1`, `p+2` from
  draft-derived inputs; after verification these are recomputed from the real backbone hidden
  states and accepted tokens.
- `nope` + `rope_head_dim: 0`: no positional encoding; `positions` is unused by the MTP module
  itself (`mtp.py:280`).
- Its KV cache is BF16 (`mtp.dsa.fp8_kv_cache: false`), indexer cache FP8.

---

## 11. Vision tensors

`vision_encoder.*` (30-layer Pixtral ViT, 2048 wide), `patch_merger.merging_layer`,
`pre_mm_projector_norm`, `vision_language_adapter.w_in/w_out` are only used to turn image patches
into 3072-wide embeddings that replace the embeddings of image placeholder tokens before the
streams are initialised (`model.py:125-130`, `model.py:1217-1252`). Text-only inference never
touches them. All BF16, unquantized.

---

## 12. Text forward, one token step (numpy-style)

```python
EPS = 1e-5; MAX_FORGET = 0.1; CLAMP = 16.0; ROUTED_SCALE = 3.16; TOPK = 10

def sig(x):             return 1.0 / (1.0 + np.exp(-x))                 # fp32
def rmsnorm(x_bf16, w): # x already bf16-rounded, returned bf16
    x = f32(x_bf16); return bf16(x * (1.0 / np.sqrt((x * x).mean() + EPS)) * f32(w))

def read(R, read_logit, norm_w):                  # R: bf16 [3, 3072]
    a = f32(bf16(sig(f32(read_logit))))           # [3]
    mix = a[0]*f32(R[0]) + a[1]*f32(R[1]) + a[2]*f32(R[2])
    return rmsnorm(bf16(mix), norm_w)

def write(R, write_logit, ret_logit, u):          # u: fp32 or bf16 [3072]
    wr  = 2.0 * sig(f32(write_logit))             # [3]
    ret = 1.0 - MAX_FORGET * sig(-f32(ret_logit)) # [3]
    return bf16(f32(u)[None, :] * wr[:, None] + f32(R) * ret[:, None])

def q8(y):                                        # MXFP8 dynamic, returns dequantized fp32
    y = f32(y).reshape(-1, 32); amax = np.abs(y).max(1)
    s = pow2_ceil(amax * np.float32(1/448))       # smallest 2^k >= t ; 0 if t == 0 (see 2.3)
    q = fp8_e4m3_rne(np.clip(y / s[:, None], -448, 448))    # 0 where s == 0
    return (q * s[:, None]).reshape(-1)

def lin8(Wq, x):        return bf16(Wq @ q8(x))                         # Wq from section 8.2
def lin16(W, x):        return bf16(f32(W) @ f32(x))
def act(x):             return bf16(np.maximum(0, CLAMP * np.tanh(f32(x) / CLAMP)) ** 2)
def ffn(p, x):          return lin8(p.w2q, act(lin8(p.w1q, x)))         # dense MLP and shared expert

def routed_branch(p, x_sc):
    logit = f32(p.gate) @ f32(x_sc)                                     # fp32 [512]
    score = sig(logit)
    key   = score + p.router_biases
    ids   = argsort_desc_stable_lowest_index_first(key)[:TOPK]
    s     = score[ids]; w = s / s.sum() * ROUTED_SCALE
    z     = lin16(p.down_proj, x_sc)                                    # [768]
    zq    = q8(z)                                                       # Blackwell mode
    y = 0
    for k, e in enumerate(ids):
        a  = act(mxfp4_decode(p.w1[e], p.w1_scale[e]) @ zq)             # [4096]
        y += w[k] * (mxfp4_decode(p.w2[e], p.w2_scale[e]) @ q8(a))      # [768]  (q8 here: note A)
    return lin16(p.up_proj, rmsnorm(bf16(y), p.routed_expert_norm))     # [3072]

def backbone_step(token_id):
    e = tok_embeddings[token_id]                                        # bf16 [3072]
    R = np.stack([e, e, e])                                             # bf16 [3, 3072]
    for b in blocks:                                                    # 40 blocks
        x_mix = read(R, b.att.read_logit, b.attention_norm)
        if b.ffn == "moe":
            x_sc = read(R, b.shortcut_read_logit, b.shortcut_moe_pre_norm)   # same R as x_mix
        m = b.mixer(x_mix)                                              # black box, bf16 [3072]
        R = write(R, b.att.write_logit, b.att.retention_logit, m)
        if b.ffn == "none":
            continue
        x_ffn = read(R, b.ffn.read_logit, b.ffn_norm)
        if b.ffn == "dense":
            u = ffn(b.dense, x_ffn)
        else:
            u = f32(routed_branch(b.moe, x_sc)) + f32(ffn(b.shared, x_ffn))
        R = write(R, b.ffn.write_logit, b.ffn.retention_logit, u)
    h = read(R, readout_read_logit, norm_w)                             # readout + final norm
    logits = f32(output_weight) @ f32(h)                                # fp32 [262144]
    return h, logits

def mtp_step(tok_next, h):                                              # section 10.1
    x  = lin8(mtp_linear_q, np.concatenate([rmsnorm(tok_embeddings[tok_next], mtp_norm_e),
                                            rmsnorm(h, mtp_norm_h)]))
    r0 = x
    r1 = bf16(f32(mtp.attention(rmsnorm(r0, mtp.attention_norm))) + f32(r0))
    f  = bf16(f32(routed_branch(mtp.moe, rmsnorm(r0, mtp.shortcut_moe_pre_norm)))
              + f32(ffn(mtp.shared, rmsnorm(r1, mtp.ffn_norm))))
    h2 = rmsnorm(bf16(f32(f) + f32(r1)), mtp_norm)
    return h2, f32(output_weight) @ f32(h2)
```

LM head: `unemb_logits_in_fp32: true` -> `head_dtype = "float32"` (`cfg.py:636-637`), head
excluded from quantization (`cfg.py:327`), no logit soft-cap (`softmax_tanh_gating: null`,
`model.py:1067-1070`). Recommended sampling from the README: temperature 1.0, top_p 1.0,
min_p 0.005.

---

## 13. Ambiguous / not determinable from the snapshot

The snapshot has the model files but not vLLM core (`vllm/model_executor/layers/...`) nor
FlashInfer. Every item below is tagged [CORE] above.

1. **Routed-expert internals on Blackwell** (`cute.py:214-246`, FlashInfer
   `cute_dsl_fused_moe`, `quant_mode="w4a8"`): whether the post-activation 4096 vector is
   re-quantized to MXFP8 before `W2` (assumed yes); where `h_k`/`a_k` are rounded to BF16; the
   summation order over the 10 experts. The torch fallback (`moe.py:195-199`) rounds the clamp
   to BF16 before squaring; the dense kernel (`mlp.py:32-35`) rounds once at the end.
2. **Experts' input quantizer call site**: the kernel demands FP8 + UE8M0 scales
   (`cute.py:328-337`) and the method declares `kMxfp8Dynamic` (`mxfp4.py:165`); the quantizer
   itself (`mxfp8_e4m3_quantize`) is core. Assumed identical to `wide.py:84-101`
   (interchangeability shown at `sp_residual.py:162-177`).
3. **Activation quantization is mode dependent**: Hopper path uses unquantized activations for
   the experts (`mxfp4.py:400-404`, `mxfp4.py:502-505`). Decision needed: reproduce Blackwell
   W4A8 (the mode the published scores used) or BF16 activations.
4. **MXFP8 linear input quantization when the block does not pre-quantize** (dense/shared `w2`,
   `mtp_linear`): done inside the core MXFP8 linear method. Assumed same algorithm as 2.3.
5. **FP8 weight cast rounding** (`model.py:180`, torch `.to(float8_e4m3fn)`): assumed
   round-to-nearest-even.
6. **Write coefficient dtype**: the fused kernel uses `write_logit`/`retention_logit` in the
   parameter's dtype (`wide.py:179-183`). Parameters are declared fp32 (`wide.py:439`,
   `wide.py:468-471`); if the serving stack casts all parameters to BF16 the sigmoid would be
   taken in BF16. Effect: last-bit differences in two scalar coefficients per stream. Spec
   assumes fp32. Fallback path rounds coefficients to BF16 (`wide.py:476-479`).
7. **Generic RMSNorm** (`routed_expert_norm`, all MTP norms, add+norm with residual): core
   class; formula assumed as 2.1 with the residual add done in BF16.
8. **LM head precision**: `head_dtype = float32` is consumed in core; assumed
   `f32(W) @ f32(h)`.
9. **`indexer.wk` / `indexer.weights_proj`** have no `qscale_weight` in the file although the
   MXFP8 rule is not excluded for them by `fp8s.py`; how the reference loads them (the loader
   asserts every MXFP8 target has a scale, `model.py:1023-1025`) is for the attention spec.
10. **MTP driver loop and cache discipline** (10.2, 10.3): from upstream vLLM's sequential MTP
    proposer; specifically (a) that `h_0` is the post-final-norm hidden, (b) that steps 2..3 feed
    back the MTP output, (c) greedy drafts, (d) the MTP runs over all prompt positions.
11. **Nibble order of packed MXFP4**: taken from the generic reference (`refmx.py:47-48`); the
    Mistral loader passes bytes straight to FlashInfer (`mxfp4.py:92-94`). Not independently
    verifiable from the data alone. Cheap check once the engine runs: a wrong nibble order gives
    garbage logits immediately.
12. **Router GEMM summation order** (`sp_residual.py:179-180`, cuBLAS split-K comment): fp32 router
    logits depend on summation order in the last bits, so near-tie expert selection can differ
    between any two implementations, the reference's own batch sizes included.
13. Multi-GPU machinery (all-reduce fusion, sequence-parallel residual, routed-MoE overlap on a
    side stream: `all_reduce_wide_residual.py`, `sp_residual.py`, `routed_moe_overlap.py`) is
    scheduling only and changes no math for a single device.
