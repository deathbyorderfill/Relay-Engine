# GDP ("Gated DeltaProduct") linear-attention mixer — math spec

Pattern symbol `M` (32 sublayers). Reference class: `MistralGDPAttention`.

Path shorthand used in citations:

- `ML5/` = `/tmp/claude-1000/s/572662617245/scratchpad/nemochonk/ref/vllm/models/mistral/mistral_large5/nvidia/`
- `NS/`  = `/tmp/claude-1000/s/572662617245/scratchpad/nemochonk/ref/vllm/models/nemotron_shortcut/nvidia/` (sibling implementation, same recurrence, different checkpoint packing)
- `T/`   = `/tmp/claude-1000/s/572662617245/scratchpad/nemochonk/ref/tests/models/`
- `CFG`  = `/tmp/claude-1000/s/572662617245/scratchpad/nemochonk/ref/vllm/transformers_utils/configs/mistral.py`

Confidence marks: **[R]** read directly in the reference; **[X]** cross-checked in the sibling implementation or a test; **[I]** inferred, because the code that does it is NOT in the reference tree (see section 9).

Important limitation: the reference tree does not contain vLLM's shared layers (`causal_conv1d_fn/update`, `RMSNormGated`, the vendored FLA kernels) nor the external kernels the mixer calls (cuDNN "Frost" GDP prefill, FlashInfer "Cake" GDP decode). Their math below is taken from the call sites, the docstrings, the in-tree re-implementations that claim bit-identity with them, and the tests. Each such item is marked.

---

## 0. Constants for this checkpoint

From `params.json` `gdp` block, mapped by `CFG:565-572`:

| symbol | value | source |
|---|---|---|
| `D` hidden size | 3072 | `dim` |
| `H` heads (key heads = value heads) | 24 | `n_qk_heads`, `n_v_heads`; equality is required (`CFG:557`) |
| `dk` key/query head dim | 128 | `qk_head_dim` |
| `dv` value head dim | 64 | `v_head_dim` |
| `NH` Householder steps per token | 3 | `num_householder` |
| `K` conv kernel size | 4 | `conv_kernel_size` |
| decay activation | softplus | required (`CFG:559`) |
| decay lower bound | none (`null`) | `linear_decay_lower_bound = None` -> no clamp (`ML5/gdp.py:679-680`) |
| output gate | `mamba2` | required (`CFG:558`) |
| norm eps | 1e-5 | `norm_eps` -> `rms_norm_eps` (`CFG:228`), used by `o_norm` (`ML5/gdp.py:794`) |

Derived (`ML5/gdp.py:723-726`):

- `q_dim = H*dk = 3072`
- `k_dim = H*NH*dk = 9216`
- `v_dim = H*NH*dv = 4608`
- `out_dim = H*dv = 1536`
- `conv_dim = q_dim + k_dim + v_dim = 16896`
- read scale `s = dk^-0.5 = 128^-0.5 = 0.08838834764831845` (`ML5/gdp.py:344`; `T/nemotron_shortcut/test_gdp_kernels.py:81`)

---

## 1. Checkpoint tensors

Real names use `conv1d` (e.g. `layers.0.attention.q_conv1d.weight`, see `spec/tensors.json`). The `convNd` spelling in `spec/tensor_shapes.txt` is only that file's digit-normalisation; there is no `convNd` tensor.

All 13 tensors are stored BF16. No GDP tensor has a `qscale_weight` companion (only the `*`/DSA attention, FFN and shared-expert linears do).

| checkpoint name (`layers.N.attention.`) | shape | role | row layout |
|---|---|---|---|
| `wq.weight` | [3072, 3072] | query projection, no bias | row = `h*128 + i` |
| `wk.weight` | [9216, 3072] | key projection, no bias | row = `h*(3*128) + j*128 + i` (head-major, then Householder step, then dim) |
| `wv.weight` | [4608, 3072] | value projection, no bias | row = `h*(3*64) + j*64 + i` |
| `wo_gate.weight` | [1536, 3072] | output-gate projection, no bias | row = `h*64 + i` |
| `w_decay.weight` | [24, 3072] | decay logit per head, no bias | row = `h` |
| `w_beta.weight` | [72, 3072] | beta logit per (head, step), no bias | row = `h*3 + j` (head-major) |
| `q_conv1d.weight` | [3072, 4] | depthwise conv filter for q channels | `[channel, tap]` |
| `k_conv1d.weight` | [9216, 4] | depthwise conv filter for k channels | `[channel, tap]`, channel index = wk row index |
| `v_conv1d.weight` | [4608, 4] | depthwise conv filter for v channels | `[channel, tap]`, channel index = wv row index |
| `o_norm.weight` | [1536] | per-channel gain of the gated group RMS norm | index = `h*64 + i` |
| `wo.weight` | [3072, 1536] | output projection, no bias | column = `h*64 + i` |
| `decay.A_log` | [24] | per-head log decay rate | `h` |
| `decay.dt_bias` | [24] | per-head decay bias | `h` |

Evidence for the head/step/dim order:

- `q.view(T, H, dk)`, `k.view(T, H, NH, dk)`, `v.view(T, H, NH, dv)` — `ML5/gdp.py:951-959` **[R]**.
- beta: `beta.unflatten(-1, (H, NH))` — `ML5/gdp.py:961-964` **[R]**; confirmed by the fused decode kernel, where weight row `r >= H` maps to step `(r-H) % NH`, head `(r-H) // NH` — `ML5/gdp_decode_prep.py:224-229` **[R]**.
- Householder step `j` uses `k[:, :, j]`, `v[:, :, j]`, `beta[:, :, j]` — `ML5/gdp.py:137-147` (the `transpose(1,2).flatten(0,1)` puts steps of one token consecutively, `j = 0, 1, 2`) **[R]**.

Loader renames / stacking (`ML5/model.py:234-273`, `1042-1048`, `1165-1178`) — pure concatenation along the output-row axis, no value change:

- `wqkv_gate` = rows `[wq ; wk ; wv ; wo_gate]` -> [18432, 3072]. One GEMM, output split `[3072 | 9216 | 4608 | 1536]`.
- `w_decay_beta` = rows `[w_decay ; w_beta]` -> [96, 3072]. Output split `[24 | 72]`.
- `conv1d` = rows `[q_conv1d ; k_conv1d ; v_conv1d]` -> [16896, 4]. Channel order of the conv is therefore `[q 0..3071 | k 3072..12287 | v 12288..16895]`.
- `attention.wo` -> `self_attn.o_proj`; `attention.decay.A_log` -> `self_attn.A_log`; `attention.decay.dt_bias` -> `self_attn.dt_bias`.
- `A_log` and `dt_bias` are loaded into float32 parameters (`ML5/gdp.py:786-789`). The BF16 checkpoint values convert exactly.
- `o_norm.weight` keeps the model dtype (BF16) **[I]** (no cast visible; `weight_dtype=self.o_norm.weight.dtype` at `ML5/gdp.py:821`).

Conv filter time axis: tap index 3 multiplies the CURRENT token, tap 0 the token 3 positions back. `ML5/gdp_decode_prep.py:66-76` unpacks `w0..w3 = weight[c, 0..3]`, and lines `103-106` compute `s0*w0 + s1*w1 + s2*w2 + x*w3` with `s0` the oldest state entry and `x` the new token **[R]**. Same order in `NS/gdp_front.py:122-130` **[X]**.

Precision of the three big linears (`wqkv_gate`, `o_proj`): see open question Q1. Checkpoint evidence says plain BF16 weights and BF16 activations.

---

## 2. Forward for a sequence

Input per token: `x_t` in R^3072, BF16 — the RMS-normed read of the wide residual (`attention_norm`; produced outside the mixer, `ML5/model.py:417-422`, `524-528`). The mixer takes no positions (`ML5/gdp.py:1532-1534`).

Indices: token `t`, head `h` in 0..23, Householder step `j` in 0..2, key dim `i` in 0..127, value dim `m` in 0..63.

### 2.1 Projections (`ML5/gdp.py:1535-1555`)

```
u_t    = Wqkv_gate @ x_t                    # [18432], BF16 output
raw_t  = u_t[0 : 16896]                     # "mixed_qkv": [q | k | v] conv inputs
gate_t = u_t[16896 : 18432]                 # [1536] output-gate logits, no activation here
ab_t   = Wdecay_beta @ x_t                  # [96], BF16 output
a_t    = ab_t[0 : 24]                       # decay logits, per head
b_t    = ab_t[24 : 96].reshape(24, 3)       # beta logits [h, j]
```

No biases anywhere. Both GEMMs output BF16 (the 96-row one accumulates in float32 and stores BF16 in the fused decode path, `ML5/gdp_decode_prep.py:314-324`, `579`; elsewhere it is a BF16 `mm`, `ML5/gdp.py:1636`).

### 2.2 Causal depthwise conv + SiLU (`ML5/gdp.py:1417-1437`, `ML5/gdp_decode_prep.py:96-107`)

Applied independently to each of the 16896 channels `c` of `raw`, over time, BEFORE splitting into heads:

```
acc    = 0                                   (float32)
acc   += f32(raw[t-3, c]) * f32(w[c, 0])
acc   += f32(raw[t-2, c]) * f32(w[c, 1])
acc   += f32(raw[t-1, c]) * f32(w[c, 2])
acc   += f32(raw[t  , c]) * f32(w[c, 3])
y[t,c] = bf16( acc / (1 + exp(-acc)) )       # SiLU, then round to BF16
```

- No conv bias (`None` passed, `ML5/gdp.py:1420`, `1433`).
- Activation is SiLU, applied after the conv, to q, k and v channels alike (`activation="silu"`).
- `raw[t']` for `t' < 0` is the carried conv state (section 4), or 0 for a fresh sequence (`has_initial_state` false).
- The accumulation order above (4 sequential float32 adds, starting from 0, each product formed in float32 and not fused) is what the reference states as bitwise-matching between its decode kernel and the generic one (`ML5/gdp_decode_prep.py:100-101`). `NS/gdp_front.py:122-130` has the same statement order **[X]**.

Split after the conv (`ML5/gdp.py:938-959`):

```
qc[t, h, i]    = y[t, h*128 + i]
kc[t, h, j, i] = y[t, 3072 + h*384 + j*128 + i]
vc[t, h, j, m] = y[t, 12288 + h*192 + j*64 + m]
```

### 2.3 Gates (float32)

Log decay (`compute_log_decay`, `ML5/gdp.py:672-681`; kernel form `ML5/gdp_log_decay.py:31-35`):

```
z        = f32(a[t,h]) + dt_bias[h]
sp       = z                    if z > 20
           log(1 + exp(z))      otherwise          # torch F.softplus, beta=1, threshold=20
g[t,h]   = -exp(A_log[h]) * sp                     # log decay, <= 0
alpha[t,h] = exp(g[t,h])                           # in (0, 1]
```

No lower bound / clamp for this model (`lower_bound = None`).

Beta (`ML5/gdp.py:935-936`):

```
beta[t,h,j] = sigmoid(f32(b[t,h,j]))               # float32; must NOT be rounded to BF16
```

The reference is explicit that beta is computed in float32 because BF16 snaps values above ~0.998 to 1.0 (`ML5/gdp.py:291-293`, `935`).

### 2.4 Key / query L2 normalisation (float32)

Per head vector of length 128 (`use_qk_l2norm_in_kernel=True`, `ML5/gdp.py:200`, `351`, `509`):

```
khat[t,h,j,:] = kc[t,h,j,:] * rsqrt( sum_i kc[t,h,j,i]^2 + 1e-6 )
qhat[t,h,:]   = qc[t,h,:]   * rsqrt( sum_i qc[t,h,i]^2   + 1e-6 )
```

- eps = 1e-6, added to the SUM of squares, inside the rsqrt. `T/nemotron_shortcut/test_gdp_kernels.py:60-62`, `NS/gdp_recur.py:13-14`, `189`, `NS/gdp_splitnorm.py` (kernel body: `xs * rsqrt(square_sum + eps)`) **[X]**.
- Not a unit-norm clamp, no learned scale. Values `vc` are NOT normalised.
- Input is the BF16 conv output widened to float32.

### 2.5 State recurrence (float32) — THE DEFINITION

State per head: `S[h]` in R^(64 x 128), i.e. `[value_dim, key_dim]` (`ML5/gdp.py:181`, `883-887`). Maps a key (128) to a value (64).

For each token `t`, for each head `h` independently (`T/nemotron_shortcut/test_gdp_kernels.py:65-81`; `NS/gdp_recur.py:10-15`, `221-257`; docstring `ML5/gdp.py:169-170`):

```
# 1. decay, once per token, before any update
S <- alpha[t,h] * S

# 2. NH = 3 delta-rule (generalised Householder) updates, in order j = 0, 1, 2
for j in 0, 1, 2:
    p   = S @ khat[t,h,j]                         # [64]   prediction for this key
    r   = f32(vc[t,h,j]) - p                      # [64]   residual
    S  <- S + (beta[t,h,j] * r) outer khat[t,h,j] # rank-1 write, [64,128]

# 3. read, AFTER all three updates of this token
o[t,h] = (S @ qhat[t,h]) * dk^-0.5                # [64]
```

Equivalent transition form (why it is called DeltaProduct):
`S_t = alpha_t * S_{t-1} * prod_{j=0..2} (I - beta_j khat_j khat_j^T) + sum_j beta_j v_j khat_j^T * prod_{j'>j} (I - beta_j' khat_j' khat_j'^T)`.

Points that are easy to get wrong:

- Step `j` uses its own key `khat[.,j]`, value `vc[.,j]` and gate `beta[.,j]`. The query and the decay are per token, not per step.
- Decay is applied only before step 0. The reference expresses steps 1 and 2 as having log-decay 0 (`ML5/gdp.py:132-140`).
- Only the state after step 2 is read with q; intermediate states are never read (`ML5/gdp.py:137-138`, `203`, `511`).
- The token's own keys/values ARE in the state when it is read (write-then-read).
- Coefficient form in the sibling kernel: `cf = (v - dot) * beta`, then `S += k * cf` (`NS/gdp_recur.py:252-255`).
- The read scale is applied to `qhat` before the dot product in the kernels (`NS/gdp_recur.py:194`; FLA convention), and after the dot product in the test reference (`test_gdp_kernels.py:81`). Mathematically identical; last-bit differences possible.

Output of the core: `o[t]` flattened to `[1536]` with index `h*64 + m`, stored BF16 (the output buffer is `hidden_states.new_empty(...)`, model dtype — `ML5/gdp.py:1559-1561`, `1230-1232`).

### 2.6 Gated group RMS norm + output projection (`ML5/gdp.py:792-798`, `1572`)

`o_norm = RMSNormGated(1536, eps=1e-5, group_size=64, norm_before_gate=False, activation="silu")`, called as `o_norm(o, gate)`.

`norm_before_gate=False` means gate first, then normalise (mamba2 style). Per token, per head group `h` (64 channels each; 24 groups):

```
yy[c]  = f32(o[c]) * silu(f32(gate[c]))          # silu(z) = z * sigmoid(z) = z / (1 + exp(-z))
ms[h]  = (1/64) * sum_{c in head h} yy[c]^2
n[c]   = yy[c] * rsqrt(ms[h] + 1e-5) * f32(o_norm.weight[c])
n      -> BF16
```

- RMS norm (no mean subtraction, no bias). The statistic is per head (64 values), NOT over all 1536. The gain is per channel (1536 values), not shared across heads.
- eps = 1e-5 is added to the MEAN of squares.
- Expression verified against the sibling's reproduction of the same layer class with the same arguments (`NS/resid_quant.py:974-1032`, and the Inductor reference `T/nemotron_shortcut/test_resid_quant.py:68-131`) **[X]**. The ML5 path runs FLA's Triton layer-norm kernel (`ML5/gdp.py:813-826`), which is not in the tree **[I]** for the exact op order.

Output projection, no bias:

```
out_t = Wo @ n_t                                 # [3072], BF16
```

`out_t` is the mixer update handed to the wide-residual write (`attention_connection.writer.*`; outside this spec).

---

## 3. Precision map

| stage | compute dtype | stored dtype | source |
|---|---|---|---|
| input `x` | — | BF16 | model dtype |
| `Wqkv_gate @ x` | BF16 GEMM (see Q1) | BF16 | `ML5/gdp.py:1535` |
| `Wdecay_beta @ x` | BF16 GEMM, or float32 accumulation in fused decode | BF16 | `ML5/gdp.py:1112-1129`, `gdp_decode_prep.py:314-324` |
| conv taps | float32 products and sum | BF16 | `gdp_decode_prep.py:100-107` |
| SiLU after conv | float32 | BF16 | same |
| conv state | — | BF16 (cache dtype = model dtype by default) | `ML5/gdp.py:890-902` |
| log decay / alpha | float32 | float32 | `ML5/gdp.py:678` |
| beta sigmoid | float32 | float32 | `ML5/gdp.py:936`, `293` |
| q/k L2 norm | float32 | float32 in decode kernels; see Q4 for prefill | `NS/gdp_recur.py:183-197` |
| delta state `S` | float32 | float32 | `ML5/gdp.py:894-901`, `912`, `919` |
| core output `o` | float32 | BF16 | `ML5/gdp.py:1559` |
| gated RMS norm | float32 | BF16 | `NS/resid_quant.py:998-1032` |
| `Wo @ n` | BF16 GEMM (see Q1) | BF16 | `ML5/gdp.py:1572` |

Eps and scale constants, complete list:

- L2 norm eps: `1e-6` (inside rsqrt, added to sum of squares).
- `o_norm` eps: `1e-5` (added to mean of squares).
- softplus linear threshold: `20.0`.
- read scale: `128^-0.5`.
- No other scale factors, no temperature, no clamps (decay lower bound is null).

---

## 4. Recurrent state carried between calls

Two pieces per sequence per GDP layer (`state_shape`, `ML5/gdp.py:867-888`; dtypes `890-902`).

### 4.1 Conv tail state

- Content: the last `K-1 = 3` RAW conv inputs, i.e. `raw[t-3], raw[t-2], raw[t-1]` — the projection outputs BEFORE the conv and before SiLU (`gdp_decode_prep.py:98-99`, `115`: the stored value is `xv`, the loaded input, not `acc`).
- Shape: `[16896, 3 + num_spec]` (channel-first) or transposed, depending on a global layout flag; `num_spec` extra columns exist only for speculative decoding (section 6). Without speculation: `[16896, 3]`.
- Order: column 0 oldest, column 2 newest (`gdp_decode_prep.py:91-95`).
- Dtype: BF16. Initial value: zeros (a sequence without cached state reads zeros — `has_initial_state`, `NS/gdp_front.py` halo comments "prior tokens -3 .. -1 = conv-state positions 0 .. 2").
- Update for one decode token: `[c0, c1, c2] <- [c1, c2, raw_t]`.
- After a prefill chunk of length L: the last 3 raw inputs of (old state ++ chunk), written to columns 0..2. For `L < 3` this is a shift of the old state.

### 4.2 Delta state

- Shape: `[24, 64, 128]` = `[head, value_dim, key_dim]` (`ML5/gdp.py:883-887`). 184,320 floats = 737,280 bytes per layer per sequence; x32 layers = 23.6 MB per sequence.
- Dtype: float32 (default `mamba_ssm_cache_dtype="auto"` -> float32, "as the trainer keeps it", `ML5/gdp.py:894-901`).
- Initial value: zeros (`ML5/gdp.py:1468-1470`, `1509-1510`).
- Holds the state after the last Householder step of the last processed token.

Nothing else is carried: no positions, no running norms.

---

## 5. Prefill fast paths vs the sequential definition

The sequential recurrence in 2.5 is the definition. The reference's prefill kernels are optimisations of exactly that recurrence:

- FLA path (`gated_delta_net_prefill`, `ML5/gdp.py:160-203`): expands each token into `NH` consecutive steps of a plain gated delta rule, with `g` on step 0 only and `q` on the last step only, then runs FLA's chunked kernel (chunks of 64 steps). The expansion itself is an exact rewrite of 2.5 (zero log-decay = multiply by 1; zero query = unused output).
- cuDNN path (`gated_delta_net_prefill_cudnn_in_pool`, `ML5/gdp.py:229-394`): native GDP kernel, computes gates in-kernel, works in 64-update chunks (`ML5/gdp.py:443-444`).

Mathematically equivalent: yes. The chunked form solves the within-chunk dependency in closed form (triangular system) instead of token by token; same real-number result.

NOT bit-identical to the sequential recurrence — known places:

1. Chunked summation order. The test tolerates state drift of `atol 5e-3` after 200 tokens and output `atol 2e-2` ("The kernel sums in chunks, the reference token by token: over 200 tokens a few state entries drift by ~2.5e-3") — `T/nemotron_shortcut/test_gdp_kernels.py:242-245`.
2. Prefill vs decode kernels differ from each other in the last bits, so the reference itself is not self-consistent between a token processed in prefill and the same token processed as a decode step.
3. Gate math: Cake uses approximate exp/log intrinsics and flushes denormals; the sibling CUDA recurrence uses IEEE `expf/log1pf` and keeps denormals (`NS/gdp_recur.py:27-32`). cuDNN computes softplus/sigmoid in-kernel (`ML5/gdp.py:249-253`, `348-354`) with unknown rounding.
4. Decode-kernel tests only assert `atol 2e-3 / rtol 2e-2` on outputs and `atol 2e-4 / rtol 2e-3` on state against the float reference (`test_gdp_kernels.py:139-140`).
5. Possible BF16 rounding of normalised q/k in the FLA prefill path (Q4).
6. The 96-row decay/beta projection uses different accumulation orders by batch size (`gdp_decode_prep.py:617-678`, `ML5/gdp.py:1118-1129`), then rounds to BF16.

Consequence for us: "bit-faithful" can only mean faithful to the sequential float32 definition; there is no single reference bit pattern to match. A sequential float32 implementation is inside every tolerance the reference tests against.

Prefix-cache checkpoints (optimisation only): the cuDNN prefill can emit the delta state every 64 tokens, plus the matching conv windows, so a later request can resume mid-prompt (`ML5/gdp.py:397-451`, `1471-1507`). Semantics = "state after token 64n"; no math change.

---

## 6. Speculative-decoding verification (state snapshots / rollback)

A verify step processes a window of `W = 1 + num_spec` tokens per sequence: the last accepted token followed by the draft tokens (`ML5/gdp.py:708-715`). With MTP depth 3, `W = 4`.

Delta state (`ML5/gdp.py:465-511`, `514-522`, `1288-1337`):

- Each sequence owns `W` state slots (`state_indices[seq, 0..W-1]`).
- Token `t` of the window writes the state AFTER its three updates to slot `t`.
- The window STARTS from slot `num_accepted_tokens - 1` of the previous step, i.e. the state after the previous step's last accepted token. (`num_accepted_tokens >= 1`; value 1 means only the first token was kept.)
- So rollback is implicit: rejected drafts' snapshots are simply never read; the next step picks the right snapshot by index. No copy-back.
- Ragged windows (fewer drafts) leave their unused slots untouched; negative / null slots are skipped.
- A plain decode (`W = 1`) updates its single slot in place.

Conv state (`gdp_decode_prep.py:80-115`):

- One slot per sequence (the window's column-0 slot, `ML5/gdp.py:1150`, `1319`), but `3 + num_spec` columns long.
- After a verify step the buffer holds `[raw_-2, raw_-1, raw_0, raw_1, ..., raw_{W-1}]` of that window (cols 0,1 = shifted priors; cols `2+t` = window token `t`).
- The next step reads its 3 priors from columns `off, off+1, off+2` with `off = num_accepted_tokens - 1`, i.e. the three raw inputs ending at the last accepted token, then rewrites the buffer as above.
- After a prefill, priors sit in columns 0..2 and `num_accepted_tokens = 1` (off = 0).

Both stores therefore follow the same rule: one snapshot position per window token, and the accepted count selects where the next step starts.

---

## 7. Sequential reference pseudocode (one layer, one sequence)

```python
import numpy as np
f32 = np.float32
H, DK, DV, NH, D = 24, 128, 64, 3, 3072
SCALE = f32(DK ** -0.5)

def bf16(a): ...   # round-to-nearest-even float32 -> bfloat16 -> float32
def silu(a): return a / (f32(1) + np.exp(-a))
def softplus(a): return np.where(a > 20, a, np.log(f32(1) + np.exp(a)))

class GdpState:
    def __init__(self):
        self.conv = np.zeros((3, 16896), f32)      # rows oldest..newest, BF16-valued raw inputs
        self.S    = np.zeros((H, DV, DK), f32)     # [head, value, key]

def gdp_forward(x, st, W):
    """x: [T, 3072] BF16-valued. W: dict of checkpoint tensors as float32.
    Returns [T, 3072]. Mutates st."""
    Wqkvg = np.concatenate([W['wq'], W['wk'], W['wv'], W['wo_gate']], 0)   # [18432, 3072]
    Wab   = np.concatenate([W['w_decay'], W['w_beta']], 0)                 # [96, 3072]
    Wconv = np.concatenate([W['q_conv1d'], W['k_conv1d'], W['v_conv1d']], 0)  # [16896, 4]
    out = np.empty((x.shape[0], D), f32)
    for t in range(x.shape[0]):
        u    = bf16(Wqkvg @ x[t])                  # [18432]
        raw, gate = u[:16896], u[16896:]           # gate: [1536]
        ab   = bf16(Wab @ x[t])                    # [96]
        a, b = ab[:H], ab[H:].reshape(H, NH)       # b[h, j]

        # causal depthwise conv (tap 3 = current token) + SiLU
        acc  = np.zeros(16896, f32)
        acc += st.conv[0] * Wconv[:, 0]
        acc += st.conv[1] * Wconv[:, 1]
        acc += st.conv[2] * Wconv[:, 2]
        acc += raw        * Wconv[:, 3]
        y    = bf16(silu(acc))
        st.conv = np.stack([st.conv[1], st.conv[2], raw])   # keep RAW inputs

        q = y[:3072].reshape(H, DK)
        k = y[3072:12288].reshape(H, NH, DK)
        v = y[12288:].reshape(H, NH, DV)

        # gates, float32
        g     = -np.exp(W['A_log']) * softplus(a + W['dt_bias'])   # [H]
        alpha = np.exp(g)
        beta  = f32(1) / (f32(1) + np.exp(-b))                     # [H, NH]

        # L2 norm, float32
        qh = q * (f32(1) / np.sqrt((q * q).sum(-1, keepdims=True) + f32(1e-6)))
        kh = k * (f32(1) / np.sqrt((k * k).sum(-1, keepdims=True) + f32(1e-6)))

        o = np.empty((H, DV), f32)
        for h in range(H):
            S = st.S[h] * alpha[h]                 # decay once
            for j in range(NH):                    # j = 0, 1, 2
                r  = v[h, j] - S @ kh[h, j]        # [64]
                S += np.outer(beta[h, j] * r, kh[h, j])
            st.S[h] = S
            o[h] = S @ (qh[h] * SCALE)             # read after the 3 updates
        o = bf16(o.reshape(H * DV))

        # mamba2 output gate + per-head RMS norm
        yy = (o * silu(gate)).reshape(H, DV)
        ms = (yy * yy).mean(-1, keepdims=True)
        n  = yy * (f32(1) / np.sqrt(ms + f32(1e-5)))
        n  = bf16(n.reshape(H * DV) * W['o_norm'])

        out[t] = bf16(W['wo'] @ n)
    return out
```

Speculative verify = call the token body `W` times starting from the snapshot selected by the accepted count, saving `(st.S, raw)` after each token (section 6).

---

## 8. Self-test vectors worth building

- Zero state, one token: `S` after step 0 = `beta_0 * v_0 khat_0^T`; checks key/value/beta indexing per step.
- `beta = 1`, orthonormal keys: after 3 steps `S khat_j = v_j` for all j; checks write order and the delta rule sign.
- Same key on all 3 steps: `S khat = v_2 + (1-beta_2)(...)`; distinguishes "delta" from "additive".
- Decay check: `a = +40` -> `z > 20` branch; `a = -40` -> `alpha ~ 1`.
- Token-by-token decode vs one multi-token call must be bit-identical in our engine (the reference cannot promise this; we can).

---

## 9. Ambiguities / not determinable from the tree

**Q1. Are `wqkv_gate` and `o_proj` BF16 or MXFP8 in this checkpoint?**
The layer is built with the model's `quant_config` (`ML5/gdp.py:728-738`, `767-775`) and the README says Nano uses an "MXFP8 trunk". But no GDP linear has a `qscale_weight` tensor in the checkpoint, and the loader asserts that every MXFP8-target linear received one (`ML5/model.py:1023-1025`). So they must load as BF16 with BF16 activations (the wide-residual read only pre-quantises the input when the linear reports an MXFP8 input key, `ML5/wide_residual.py:525-531`). The class that decides this (`mistral_modelopt_mxfp8_mxfp4_mxfp8_routed_experts`) is not in the tree. Treated as BF16 here; `w_decay_beta` and `conv1d` are BF16 by construction (`quant_config=None`, `ML5/gdp.py:742-748`, `779-785`).

**Q2. Exact `causal_conv1d_fn` / `causal_conv1d_update` source.**
Imported from `vllm.model_executor.layers.mamba.ops.causal_conv1d` (`ML5/gdp.py:48-51`), not in the tree. Tap order, float32 accumulation, SiLU form and "state = raw inputs" are taken from the fused decode kernel that claims bitwise equality with it (`ML5/gdp_decode_prep.py:96-115`) and from `NS/gdp_front.py:122-130`. Prefill behaviour for sequences shorter than 3 is from `NS/gdp_front.py` comments only.

**Q3. Exact `RMSNormGated` op order.**
`vllm.model_executor.layers.layernorm.RMSNormGated` is not in the tree. Formula taken from `NS/resid_quant.py:974-1032` (same class, `norm_before_gate=False`, group 64). Unknown in the ML5 kernel: `z*sigmoid(z)` vs `z/(1+exp(-z))`, and `rsqrt(ms+eps)` vs `1/sqrt(ms+eps)`. Last-bit only.

**Q4. Are normalised q/k rounded to BF16 before the recurrence in prefill?**
Decode kernels normalise in float32 and keep float32 (`NS/gdp_recur.py:183-197`). The sibling's prefill pre-normalises and stores BF16 (`NS/gdp_splitnorm.py` docstring: "bf16 store"). ML5 asks the prefill kernel to normalise in-kernel (`ML5/gdp.py:200`, `351`); whether FLA/cuDNN round the result to BF16 is not visible. Spec uses float32 (matches decode and the test reference).

**Q5. FLA (`chunk_gated_delta_rule`, `fused_recurrent_gated_delta_rule`), cuDNN Frost GDP and FlashInfer Cake GDP sources.**
Not in the tree. The recurrence, eps and scale are confirmed through the test reference (`test_gdp_kernels.py:60-81`) and the sibling CUDA kernel that is "CAKE's body, op for op" (`NS/gdp_recur.py:24-25`). cuDNN's own eps / gate rounding are unverified.

**Q6. Softplus form.** `log(1+exp(z))` (`ML5/gdp_log_decay.py:33`, torch `F.softplus`) vs `log1p(exp(z))` (`NS/gdp_recur.py:214`, `NS/gdp_front.py:113`). Threshold test is `z <= 20` -> log form, in all of them. Last-bit only.

**Q7. Read scale placement.** On `qhat` before the dot (kernels) or on the result (test). Last-bit only.

**Q8. Sibling rounds beta to BF16 in prefill** (`NS/gdp_front.py:118-120`: `beta = float(bf16(sigmoid(b)))`). ML5 explicitly does not (`ML5/gdp.py:291-293`, `935-936`; test `T/mistral/test_mistral_large5.py:922-925`). Spec follows ML5: float32 beta.

**Q9. `o_norm.weight` dtype at run time** (BF16 assumed; the fp32 cast in the norm makes this exact either way).

**Q10. Conv/delta state cache dtypes are server options** (`mamba_cache_dtype`, `mamba_ssm_cache_dtype`, `ML5/gdp.py:890-902`). Defaults give BF16 conv state and float32 delta state; a BF16 delta state is a supported non-default (`ML5/gdp.py:469-470`) that we should not copy.
