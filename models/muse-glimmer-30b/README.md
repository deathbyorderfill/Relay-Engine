# Muse Glimmer 1.5 30B (`models/muse-glimmer-30b/`)

Single DGX Spark (GB10) engine for **Muse-Glimmer-1.5-30B** (dense, 52 layers, text only) from the published NVFP4 checkpoint, with its
DFlash-2 drafter for speculative decoding. Drafted output is token-identical to plain decoding, also when sampling with a fixed seed.

## Run

```bash
cargo build --release
models/muse-glimmer-30b/scripts/serve_glimmer.sh            # OpenAI-compatible API on 0.0.0.0:30000, takes ~/relay/gpu.lock
```

Weights: `~/relay/weights/Muse-Glimmer-1.5-30B-NVFP4` and `...-NVFP4-assistant` (drafter). Settings are listed in the script.
Not supported: images and video (HTTP 400), namespace tools.

## Measured (2026-12-21, one Spark)

| | |
|---|---|
| Decode, one stream, greedy, 200-250 tokens | math 89, edit 84, code 75, prose 42-45 tok/s (plain greedy without drafter: 14.0) |
| Decode, one stream, temperature 1 | edit 103, math 73, code 59, prose 38-56 tok/s |
| 4 streams (GSM8K) | 202 tok/s total |
| Prompt | 1,195 tok/s at 3.5k tokens, 1,116 at 28k, 933 at 90k (2026-12-22, see below) |
| One round | draft 10.8 ms + verify 75.4-76.8 ms for 24 rows (14.6 GiB of weights per pass, memory roof 238 GB/s = 65.8 ms) |

| Gate | Result |
|---|---|
| GSM8K-300, greedy, low effort | 297/300 = 99.0 % |
| Loss on 12,252 tokens of repository text | 0.7126 (`win=1024`: 0.7761, `win=8192`: 0.6162), top-1 83.79 %, same in two runs |
| Against the NumPy reference (`ref/glimmer_ref.py`) | top-1 126/128 and 16/16, mean KL 8e-4 and 5.8e-5 |
| Drafted = plain decoding, greedy and temperature 1 with the same seed | 200/200 on 7 prompts + 250/250 on 3 prose prompts (greedy & `T=1`) |
| Needles at 2k-103k tokens, tool loop (`eval/gates.py`) | all found; 6/6 runs fixed the bugs, no repeated calls |

## What makes it fast

- `gl_g4*`: NVFP4 matrix kernels for 1-32 rows that read weights in long contiguous runs (204-236 GB/s), widen 4-bit values with one
  multiply, and stage the input tile through shared memory (`gl_g4x`, `GLIMMER_G4_XSMIN=6656`) for all `K >= 6656` projections (`qkv`, `gate_up`, `down`, `lm_head`). Verifying 24 tokens costs 75.4-76.8 ms.
- Vectorized `uint4` (8-BF16) `gl_add_norm` and `gl_swiglu` epilogues in the `GLIMMER_A4=0` fast path, keeping BF16 activations exact.
- `gl_attn_*`: all query heads of a KV head and up to 8 rows share one scan of the keys. Tiles are assigned to splits by absolute
  position with a fixed split count (`GLIMMER_NS_SWA=8` on the 39 SWA-2048 layers, 24 on global layers), so a token's result does not depend on what it is batched with.
- Lossless 125,894-row drafter `lm_head` sub-head (`GLIMMER_SUBHEAD=1`, `0` disables): gathers unmodified NVFP4 rows for printable ASCII BPE tokens + English typographic punctuation (`— – ‘ ’ “ ” …`) + special tokens into a compact matrix (`-1.3 ms` per draft round, `0.00` lost acceptance on English prose, token-identical verified output).
- `GLIMMER_A4=0`: MLP activations stay 16 bit. The 4-bit mode is lossier (loss 0.7236) and very sensitive to rounding.

## Prefill rewrite, 2026-12-22

Both builds served the same prompts, default settings, one stream.

| Prefill | Previous | Now | Change |
|---|---:|---:|---:|
| 904 tokens | 930 tok/s | **1,088 tok/s** | +17% |
| 3,454 tokens | 964 tok/s | **1,195 tok/s** | +24% |
| 6,536 tokens | 942 tok/s | **1,166 tok/s** | +24% |
| 27,754 tokens | 897 tok/s | **1,116 tok/s** | +24% |
| 90,154 tokens | 769 tok/s | **933 tok/s** | +21% |

| Same-day comparison | Previous | Now |
|---|---:|---:|
| GSM8K-200, 4 streams | 197/200 @ 201.5 tok/s | 196/200 @ 202.1 tok/s |
| Tokens per round, 32 passages | 3.99 | 4.01 |

- `glp_gemm` (`engine/kernels/fp4_tile.h`, shared with NemoChonk Flash): 128 x 128 tiles, NVFP4 weights decoded exactly to BF16. Its error against
  f64 products equals the older kernel's (1.656e-3, all of it BF16 output rounding). Paired loss: +0.0016 +- 0.0006 on one text, -0.0003 +- 0.0004 on another.
- `gl_attn_t16`: 16 rows per attention block in prompt passes, about 10% faster.
- Used for passes of 224 rows and more; shorter ones stay on the decode kernels, which are faster there. `GLIMMER_PF=0` turns it off.
- Results do not depend on the pass size: 1024, 2048 and 4096 rows give identical K/V.

## Branching drafts

The drafter proposes 16 candidates for each of 15 positions; the selector (on the CPU) grows the likeliest 23 nodes into a tree, and one pass
checks all of them (`gl_attn_tree`). The engine draws each token from the target's own distribution and follows it down the tree while it
finds it there. A row looks its ancestors up in the places they have in plain decoding, so results are bit-identical. `gl_compact` then
moves the accepted K/V together. `GLIMMER_ROWS` (24), `GLIMMER_FLOOR` (0.01), `GLIMMER_BRANCH=0` for a single path.

Limits, from `relay glimmer-tree` (tokens per round on prose, greedy): one path 2.5, 31 nodes 3.4, 255 nodes 3.8, a perfect choice among
the drafter's 16 candidates 4.3. At 63 ms per round and a free drafter that perfect choice would give 69 tok/s, so prose cannot pass
that without fewer weight bytes or a better drafter. Tried and dropped: drafting from the first 32-98 thousand vocabulary entries only
(2-3 ms less per draft, but fewer accepted tokens).

## Overlapped launches: a trap

A kernel argument marked `const T* __restrict__` loads as constant data, and the assembler may move such a load above `PDL_WAIT`, so the
kernel reads stale input: valid output, fewer accepted drafts, different runs each time. Omit `__restrict__` on inputs written by the
previous kernel, and check the machine code (`cuobjdump -sass`: no `LDG` of such data before `ACQBULK`). The Qwen4 `df_topk16_p2` kernel
has this problem; Glimmer no longer uses it.

## Tools

`relay glimmer-bench <model> <drafter|-> <dir of .ids> [tokens]`, `glimmer-score <model> <ids> [window]`, `glimmer-pass <model> <rows,..> [ctx]`,
`glimmer-gemm <model> <rows,..>`, `glimmer-ref <model> <refdir>`,
`glimmer-pfbench <model> <ids> <rows> <lengths>`, `glimmer-pfcheck <model> <ids> <bits:rows,..> [tokens]`, `glimmer-pfexact <model> <ids>`, `eval/gsm.py`, `eval/gates.py`, `tok_check/check.py`.
