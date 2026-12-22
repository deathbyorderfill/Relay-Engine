# NemoChonk Nano 95B-A7B Preview on the Relay engine

Weights: `~/relay/weights/NemoChonk-Nano-95B-A7B-Preview` (`hf download mistralai/NemoChonk-Nano-95B-A7B-Preview`, 63 GB:
MXFP4 routed experts + BF16 trunk whose MXFP8 layers are FP8-rounded at load). Loads in ~20 s, ~56 GiB resident.

Serve: `scripts/serve.sh [addr] [--no-vision]` (OpenAI-compatible; default `127.0.0.1:30001`; takes the GPU lock). Native Pixtral/Mistral-5 vision (`image_url` data URIs, 30-layer ViT + 2×2 patch merger, ~3.1 GiB BF16, 0% text-only overhead) is **enabled by default** — pass `--no-vision` (or `NEMO_VISION=0`) to disable it.

| Path | What |
|---|---|
| `src/nemo.rs`, `kernels/nemo.cu` | forward pass: 40 blocks (32 GDP, 8 sparse attention), 3 wide residual streams, shortcut MoE, MTP head |
| `src/nemo_vision.rs`, `kernels/nemo_vision.cu` | Pixtral 30-layer ViT encoder (axial 2D RoPE, O(1)-memory bidirectional FlashAttention, 2×2 patch merger, GELU-tanh adapter) |
| `kernels/nemo_pf.cu` | prefill kernels for passes of 32 rows or more: experts on the FP8 tensor cores, convolution + recurrence, top-2048 attention (`NEMO_PF=0` = the older path) |
| `src/nemo_engine.rs` | serving: slots, prefix reuse, MTP speculative decoding with exact verification, sampling with min_p |
| `src/mistral/` | Tekken tokenizer, chat renderer, output parser (reasoning / tool calls), HTTP endpoints |
| `spec/` | the model's maths, written from Mistral's reference implementation |
| `reference/` | numpy reference forward pass (ground truth for kernel changes; `cmp.py` compares block by block) |
| `eval/`, `bench/` | GSM8K A/B (`ab.sh`), throughput (`tp.py`, `sweep.sh`, `longp.py`) |
| `tools/` | GPU NVFP4 GPTQ v2 calibration (`gptq4_gpu.cu`, `gptq4_gpu.py`) and weight utilities |

Tests: `relay nemo-selftest`, `relay mistral-test <weights> tok_check/vectors.jsonl`, `NEMO_SCORE_CHUNK=4 relay nemo-score`.
Profiling: `NEMO_KPROF=1 relay nemo-bench <weights>` (GPU time per kernel); `NEMO_KPROF=1 relay nemo-pfbench <weights> <ids> [chunk] [lengths]` for prefill;
`relay nemo-pfcheck <weights> <ids> <chunk> <NEMO_PF bits>[:chunk],...` compares the loss and output hash of several prefill settings.

The server reads prompts in chunks of `NEMO_MMAX` (4096) rows, or `NEMO_SHARED_CHUNK` (1024) while other sequences are decoding.

Status (2026-12-19, single DGX Spark GB10, 240-matrix GPU GPTQ v2 NVFP4 trunk + exact ReLU² sparse W2):
- Single stream (`T=1.0`): **79.5 tok/s** 4-prompt prose, **84.6 tok/s** single prose, **104.3 tok/s** code, **130.4 tok/s** math (**86.4 / 101.2 / 120.8 tok/s** greedy).
- 4-stream aggregate: **131.4 tok/s** (`T=1.0`), **158.3 tok/s** (greedy).
- Quality: **GSM8K-200 195/200 (97.5%)** at **143.6 tok/s** aggregate; `mix1500` decode-path NLL **2.02229** (uncensored, better than 2.02386 baseline); `nemo-selftest` 16/16 + verify accept 1..4 bit-identical; `mistral-test` 98/98; byte-identical deterministic `NEMO_SCORE_CHUNK=4` scoring.

Prefill rewrite (2026-12-21), through the server, before and after on the same day, weights and settings:

| | Before | **After** |
|---|---:|---:|
| Prefill, 239 tokens | 1,169 tok/s | **1,411 tok/s** |
| Prefill, 767 tokens | 1,624 tok/s | **2,717 tok/s** |
| Prefill, 3.3K tokens | 1,631 tok/s | **3,432 tok/s** |
| Prefill, 27.6K tokens | 1,262 tok/s | **3,339 tok/s** |
| Prefill, 47.7K tokens | 1,054 tok/s | **3,220 tok/s** |
| Prose / code / math / edit, `T=1.0` | 79.1 / 93.7 / 116.1 / 111.4 tok/s | 81.2 / 92.9 / 124.2 / 114.1 tok/s |
| Prose / code / math / edit, greedy | 83.0 / 96.5 / 123.3 / 122.9 tok/s | 83.6 / 98.4 / 123.8 / 118.4 tok/s |
| 4 streams, `T=1.0` / greedy | 133.8 / 142.3 tok/s | 131.2 / 142.7 tok/s |
| GSM8K-200 | 195/200 | 195/200 |

Decode kernels are unchanged (time per round within 0.3%); the decode differences come from different sampled text. Three prompts per task
here, so the values differ from the single-prompt `tp.py` figures above. Large passes now give bit-identical results for the chunk sizes tested
(300 to 4096 rows). The rewrite also fixes a race: a pass could start before a small host upload had reached the GPU, which made
some prefill runs differ slightly.
