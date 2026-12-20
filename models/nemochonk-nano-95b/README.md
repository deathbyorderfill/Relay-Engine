# NemoChonk Nano 95B-A7B Preview on the Relay engine

Weights: `~/relay/weights/NemoChonk-Nano-95B-A7B-Preview` (`hf download mistralai/NemoChonk-Nano-95B-A7B-Preview`, 63 GB:
MXFP4 routed experts + BF16 trunk whose MXFP8 layers are FP8-rounded at load). Loads in ~20 s, ~56 GiB resident.

Serve: `scripts/serve.sh [addr] [--no-vision]` (OpenAI-compatible; default `127.0.0.1:30001`; takes the GPU lock). Native Pixtral/Mistral-5 vision (`image_url` data URIs, 30-layer ViT + 2×2 patch merger, ~3.1 GiB BF16, 0% text-only overhead) is **enabled by default** — pass `--no-vision` (or `NEMO_VISION=0`) to disable it.

| Path | What |
|---|---|
| `src/nemo.rs`, `kernels/nemo.cu` | forward pass: 40 blocks (32 GDP, 8 sparse attention), 3 wide residual streams, shortcut MoE, MTP head |
| `src/nemo_vision.rs`, `kernels/nemo_vision.cu` | Pixtral 30-layer ViT encoder (axial 2D RoPE, O(1)-memory bidirectional FlashAttention, 2×2 patch merger, GELU-tanh adapter) |
| `src/nemo_engine.rs` | serving: slots, prefix reuse, MTP speculative decoding with exact verification, sampling with min_p |
| `src/mistral/` | Tekken tokenizer, chat renderer, output parser (reasoning / tool calls), HTTP endpoints |
| `spec/` | the model's maths, written from Mistral's reference implementation |
| `reference/` | numpy reference forward pass (ground truth for kernel changes; `cmp.py` compares block by block) |
| `eval/`, `bench/` | GSM8K A/B (`ab.sh`), throughput (`tp.py`, `sweep.sh`, `longp.py`) |
| `tools/` | GPU NVFP4 GPTQ v2 calibration (`gptq4_gpu.cu`, `gptq4_gpu.py`) and weight utilities |

Tests: `relay nemo-selftest`, `relay mistral-test <weights> tok_check/vectors.jsonl`, `NEMO_SCORE_CHUNK=4 relay nemo-score`.
Profiling: `NEMO_KPROF=1 relay nemo-bench <weights>` (GPU time per kernel).

Status (2026-12-19, single DGX Spark GB10, 240-matrix GPU GPTQ v2 NVFP4 trunk + exact ReLU² sparse W2):
- Single stream (`T=1.0`): **79.5 tok/s** 4-prompt prose, **84.6 tok/s** single prose, **104.3 tok/s** code, **130.4 tok/s** math (**86.4 / 101.2 / 120.8 tok/s** greedy).
- 4-stream aggregate: **131.4 tok/s** (`T=1.0`), **158.3 tok/s** (greedy).
- Prefill (256 rows): **1,350 tok/s**.
- Quality: **GSM8K-200 195/200 (97.5%)** at **143.6 tok/s** aggregate; `mix1500` decode-path NLL **2.02229** (uncensored, better than 2.02386 baseline); `nemo-selftest` 16/16 + verify accept 1..4 bit-identical; `mistral-test` 98/98; byte-identical deterministic `NEMO_SCORE_CHUNK=4` scoring.
