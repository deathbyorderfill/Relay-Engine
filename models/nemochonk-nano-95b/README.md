# NemoChonk Nano 95B-A7B Preview on the Relay engine

Weights: `~/relay/weights/NemoChonk-Nano-95B-A7B-Preview` (`hf download mistralai/NemoChonk-Nano-95B-A7B-Preview`, 63 GB:
MXFP4 routed experts + BF16 trunk whose MXFP8 layers are FP8-rounded at load). Loads in ~20 s, ~56 GiB resident.

Serve: `scripts/serve.sh [addr]` (OpenAI-compatible; default 127.0.0.1:30001; takes the GPU lock).

| Path | What |
|---|---|
| `src/nemo.rs`, `kernels/nemo.cu` | forward pass: 40 blocks (32 GDP, 8 sparse attention), 3 wide residual streams, shortcut MoE, MTP head |
| `src/nemo_engine.rs` | serving: slots, prefix reuse, MTP speculative decoding with exact verification, sampling with min_p |
| `src/mistral/` | Tekken tokenizer, chat renderer, output parser (reasoning / tool calls), HTTP endpoints |
| `spec/` | the model's maths, written from Mistral's reference implementation |
| `reference/` | numpy reference forward pass (ground truth for kernel changes; `cmp.py` compares block by block) |
| `eval/`, `bench/` | GSM8K A/B (`ab.sh`), throughput (`tp.py`, `sweep.sh`, `longp.py`) |

Tests: `relay nemo-selftest`, `relay mistral-test <weights> tok_check/vectors.jsonl`, `NEMO_SCORE_CHUNK=4 relay nemo-score`.
Profiling: `NEMO_KPROF=1 relay nemo-bench <weights>` (GPU time per kernel).

Status (2026-12-18, single DGX Spark): prose 43-44 / code 46-52 / maths 62-67 tok/s single stream at temperature 1.0,
~69 tok/s over 4 streams; prefill ~1,000 tok/s up to 12k tokens; GSM8K-500 greedy 96.8-97.8 %. Decode reads weights at ~83 %
of the box's 240 GB/s.
