# NemoChonk Nano 95B-A7B Preview on the Relay engine

Weights: `~/relay/weights/NemoChonk-Nano-95B-A7B-Preview` (`hf download mistralai/NemoChonk-Nano-95B-A7B-Preview`, 63 GB:
MXFP4 routed experts + BF16 trunk whose MXFP8 layers are FP8-rounded at load). Loads in ~20 s, ~56 GiB resident.

Serve: `scripts/serve.sh [addr] [--no-vision]` (OpenAI-compatible; default `127.0.0.1:30001`; takes the GPU lock). Native Pixtral/Mistral-5 vision (`image_url` data URIs, 30-layer ViT + 2×2 patch merger, ~3.1 GiB BF16, 0% text-only overhead) is **enabled by default** — pass `--no-vision` (or `NEMO_VISION=0`) to disable it.

| Path | What |
|---|---|
| `src/nemo.rs`, `kernels/nemo.cu` | forward pass: 40 blocks (32 GDP, 8 sparse attention), 3 wide residual streams, shortcut MoE, MTP head |
| `src/nemo_vision.rs`, `kernels/nemo_vision.cu` | Pixtral 30-layer ViT encoder (axial 2D RoPE, O(1)-memory bidirectional FlashAttention, 2×2 patch merger, GELU-tanh adapter) |
| `kernels/nemo_pf.cu` | prefill kernels for passes of 32 rows or more: experts on the FP8 tensor cores, convolution + recurrence, top-2048 attention (`NEMO_PF=0` = the older path) |
| `src/nemo_engine.rs` | serving: slots, prefix reuse, MTP speculative decoding with exact verification, cost-aware draft length, prompt lookup, sampling with min_p |
| `draft_vocab.bin` | the 49,152 most frequent token ids (u32, falling frequency); drafts are picked among the first 32,768 of them, or among token ids below 49,152 when those fit a request's recent text better (other languages) |
| `src/mistral/` | Tekken tokenizer, chat renderer, output parser (reasoning / tool calls), HTTP endpoints |
| `spec/` | the model's maths, written from Mistral's reference implementation |
| `reference/` | numpy reference forward pass (ground truth for kernel changes; `cmp.py` compares block by block) |
| `eval/`, `bench/` | GSM8K A/B (`ab.sh`), throughput (`tp.py`, `sweep.sh`, `longp.py`) |
| `tools/` | GPU NVFP4 GPTQ v2 calibration (`gptq4_gpu.cu`, `gptq4_gpu.py`) and weight utilities |

### What is read again, and what is not

Each of the `NEMO_SLOTS` conversations keeps up to `NEMO_SAVES` (16) save points, about 28 MB each: at the end of every prompt, every
`NEMO_SAVE_GAP` (8,192) tokens while a prompt is read, and where another prompt went a different way. A request goes on from the
last one that lies in what it shares with any slot:

- the next message of a chat, or the same request again, reads only what is new; an earlier message edited reads from the save point before it;
- a request that was stopped while its prompt was read goes on from the last save point;
- a chat that shares only the beginning (instructions and tools) gets a copy in another slot, also while the first one is answering;
- pictures are compared where they stand in the prompt: adding one reads and encodes only that one.

A copy gives word for word the answer of a prompt read from the start in the same pieces. Reading a prompt in one piece or in two
rounds differently, so a greedy answer after reuse can differ in wording from one without. `cache_salt` keeps requests apart.

Tests: `relay nemo-selftest`, `relay mistral-test <weights> tok_check/vectors.jsonl`, `NEMO_SCORE_CHUNK=4 relay nemo-score`.
Profiling: `NEMO_KPROF=1 relay nemo-bench <weights>` (GPU time per kernel); `NEMO_KPROF=1 relay nemo-pfbench <weights> <ids> [chunk] [lengths]` for prefill;
`relay nemo-pfcheck <weights> <ids> <chunk> <NEMO_PF bits>[:chunk],...` compares the loss and output hash of several prefill settings.

The server reads prompts in chunks of `NEMO_MMAX` (8192) rows, or `NEMO_SHARED_CHUNK` (1024) while other sequences are decoding.
`NEMO_MMAX=4096` saves 1.4 GB and halves the longest pause for a request that arrives during another prompt (about 1 s instead of 2 s), for about 6% slower long prompts.

Reproducibility: a request that runs alone gives bit-identical results however its tokens are split into decode passes. When two or more requests
share a decode pass of 5 to 31 rows, a faster multiply is used that rounds differently, so their results can depend on the other traffic.
`NEMO_G4=0` turns that off (4 mixed streams are then about 7% slower).

Status (2026-12-22, single DGX Spark GB10, 240-matrix GPU GPTQ v2 NVFP4 trunk + exact ReLU² sparse W2). Through the server, previous `main` and
this version alternating, two rounds, averaged; several prompts per task:

| | Previous | **Current** |
|---|---:|---:|
| Prefill, 239 / 767 tokens | 1,342 / 2,672 tok/s | **1,697 / 3,193 tok/s** |
| Prefill, 3.3K / 6.4K tokens | 3,409 / 3,372 tok/s | **4,237 / 4,378 tok/s** |
| Prefill, 27.6K / 47.7K tokens | 3,316 / 3,242 tok/s | **4,132 / 3,990 tok/s** |
| Prose (8 prompts), `T=1.0` / greedy | 81.8 / 85.1 tok/s | **89.6 / 93.8 tok/s** |
| Code, `T=1.0` / greedy | 92.2 / 98.6 tok/s | **105.4 / 109.8 tok/s** |
| Math, `T=1.0` / greedy | 121.6 / 124.1 tok/s | **118.9 / 124.6 tok/s** |
| Edit, `T=1.0` / greedy | 113.0 / 118.3 tok/s | **118.2 / 129.0 tok/s** |
| 4 mixed streams, `T=1.0` / greedy | 134.5 / 143.7 tok/s | **163.9 / 166.5 tok/s** |
| 4 prose streams, `T=1.0` / greedy | 132.3 / 137.0 tok/s | **167.7 / 172.9 tok/s** |
| German / French / Chinese / Russian / Japanese, greedy | 83.0 / 81.3 / 80.2 / 79.9 / 87.3 tok/s | **86.3 / 87.2 / 86.9 / 82.2 / 92.6 tok/s** |
| GSM8K-200 | 195/200 | 194/200 |
| Decode-path loss (`mix1500`) | 2.02229 | 2.02229 |

Runs at `T=1.0` vary by several percent, so the math difference there is noise. The 47.7K prompt and GSM8K were run once. `nemo-selftest` 16/16 and
verify accept 1..4 bit-identical, `mistral-test` 98/98, two `NEMO_SCORE_CHUNK=4` scoring runs byte-identical, prompt results bit-identical for passes
of 512 to 8192 rows.

What changed: a faster NVFP4 unpack in the prompt multiply, shared-memory layouts without bank conflicts, expert weight columns that no token of a tile
uses are not read, 8192-row prompt passes, draft length chosen from calibrated confidence and measured cost, prompt lookup, and drafts from a
table of frequent tokens.

History: the prefill rewrite of 2026-12-21, through the server, before and after on the same day, weights and settings:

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

Decode kernels are unchanged (time per round within 0.3%); the decode differences come from different sampled text. Three prompts per task. Large passes now give bit-identical results for the chunk sizes tested
(300 to 4096 rows). The rewrite also fixes a race: a pass could start before a small host upload had reached the GPU, which made
some prefill runs differ slightly.
