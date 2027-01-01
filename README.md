<p align="center">
  <img src="docs/assets/hero.png" alt="Neural Relay">
</p>

<p align="center">
  <strong>One zero-dependency Rust + CUDA inference engine for NVIDIA DGX Spark (GB10, <code>sm_121a</code>).</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Rust-DEA584?style=flat&colorA=222222&logo=rust&logoColor=white" alt="Rust">
  <img src="https://img.shields.io/badge/CUDA-sm__121a-76B900?style=flat&colorA=222222&logo=nvidia&logoColor=white" alt="CUDA sm_121a">
  <img src="https://img.shields.io/badge/DGX%20Spark-GB10%20240%20GB%2Fs-22D3EE?style=flat&colorA=222222" alt="DGX Spark GB10">
  <img src="https://img.shields.io/badge/deps-zero-34D399?style=flat&colorA=222222" alt="Zero Dependencies">
  <img src="https://img.shields.io/badge/NemoChonk%2095B--A7B-90%20prose%20%7C%204380%20prefill-10B981?style=flat&colorA=222222" alt="NemoChonk 95B-A7B">
  <img src="https://img.shields.io/badge/NemoChonk%20Flash%20422B--A24B-40.8%20code%20%7C%201065%20prefill-14B8A6?style=flat&colorA=222222" alt="NemoChonk Flash 422B-A24B">
  <img src="https://img.shields.io/badge/Qwen4%2035B--A3B-256%20code%20%7C%20137%20prose-38BDF8?style=flat&colorA=222222" alt="Qwen4 35B-A3B">
  <img src="https://img.shields.io/badge/Muse--Glimmer%201.5%2030B-206%20edit%20%7C%20105%20math%20%7C%20307%204--stream-A78BFA?style=flat&colorA=222222" alt="Muse-Glimmer 1.5 30B">
</p>

```
engine/                 shared core: CUDA driver bindings, weight loader, tensor-core GEMM library, HTTP/serving helpers, tokenizer utils
  src/  kernels/
models/                 production models (promoted from demobuilds); one folder each: src/ kernels/ scripts/ spec/ eval/ bench/
scripts/demobuild.sh    create / list / drop demobuilds
docs/PROMOTE.md         the gates a demobuild passes before it reaches main
docs/TELEMETRY.md       Nemo and Nemo Trellis health and metrics contract
```

## Promoted Models

<p align="center">
  <img src="docs/assets/spark-speed.png" alt="Bar charts of tokens per second on one DGX Spark. Code, one request: NemoChonk Nano 105, NemoChonk Flash 41, Qwen4 256, Muse Glimmer 100. Prose: 90, 33, 137, 47 to 59. Four requests at once: 164, not measured, 376, 307. Reading the prompt: 4,378, 1,065, 8,128, 1,522." width="900" />
</p>

### NemoChonk Nano 95B-A7B (`models/nemochonk-nano-95b/`)

For Nano and Trellis, `RELAY_MODEL_ALIASES=gx10-active` advertises an additional
name in `/v1/models`. Multiple names can be comma-separated. Aliases are read
at startup and do not change the loaded model or response model name.
For Nano, Trellis and Flash, set `RELAY_METRICS=1` to enable the unauthenticated
Prometheus endpoint; it is disabled by default.
Set `RELAY_ALLOW_TCP_HALF_CLOSE=1` to allow clients to half-close their write
side; see `docs/TELEMETRY.md` for the cancellation tradeoff.

240-matrix GPU GPTQ v2 NVFP4 trunk + exact ReLU² activation-sparse column-major routed expert W2 (`531 GB/s` effective) + fused MTP speculative decoding with exact verification, cost-aware drafting and prompt lookup + built-in **Pixtral/Mistral-5 Vision** (on by default; pass `--no-vision` or `NEMO_VISION=0` to disable) on a single NVIDIA DGX Spark GB10 (240 GB/s):

| Metric (Single DGX Spark GB10) | Previous `main` | **Current (`main`)** |
|---|---:|---:|
| **Prose, 1 stream** (`T=1.0` / greedy) | 81.8 / 85.1 tok/s | **89.6 / 93.8 tok/s** |
| **Code, 1 stream** | 92.2 / 98.6 tok/s | **105.4 / 109.8 tok/s** |
| **Math, 1 stream** | 121.6 / 124.1 tok/s | **118.9 / 124.6 tok/s** |
| **Edit, 1 stream** | 113.0 / 118.3 tok/s | **118.2 / 129.0 tok/s** |
| **4 mixed streams, aggregate** | 134.5 / 143.7 tok/s | **163.9 / 166.5 tok/s** |
| **4 prose streams, aggregate** | 132.3 / 137.0 tok/s | **167.7 / 172.9 tok/s** |
| **Prefill, served (0.8K / 6.4K prompt)** | 2,672 / 3,372 tok/s | **3,193 / 4,378 tok/s** |
| **Prefill, served (28K / 48K prompt)** | 3,316 / 3,242 tok/s | **4,132 / 3,990 tok/s** |
| **GSM8K-200** | 195/200 | **194/200 (97.0%)** |
| **Decode-path loss (`mix1500`)** | 2.02229 | **2.02229** |

Both builds were measured on 2026-12-22 and averaged over two alternating rounds with several prompts per task (the 48K prompt and GSM8K: one run each). Earlier versions of this table used one prompt per task; on those, code and math came out higher than on average. Details: [model README](models/nemochonk-nano-95b/README.md).

### NemoChonk Nano 95B-A7B, trellis weights ([`models/nemochonk-nano-95b-trellis/`](models/nemochonk-nano-95b-trellis/README.md))

The same model as a separate, smaller build: about 43 GiB of weights in memory instead of 56, faster decoding, and level scores on GSM8K and MMLU-Pro. **[Weights, quantized by us](https://huggingface.co/sdworld/NemoChonk-Nano-95B-A7B-Trellis-Relay)** (49.7 GB).

| Metric (Single DGX Spark GB10) | NVFP4 build | **Trellis build** |
|---|---:|---:|
| **Prose, 1 stream** (`T=1.0` / greedy) | 84.4 / 86.2 tok/s | **91.3 / 102.9 tok/s** |
| **Code, 1 stream** | 97.4 / 105.0 tok/s | **116.2 / 124.8 tok/s** |
| **Math, 1 stream** | 116.6 / 120.8 tok/s | **140.0 / 151.3 tok/s** |
| **4 mixed streams, aggregate** | 158.3 / 161.8 tok/s | **185.5 / 209.8 tok/s** |
| **Prefill, served (0.8K / 6.4K / 28K prompt)** | 3,242 / 4,447 / 4,151 tok/s | **3,646 / 5,297 / 4,906 tok/s** |
| **GSM8K, all 1,319 questions** | 1,281 | **1,280** |

Measured with one script on Preview weights (NVFP4 on 2026-12-27, trellis on 2026-12-29, its prefill on 2026-12-30); the NVFP4 table above used other prompts.

### NemoChonk Flash 422B-A24B ([`models/nemochonk-flash-422b/`](models/nemochonk-flash-422b/README.md))

**New: [2-bit weights](https://huggingface.co/sdworld/NemoChonk-Flash-422B-A24B-2bit-Relay)** (88 GiB): 46 tok/s over prose, code, math and editing (greedy), prefill about 1,280 tok/s. [How to run them](models/nemochonk-flash-422b/README.md#2-bit-weights).

Losslessly dead-neuron-pruned 16 early Clamped-ReLU² MoE layers (`-17.1 GiB` in `H16-NVFP2-Dual-G64`) + 2-row/warp fused-`H16` MoE decode & 8-warp smem Tensor-Core prefill + 16-head MQA FlashAttention + 376-matrix GPU GPTQ `LM3` / hardware `NVFP4` dual-trunk checkpoint + Depth-6 MTP + N-gram speculative decoding with **256K context** on a single NVIDIA DGX Spark GB10:

| Metric (Single DGX Spark GB10) | Unpruned Baseline | **Pruned `NVFP4` (`LM3=0`)** | **Pruned `GPTQ-LM3` (`LM3=1`)** |
|---|---:|---:|---:|
| **Weights / Free RAM (`256K` ctx)** | 109.5 GiB / ~8 GiB | **94.3 GiB / 13.8 GiB** *(`MMAX=4096`; 16.4 at 1024)* | **92.4 GiB / 18.3 GiB** *(`MMAX=1024`)* |
| **Code / Edit / Math / Prose (`mass=0.85`)** | — | 34.0 / **38.1** / **36.8** / 31.6 tok/s | **40.8** / 29.6 / 35.3 / **32.7** tok/s |
| **Prose / Math (`mass=0.75`)** | — | **46.3** / 36.4 tok/s | **38.8** / **39.8** tok/s |
| **Served, greedy: Prose / Code / Math / Edit (`mass=0.80`)** | — | 27.1 / 31.6 / **43.6** / 39.3 tok/s | — |
| **GSM8K-200 Accuracy & Decode** | 195/200 @ 38.8 tok/s | 193/200 (96.5%) @ 37.9 tok/s *(`mass=0.80`)* | **195/200 (97.5%) @ 40.9 tok/s** *(2.94 tok/rd)* |
| **Prefill, 4096-row passes** | ~330 tok/s *(1024 rows)* | **1,065 tok/s** *(served, 6K prompt; previously 766)* | **806 tok/s** *(engine-level; previously 590 peak)* |
| **Served prefill (0.8K / 28K / 90K prompt)** | — | 648 / **1,048** / **994** tok/s *(previously 810 / 675 / 461)* | — |
| **Decode-path loss (`mix1500`)** | — | **2.0739** *(Top-1 60.31%)* | 2.1012 *(Top-1 60.37%)* |

Served rows, prefill rows and the `NVFP4` GSM8K result were measured on 2026-12-21; the other rows are from the original promotion. Prompts under about 1K tokens read slower than before (exact activations instead of 4-bit ones). Details: [model README](models/nemochonk-flash-422b/README.md).

### Qwen4-35B-A3B + DFlash2 ([`models/qwen4-35b-a3b/`](models/qwen4-35b-a3b/README.md))

2.625-bpw **H32-SF4D64** (default) and **NVFP4** checkpoints with row-shape-invariant greedy decode (`FERRITE_ROWINV=1`), lossless 0-TV sampled speculative decoding (DDTree + TreeWY), 128B-coalesced BF16-MMA kernels, and 8 concurrent 264k-context slots (~13–15 s cold boot) on a single NVIDIA DGX Spark GB10:

| Metric (SparkModelBench, Single DGX Spark GB10) | **Relay / Ferrite (H32-SF4D64)** |
|---|---:|
| **SparkModelBench Total** | **83.6** *(quality 20.0, fidelity 19.5)* |
| **Code (5/5 checks)** | **256 tok/s** |
| **Prose** | **137 tok/s** |
| **Structured** | **367 tok/s** |
| **1-Stream / 4-Stream / 8-Stream** | **200 / 376 / 492 tok/s** |
| **Prefill (8K / 128K / 256K)** | **8,128 / 7,411 / 7,115 tok/s** |
| **Determinism & Oracle** | `test-rowseq` PASS (0 flips), `test-prefilldet` PASS, `q4-oracle` 618/708 |

### Muse-Glimmer-1.5-30B + DFlash-2 ([`models/muse-glimmer-30b/`](models/muse-glimmer-30b/README.md))

Dense 52-layer model on its published NVFP4 weights (14.5 GB read per pass, nothing requantised) with its DFlash-2 drafter: weights laid out in reading order and brought into L2 ahead of the kernels, draft trees of up to 47 nodes chosen with the request's own random numbers and with what the model itself predicted in earlier passes. Output is bit-identical to plain decoding:

| Metric (Single DGX Spark GB10) | **Muse-Glimmer-1.5-30B (NVFP4 + DFlash-2)** |
|---|---:|
| **Agent coding tasks (4 tasks, `T=1.0`, 1 stream)** | **73 tok/s** *(2026-12-22: 49.7)* |
| **Decode (greedy, 1 stream)** | **184 edit / 107 code / 105 math / 57–62 prose tok/s** *(plain: 16)* |
| **Decode (`T=1.0`, 1 stream)** | **206 edit / 100 code / 101 math / 47–59 prose tok/s** |
| **4-Stream Aggregate (GSM8K)** | **307 tok/s** *(2026-12-22: 202)* |
| **Round timing (48 rows)** | **8 ms draft + 63–66 ms verify** *(60 ms at the memory's full rate)* |
| **Prefill, served (3.5K / 28K / 90K prompt)** | **1,522 / 1,379 / 1,114 tok/s** |
| **GSM8K-300 (greedy, low effort)** | **297/300 (99.0%)** |
| **Parity** | **4,500/4,500 tokens identical to plain decoding** (`T=0`, `0.6` and `1`) |

## On the Spark

```
~/relay/Relay-Engine    this repository (main = promoted, production-ready work)
~/relay/weights         model weights, one folder per model (not in git; ~/models links here; override with RELAY_WEIGHTS)
~/relay/demobuilds      per-model worktrees on demo/<model>/<name> branches where optimisation happens
~/relay/gpu.lock        held by whichever model server or benchmark owns the GPU
```

`main` holds the engine and every promoted model; it builds one binary, `target/release/relay`. A model in progress lives
on its own branch, `demo/<model>`, checked out at `~/relay/demobuilds/<model>`, where it is built, served and optimised until it
passes `docs/PROMOTE.md` and is merged.

## License

Source-available, all rights reserved. You may view, clone, fork, build and use this software as it is. Modifying it
or redistributing it needs written permission from the owner first, and it may never be relabelled or presented as
someone else's work. See [LICENSE](LICENSE); to ask, open an issue.
Parts that come from others are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
