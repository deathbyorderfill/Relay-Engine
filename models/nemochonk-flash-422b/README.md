# NemoChonk Flash 422B-A24B (`models/nemochonk-flash-422b/`)

Single-DGX-Spark (GB10, `sm_121a`, 128 GB unified RAM) inference engine for **NemoChonk-Flash-422B-A24B** with up to **256K context** and built-in MTP + N-gram speculative decoding.

## Architecture & Optimizations

- **Lossless Dead-Neuron Pruning (`L05..L40`)**: The 16 early Clamped-ReLU² MoE layers are losslessly narrowed (`cal_rel_l2 = 0.0`), removing ~34.1 GiB in MXFP4 (`-17.1 GiB` in `H16-NVFP2-Dual-G64`) while leaving all 512 experts/layer, all 20 late MoE layers (`L42..L86`), and all 512 MTP routed experts untouched.
- **Dual-Trunk Checkpoint**:
  - `FLASH_TRUNK_LM3=0` (**NVFP4 4.5-bit trunk**, `94.3 GiB` weights): exact BF16 Tensor-Core prefill (`1,065 tok/s` served at 6K, `994 tok/s` at 90K), sharpest logits (`NLL=2.0739`), highest MTP acceptance (`2.69 tok/rd`) — recommended for long-context agentic/tool-calling workloads.
  - `FLASH_TRUNK_LM3=1` (**376-matrix GPU GPTQ `H16-LM3-Dual-G32` 3.25-bit trunk**, `92.4 GiB` weights): `95.9%` Hessian quantization error reduction vs RTN (`GPTQ/RTN = 0.0414`), fastest single-stream decode (`40.8 tok/s` Code, `40.9 tok/s` GSM8K-200), `195/200 (97.5%)` GSM8K-200.
- **Custom SM121 CUDA Kernels (`kernels/nemo_flash.cu`)**:
  - 2-row/warp `nf_exp1_fp2` with **fused 16-point Walsh-Hadamard (`H_16`)** (eliminating 36 `nf_h16` launches per decode round) + 2-row/warp `nf_exp2_fp2` (`-7.1 ms/round` on `M=4` verify).
  - 8-warp + 4 KB shared-memory tiled `nf_tc_exp1_fp2` / `nf_tc_exp2_fp2` Tensor-Core prefill (`-29%` on `W2`, `-20%` on `W1`).
  - 16-head shared-KV tiled `nf_attn_mqa` FlashAttention (`-34%` attention prefill) and vectorized `uint4` `nf_gdp_rec`.
  - Screened NVFP4 LM head + FP8 gate/indexer + prefix-cached GDP/KV checkpoints.

- **Prefill kernels (`kernels/nemo_flash_pf.cu`)**, used for passes of more than 31 rows:
  - Routed experts in device-grouped 64-token tiles, trunk `NVFP4` weights decoded exactly to BF16, fused GDP convolution + recurrence.
  - Attention scores and reads only the tokens in the prompt, not the whole reserved context.
  - Activations stay BF16. The older path rounded them to 4 bits in large `NVFP4` passes (loss `+0.039 ± 0.007` on 3,072 tokens).

## Prefill rewrite, 2026-12-21

Both builds served the same prompts at 256K context, `FLASH_TRUNK_LM3=0`, `FLASH_ROUTE_MASS=0.80`, one stream. Previous = `FLASH_MMAX=1024`, now = `FLASH_MMAX=4096`.

| Prefill | Previous | Now | Change |
|---|---:|---:|---:|
| 767 tokens | 810 tok/s | 648 tok/s | -20% |
| 3,317 tokens | 773 tok/s | **1,061 tok/s** | +37% |
| 6,399 tokens | 766 tok/s | **1,065 tok/s** | +39% |
| 27,617 tokens | 675 tok/s | **1,048 tok/s** | +55% |
| 90,044 tokens | 461 tok/s | **994 tok/s** | +116% |

| Decode, greedy (3 prompts per task) | Previous | Now |
|---|---:|---:|
| Prose / Code / Math / Edit | 26.8 / 33.3 / 40.0 / 37.1 tok/s | 27.1 / 31.6 / 43.6 / 39.3 tok/s |
| All | 33.5 tok/s | 34.1 tok/s |
| GSM8K-200 | 194/200 @ 37.3 tok/s | 193/200 @ 37.9 tok/s |
| Recall in 8K / 33K / 90K prompts | 9/9 | 9/9 |
| Free RAM after loading | 16.4 GiB | 13.8 GiB |

- **Known regression**: prompts under about 1K tokens read slower than before.
- Decode-path loss is unchanged (`mix1500`: 2.0806 at `mass=0.80`). Launch overlap (`FLASH_PDL`, now on by default) shortens decode rounds by about 1.3% with identical tokens.
- `LM3=1` was checked at engine level only: 806 tok/s with 4096-row passes, 582 with the older kernels at 1024.
- `FLASH_PF=0` selects the older prefill kernels; `FLASH_KPROF=1` times each kernel.

## 2-bit weights

[sdworld/NemoChonk-Flash-422B-A24B-2bit-Relay](https://huggingface.co/sdworld/NemoChonk-Flash-422B-A24B-2bit-Relay): 88 GiB, 1.8 bits per weight on average, about 99 GiB of memory while serving with a 256K context. The engine finds the
`nq/` and `body/` folders inside the weights folder by itself.

```bash
hf download sdworld/NemoChonk-Flash-422B-A24B-2bit-Relay --local-dir NemoChonk-Flash-2bit
FLASH_TRUNK_LM3=0 FLASH_ROUTE_MASS=0.80 FLASH_MMAX=4096 FLASH_MAXPOS=262144 \
  ./target/release/relay flash-serve NemoChonk-Flash-2bit 127.0.0.1:30000
```

| One DGX Spark, one request | NVFP4 weights (94.3 GiB) | **2-bit weights (88 GiB)** |
|---|---:|---:|
| Prose / Code / Math / Edit, greedy | 27.1 / 31.6 / 43.6 / 39.3 tok/s | **39.4 / 42.7 / 58.7 / 50.4 tok/s** |
| Prose / Code / Math / Edit, `T=1` | not measured the same way | 35.0 / 40.8 / 56.6 / 50.1 tok/s |
| Prefill 6.4K / 28K / 90K | 1,065 / 1,048 / 994 tok/s | **1,289 / 1,278 / 1,188 tok/s** |
| GSM8K-200 | 193 | 195 |
| HumanEval | not measured here | 161 / 164 |

The two columns were measured on different days, and the NVFP4 weights come from another variant of the model, so small differences in the scores mean nothing. Kernels: `kernels/nemo_nqf.cu` (experts), `kernels/flash_fq.{h,cu}` and
`kernels/flash_fq2.cu` (main body). They read codes from [FITQ](https://github.com/Morrowmake/fitq) by Morrowmake, with thanks; see [THIRD_PARTY_NOTICES.md](../../THIRD_PARTY_NOTICES.md).

## Quick Start

Build the unified `relay` binary from the repo root:

```bash
cargo build --release
```

Serve **NVFP4 trunk** (recommended for agentic/coding workflows, 256K context):

```bash
FLASH_TRUNK_LM3=0 FLASH_ROUTE_MASS=0.80 FLASH_MMAX=4096 FLASH_MAXPOS=262144 \
  ./target/release/relay flash-serve /path/to/NemoChonk-Flash-422B-Uncensored-Pruned-NVFP2 0.0.0.0:30000
```

Serve **GPU GPTQ-LM3 trunk** (maximum single-stream decode throughput):

```bash
FLASH_TRUNK_LM3=1 FLASH_ROUTE_MASS=0.85 FLASH_MMAX=4096 FLASH_MAXPOS=262144 \
  ./target/release/relay flash-serve /path/to/NemoChonk-Flash-422B-Uncensored-Pruned-NVFP2 0.0.0.0:30000
```

## CLI Commands

- `relay flash-serve <weights_dir> [addr]` — OpenAI-compatible HTTP/SSE server (`/v1/chat/completions`, `/v1/models`)
- `relay flash-gen <weights_dir> "<prompt>" [max_tokens]` — greedy CLI generation with MTP + N-gram stats
- `relay flash-bench <weights_dir> [decode_steps]` — `M=MMAX` prefill + raw `M=1` decode benchmark (`FLASH_PROF=1`, `FLASH_PARITY=1`)
- `relay flash-spec-bench <weights_dir>` — Code / Edit / Math / Prose speculative A/B matrix + 24-token parity check
- `relay flash-route-probe <weights_dir>` — per-stage latency profile for `M=1` and `M=4`
- `relay flash-score <weights_dir> <ids_file>` — exact decode-path NLL / perplexity / top-1
- `relay flash-pfbench <weights_dir> <ids_file> <rows> <lengths>` — prefill speed at each prompt length
- `relay flash-pfcheck <weights_dir> <ids_file> <bits:rows,...> [tokens]` — loss, state hash and speed of prefill variants
- `relay flash-capture <weights_dir> <seqs_file> <out_dir> [max_seqs] [seq_len]` — capture H16-rotated activations for GPU GPTQ

## Quantization & GPU GPTQ Tools (`tools/`)

Compile the helper CUDA shared libraries on DGX Spark (`sm_121a`):

```bash
cd models/nemochonk-flash-422b/tools
nvcc -O3 -arch=sm_121a -shared -Xcompiler -fPIC flash_quant.cu -o libflash_quant.so
nvcc -O3 -arch=sm_121a -shared -Xcompiler -fPIC flash_upgrades.cu -o libflash_upgrades.so
nvcc -O3 -arch=sm_121a -shared -Xcompiler -fPIC gptq_lm3_gpu.cu -o libgptq_lm3_gpu.so -lcublas -lcusolver
```

Then build the pruned checkpoint with `build_pruned_uncensored_flash.py`, capture activations via `relay flash-capture`, and run GPU GPTQ calibration via `fetch_trunk_bf16.py` + `run_gptq_lm3.py`.
