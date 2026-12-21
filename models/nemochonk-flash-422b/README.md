# NemoChonk Flash 422B-A24B (`models/nemochonk-flash-422b/`)

Single-DGX-Spark (GB10, `sm_121a`, 128 GB unified RAM) inference engine for **NemoChonk-Flash-422B-A24B** with up to **256K context** and built-in MTP + N-gram speculative decoding.

## Architecture & Optimizations

- **Lossless Dead-Neuron Pruning (`L05..L40`)**: The 16 early Clamped-ReLU² MoE layers are losslessly narrowed (`cal_rel_l2 = 0.0`), removing ~34.1 GiB in MXFP4 (`-17.1 GiB` in `H16-NVFP2-Dual-G64`) while leaving all 512 experts/layer, all 20 late MoE layers (`L42..L86`), and all 512 MTP routed experts untouched.
- **Dual-Trunk Checkpoint**:
  - `FLASH_TRUNK_LM3=0` (**NVFP4 4.5-bit trunk**, `94.3 GiB` weights): Hardware SM121 FP4 Tensor-Core prefill (`830 tok/s` peak at `M=1024`), sharpest logits (`NLL=2.0739`), highest MTP acceptance (`2.69 tok/rd`) — recommended for long-context agentic/tool-calling workloads.
  - `FLASH_TRUNK_LM3=1` (**376-matrix GPU GPTQ `H16-LM3-Dual-G32` 3.25-bit trunk**, `92.4 GiB` weights): `95.9%` Hessian quantization error reduction vs RTN (`GPTQ/RTN = 0.0414`), fastest single-stream decode (`40.8 tok/s` Code, `40.9 tok/s` GSM8K-200), `195/200 (97.5%)` GSM8K-200.
- **Custom SM121 CUDA Kernels (`kernels/nemo_flash.cu`)**:
  - 2-row/warp `nf_exp1_fp2` with **fused 16-point Walsh-Hadamard (`H_16`)** (eliminating 36 `nf_h16` launches per decode round) + 2-row/warp `nf_exp2_fp2` (`-7.1 ms/round` on `M=4` verify).
  - 8-warp + 4 KB shared-memory tiled `nf_tc_exp1_fp2` / `nf_tc_exp2_fp2` Tensor-Core prefill (`-29%` on `W2`, `-20%` on `W1`).
  - 16-head shared-KV tiled `nf_attn_mqa` FlashAttention (`-34%` attention prefill) and vectorized `uint4` `nf_gdp_rec`.
  - Screened NVFP4 LM head + FP8 gate/indexer + prefix-cached GDP/KV checkpoints.

## Quick Start

Build the unified `relay` binary from the repo root:

```bash
cargo build --release
```

Serve **NVFP4 trunk** (recommended for agentic/coding workflows, 256K context):

```bash
FLASH_TRUNK_LM3=0 FLASH_ROUTE_MASS=0.80 FLASH_MMAX=1024 FLASH_MAXPOS=262144 \
  ./target/release/relay flash-serve /path/to/NemoChonk-Flash-422B-Uncensored-Pruned-NVFP2 0.0.0.0:30000
```

Serve **GPU GPTQ-LM3 trunk** (maximum single-stream decode throughput):

```bash
FLASH_TRUNK_LM3=1 FLASH_ROUTE_MASS=0.85 FLASH_MMAX=1024 FLASH_MAXPOS=262144 \
  ./target/release/relay flash-serve /path/to/NemoChonk-Flash-422B-Uncensored-Pruned-NVFP2 0.0.0.0:30000
```

## CLI Commands

- `relay flash-serve <weights_dir> [addr]` — OpenAI-compatible HTTP/SSE server (`/v1/chat/completions`, `/v1/models`)
- `relay flash-gen <weights_dir> "<prompt>" [max_tokens]` — greedy CLI generation with MTP + N-gram stats
- `relay flash-bench <weights_dir> [decode_steps]` — `M=MMAX` prefill + raw `M=1` decode benchmark (`FLASH_PROF=1`, `FLASH_PARITY=1`)
- `relay flash-spec-bench <weights_dir>` — Code / Edit / Math / Prose speculative A/B matrix + 24-token parity check
- `relay flash-route-probe <weights_dir>` — per-stage latency profile for `M=1` and `M=4`
- `relay flash-score <weights_dir> <ids_file>` — exact decode-path NLL / perplexity / top-1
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
