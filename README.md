# Relay Engine

One zero-dependency Rust + CUDA inference engine for the NVIDIA DGX Spark (GB10, `sm_121a`), with one folder per model.

```
engine/                 shared core: CUDA driver bindings, weight loader, tensor-core GEMM library, HTTP server, tokenizer utils
  src/  kernels/
models/
  qwen4-35b-a3b/        Qwen4-35B-A3B: H32-SF4D64 (default) and NVFP4 experts, DFlash2 drafts
  nemochonk-nano-95b/   Mistral NemoChonk Nano 95B-A7B Preview: GDP + sparse attention, MXFP4 experts, MTP drafts
    src/ kernels/ scripts/ spec/ reference/ eval/ bench/
scripts/demobuild.sh    create / list / drop demobuilds
docs/PROMOTE.md         the gates a demobuild passes before it reaches main
```

## On the Spark

```
~/relay/Relay-Engine    this repository (main = promoted, production-ready work)
~/relay/weights         model weights, one folder per model (not in git; ~/models links here; override with RELAY_WEIGHTS)
~/relay/demobuilds      per-model worktrees on demo/<model>/<name> branches where optimisation happens
~/relay/gpu.lock        held by whichever model server or benchmark owns the GPU
```

Build once for every model: `cargo build --release` (binary `target/release/relay`). Each model folder has its own README with
the weights it needs, how to serve it, and how it is tested.

Notes: the kernels of every model folder compile into the one binary; the shared GEMM code (`engine/src/tc.rs`) still loads two
Qwen4 kernel files (`fwdb`, `hcx`), so the Qwen4 kernels are part of every build.
