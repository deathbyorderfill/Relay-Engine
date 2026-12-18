# Relay Engine

One zero-dependency Rust + CUDA inference engine for the NVIDIA DGX Spark (GB10, `sm_121a`), with one folder per model.

```
engine/                 shared core: CUDA driver bindings, weight loader, tensor-core GEMM library, HTTP/serving helpers, tokenizer utils
  src/  kernels/
models/                 production models (promoted from demobuilds); one folder each: src/ kernels/ scripts/ spec/ eval/ bench/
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

`main` holds the engine and every promoted model; it builds one binary, `target/release/relay`. A model in progress lives
on its own branch, `demo/<model>`, checked out at `~/relay/demobuilds/<model>`, where it is built, served and optimised until it
passes docs/PROMOTE.md and is merged.

Models in progress: NemoChonk Nano 95B-A7B Preview (`demo/nemochonk`).
