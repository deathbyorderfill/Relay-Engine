# models/

One folder per production model: `src/` (Rust modules wired into `engine/src/main.rs`), `kernels/` (compiled into the
`relay` binary), `scripts/` (serve / deploy), plus the spec, reference, eval and bench material that proves it.

A model gets here by being promoted from its demobuild (`scripts/demobuild.sh`, `docs/PROMOTE.md`). Work in progress lives on
`demo/<model>` branches in `~/relay/demobuilds/<model>`.
