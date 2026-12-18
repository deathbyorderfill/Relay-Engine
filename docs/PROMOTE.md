# Promoting a demobuild into main

A demobuild (`scripts/demobuild.sh new <name>`, branch `demo/<name>`, at `~/relay/demobuilds/<name>`) is where a model is ported
and optimised. It reaches `main` only when every gate
below passes on the Spark, with the numbers written into the merge commit. Speed is measured after quality, never instead of it.

## Gates (in order)

1. **Builds clean**: `cargo build --release` with no new warnings.
2. **Consistency**: the model's self-tests pass. NemoChonk: `relay nemo-selftest <weights> <ids>` (prefill vs step and
   speculative rollback bit-identical) and `relay mistral-test <weights> models/nemochonk-nano-95b/tok_check/vectors.jsonl`.
   Qwen4: `test-rowseq`, `test-prefilldet`, `q4-oracle`.
3. **Determinism**: two identical scoring runs give byte-identical outputs (NemoChonk: `NEMO_SCORE_CHUNK=4 relay nemo-score`).
4. **Quality, unchanged or better**: teacher-forced loss on the model's eval text against main (decode path and prefill path),
   then GSM8K through the server (`models/<model>/eval/ab.sh`). A change that alters outputs needs both; a loss gap larger
   than two standard errors, or a GSM8K drop that the loss test also shows, blocks it.
5. **Speed**: `models/<model>/bench/tp.py` at the recommended sampling settings and at greedy, single stream and 4 streams.

## Merge

Squash or rebase the demo branch onto `main`, put the gate numbers in the commit message, update the model's README table, and
drop the worktree. Only one model server or benchmark may hold the GPU at a time: every launcher takes `~/relay/gpu.lock`.
