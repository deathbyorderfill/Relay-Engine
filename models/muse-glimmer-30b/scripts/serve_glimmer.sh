#!/usr/bin/env bash
# Serve Muse Glimmer 1.5 30B (NVFP4 + DFlash-2 drafter) on an OpenAI-compatible API.  usage: serve_glimmer.sh [addr, default 0.0.0.0:30000]
# Settings: GLIMMER_CTX (131072) tokens per slot, GLIMMER_SLOTS (4), GLIMMER_BLOCK (16) drafted block, GLIMMER_ROWS (24) rows per verify pass,
# GLIMMER_FLOOR (0.01) leave out branches less likely than this, GLIMMER_BRANCH (1) 0 = one drafted path, GLIMMER_EFFORT (xhigh) default reasoning effort, GLIMMER_A4 (0) 1 = 4-bit MLP activations.
set -euo pipefail
cd "$(dirname "$0")/../../.."
W="${RELAY_WEIGHTS:-$HOME/relay/weights}/Muse-Glimmer-1.5-30B-NVFP4"
exec 9>"$HOME/relay/gpu.lock"
flock -n 9 || { echo "another GPU server holds ~/relay/gpu.lock" >&2; exit 1; }
exec ./target/release/relay glimmer-serve "$W" "${1:-0.0.0.0:30000}"
