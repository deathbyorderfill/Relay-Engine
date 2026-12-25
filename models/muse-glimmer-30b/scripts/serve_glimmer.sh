#!/usr/bin/env bash
# Serve Muse Glimmer 1.5 30B (NVFP4 + DFlash-2 drafter) on an OpenAI-compatible API.  usage: serve_glimmer.sh [addr, default 0.0.0.0:30000]
# Settings: GLIMMER_CTX (131072) tokens per slot, GLIMMER_SLOTS (4, at most 16) requests at a time, GLIMMER_EFFORT (xhigh) default reasoning effort,
# GLIMMER_ROWS (48) rows per verify pass, GLIMMER_FLOOR (0.003) leave out drafted tokens less likely than this, GLIMMER_HINTS (1) 0 = draft without the
# model's own earlier predictions, GLIMMER_AHEAD (12) MB that are read ahead of the kernels, 0 = off. None of the last four changes what the model writes.
set -euo pipefail
cd "$(dirname "$0")/../../.."
W="${RELAY_WEIGHTS:-$HOME/relay/weights}/Muse-Glimmer-1.5-30B-NVFP4"
exec 9>"$HOME/relay/gpu.lock"
flock -n 9 || { echo "another GPU server holds ~/relay/gpu.lock" >&2; exit 1; }
# once: the file for the drafter's first look at its output matrix (README). Without it drafting works as well, only slower.
if [ ! -e "$W-assistant/first_look.bin" ]; then
    echo "first start: preparing the drafter (about 2.5 minutes, once)" >&2
    ./target/release/relay glimmer-look "$W" "$W-assistant" >&2 || echo "that failed; starting without it" >&2
fi
exec ./target/release/relay glimmer-serve "$W" "${1:-0.0.0.0:30000}"
