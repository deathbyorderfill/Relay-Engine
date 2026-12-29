#!/bin/bash
# NemoChonk Nano with trellis weights on the Relay engine: OpenAI-compatible API (default 127.0.0.1:30001).
# The model folder (NEMO_WEIGHTS) holds nq/ and body/ next to the other tensors.
# Pictures are on by default; --no-vision (or NEMO_VISION=0) saves about 3.1 GiB.
# Takes the shared GPU lock (~/relay/gpu.lock) until the server exits. Refuses to load when memory is short.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; R="${RELAY_WEIGHTS:-$HOME/relay/weights}"
WEIGHTS="${NEMO_WEIGHTS:-$R/NemoChonk-Nano-95B-A7B-Trellis}"
[ -d "$WEIGHTS/nq" ] || [ -n "$NEMO_NQ" ] || { echo "no trellis weights in $WEIGHTS" >&2; exit 2; }
ADDR="127.0.0.1:30001"; EXTRA=()
for arg in "$@"; do case "$arg" in --no-vision|--vision) EXTRA+=("$arg") ;; *) ADDR="$arg" ;; esac; done
exec 9>"${RELAY_LOCK:-$HOME/relay/gpu.lock}"
flock -n 9 || { echo "GPU lock is held by another model server or benchmark; not starting" >&2; exit 1; }
a=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
[ "$a" -ge 75 ] || { echo "only $a GiB available; not starting" >&2; exit 3; }
NEMO_SLOTS=${NEMO_SLOTS:-4} NEMO_MAXPOS=${NEMO_MAXPOS:-32768} exec "${RELAY_BIN:-$ROOT/target/release/relay}" nemo-trellis-serve "$WEIGHTS" "$ADDR" "${EXTRA[@]}"
