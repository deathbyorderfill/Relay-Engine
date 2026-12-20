#!/bin/bash
# NemoChonk Nano on the Relay engine: OpenAI-compatible API (default 127.0.0.1:30001).
# Vision (Pixtral 30-layer ViT) is enabled by default; pass --no-vision (or NEMO_VISION=0) to disable it and save ~3.1 GiB RAM.
# Takes the shared GPU lock (~/relay/gpu.lock): only one model server or benchmark holds the GPU at a time; the lock stays
# with the server until it exits. Refuses to load when memory is short.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
WEIGHTS="${NEMO_WEIGHTS:-${RELAY_WEIGHTS:-$HOME/relay/weights}/NemoChonk-Nano-95B-A7B-Preview}"
ADDR="127.0.0.1:30001"
EXTRA=()
for arg in "$@"; do
  case "$arg" in
    --no-vision|--vision) EXTRA+=("$arg") ;;
    *) ADDR="$arg" ;;
  esac
done
exec 9>"${RELAY_LOCK:-$HOME/relay/gpu.lock}"
flock -n 9 || { echo "GPU lock is held by another model server or benchmark; not starting" >&2; exit 1; }
a=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
[ "$a" -ge 75 ] || { echo "only $a GiB available; not starting" >&2; exit 3; }
NEMO_SLOTS=${NEMO_SLOTS:-4} NEMO_MAXPOS=${NEMO_MAXPOS:-32768} exec "${RELAY_BIN:-$ROOT/target/release/relay}" nemo-serve "$WEIGHTS" "$ADDR" "${EXTRA[@]}"
