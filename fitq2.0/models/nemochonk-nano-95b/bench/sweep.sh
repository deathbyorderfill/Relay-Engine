#!/bin/bash
# usage: sweep.sh "<env assignments>" ...   one server per config (started and stopped by PID, never by name), tp.py against it.
# Holds the GPU lock for the whole sweep, so it cannot overlap a running server or another sweep.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; cd "$ROOT"
exec 9>"${RELAY_LOCK:-$HOME/relay/gpu.lock}"
flock -n 9 || { echo "GPU lock is held (a server or another sweep is running); stop it first" >&2; exit 1; }
for cfg in "$@"; do
  env $cfg NEMO_SLOTS=4 NEMO_MAXPOS=32768 ${RELAY_BIN:-$ROOT/target/release/relay} nemo-serve "${RELAY_WEIGHTS:-$HOME/relay/weights}/NemoChonk-Nano-95B-A7B-Preview" 127.0.0.1:30001 9>&- > "${RELAY_LOG:-/tmp/relay-nemo-serve.log}" 2>&1 &
  srv=$!
  for i in $(seq 1 90); do curl -s -m 2 127.0.0.1:30001/health >/dev/null 2>&1 && break; kill -0 $srv 2>/dev/null || break; sleep 2; done
  echo "=== $cfg"
  if kill -0 $srv 2>/dev/null; then (cd "$HERE" && python3 tp.py 0 ${CONC:-0} 2>&1 | grep -v "^---\|^aggregate: 0"); else echo "server failed to start:"; tail -3 "${RELAY_LOG:-/tmp/relay-nemo-serve.log}"; fi
  kill $srv 2>/dev/null; wait $srv 2>/dev/null
done
