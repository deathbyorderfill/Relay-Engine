#!/bin/bash
# usage: ab.sh <n problems> "<name>=<env assignments>" ...   one server per config (stopped by PID), GSM8K through it.
# Holds the GPU lock for the whole run, so it cannot overlap a running server or a sweep.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; cd "$ROOT"
exec 9>"${RELAY_LOCK:-$HOME/relay/gpu.lock}"
flock -n 9 || { echo "GPU lock is held (a server or another benchmark is running); stop it first" >&2; exit 1; }
N=$1; shift
for item in "$@"; do
  name=${item%%=*}; cfg=${item#*=}
  env $cfg NEMO_SLOTS=4 NEMO_MAXPOS=16384 ${RELAY_BIN:-$ROOT/target/release/relay} nemo-serve "${RELAY_WEIGHTS:-$HOME/relay/weights}/NemoChonk-Nano-95B-A7B-Preview" 127.0.0.1:30001 9>&- > "${RELAY_LOG:-/tmp/relay-nemo-serve.log}" 2>&1 &
  srv=$!
  for i in $(seq 1 90); do curl -s -m 2 127.0.0.1:30001/health >/dev/null 2>&1 && break; kill -0 $srv 2>/dev/null || break; sleep 2; done
  echo "=== $name ($cfg)"
  if kill -0 $srv 2>/dev/null; then (cd "$HERE" && python3 gsm.py $N gsm_$name.json 4); else echo "server failed to start"; tail -3 "${RELAY_LOG:-/tmp/relay-nemo-serve.log}"; fi
  kill $srv 2>/dev/null; wait $srv 2>/dev/null
done
