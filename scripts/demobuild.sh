#!/bin/bash
# Demobuilds: optimisation work on a model happens in a throwaway worktree of this repo under ~/relay/demobuilds/<model>/<name>,
# on branch demo/<model>/<name>, with its own build. Main only receives a demobuild after it passes docs/PROMOTE.md.
#   scripts/demobuild.sh new  <model> <name>   create the worktree (from main) and its work/ folder for logs and results
#   scripts/demobuild.sh list                  list demobuilds
#   scripts/demobuild.sh drop <model> <name>   remove the worktree (the branch is kept)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEMO="${RELAY_DEMOBUILDS:-$HOME/relay/demobuilds}"
cmd="${1:-list}"
case "$cmd" in
  new)
    model="$2"; name="$3"
    [ -d "$ROOT/models/$model" ] || { echo "no such model folder: models/$model" >&2; exit 1; }
    dir="$DEMO/$model/$name"
    git -C "$ROOT" worktree add -b "demo/$model/$name" "$dir" main
    mkdir -p "$dir/work"
    echo "demobuild ready: $dir   (build: cd $dir && cargo build --release; logs and results go in $dir/work, which git ignores)"
    ;;
  list) git -C "$ROOT" worktree list | grep "$DEMO" || echo "no demobuilds" ;;
  drop)
    model="$2"; name="$3"
    git -C "$ROOT" worktree remove "$DEMO/$model/$name"
    echo "removed worktree; branch demo/$model/$name kept"
    ;;
  *) sed -n '2,7p' "$0"; exit 1 ;;
esac
