#!/bin/bash
# Demobuilds: a model is ported and optimised in a worktree of this repo at ~/relay/demobuilds/<name>, on branch demo/<name>,
# with its own build. Main only receives it after it passes docs/PROMOTE.md.
#   scripts/demobuild.sh new  <name>   create the worktree (from main) and its work/ folder for logs and results
#   scripts/demobuild.sh list          list demobuilds
#   scripts/demobuild.sh drop <name>   remove the worktree (the branch is kept)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEMO="${RELAY_DEMOBUILDS:-$HOME/relay/demobuilds}"
cmd="${1:-list}"
case "$cmd" in
  new)
    name="$2"; dir="$DEMO/$name"
    git -C "$ROOT" worktree add -b "demo/$name" "$dir" main
    mkdir -p "$dir/work"
    echo "demobuild ready: $dir   (build: cd $dir && cargo build --release; logs and results go in $dir/work, which git ignores)"
    ;;
  list) git -C "$ROOT" worktree list | grep "$DEMO" || echo "no demobuilds" ;;
  drop)
    name="$2"
    git -C "$ROOT" worktree remove "$DEMO/$name"
    echo "removed worktree; branch demo/$name kept"
    ;;
  *) sed -n '2,7p' "$0"; exit 1 ;;
esac
