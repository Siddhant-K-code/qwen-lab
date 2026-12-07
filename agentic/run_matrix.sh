#!/usr/bin/env bash
# Runs every arm x task x seed, C runs at a time, in a shuffled order so no arm gets the quiet server.
#   agentic/run_matrix.sh "qwen4-off qwen4-low qwen4-high qwen4-xhigh" 2 real-149-hooks-pending-call-ids ...
# C (default 8) sets the concurrency. Each run is one run_arms.sh <arm> 1 <task>.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
arms=$1 seeds=$2; shift 2
jobs=$(mktemp)
for s in $(seq "$seeds"); do
  for arm in $arms; do
    for task in "$@"; do printf '%s %s %s\n' "$s" "$arm" "$task"; done
  done
done | python3 -c 'import random, sys; l = sys.stdin.readlines(); random.Random(7).shuffle(l); sys.stdout.writelines(l)' >"$jobs"
echo "$(wc -l <"$jobs") runs, ${C:-8} at a time"
# shellcheck disable=SC2016
xargs -P "${C:-8}" -L 1 sh -c '"$0/run_arms.sh" "$2" 1 "$3" >/dev/null 2>&1; echo "done seed=$1 $2 $3"' "$here" <"$jobs"
rm -f "$jobs"
