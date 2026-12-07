#!/usr/bin/env bash
# Grades each real task with no agent at all: the fix's hidden tests run against the untouched parent commit.
#
#   agentic/noop_floor.sh real-149-hooks-pending-call-ids real-564-import-usage-cost-otlp ...
#
# Most hidden tests already pass before the fix (the fix commit adds a few tests to a file that already has many), so
# this is the floor that any run's hidden-test share should be read against. Writes results/noop-floor.jsonl.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
results=$here/../results
venv=${AGENTIC_VENV:-$HOME/.cache/ergo-agentic-venv}
export PATH=$venv/bin:$PATH
# shellcheck source=real_lib.sh
. "$here/real_lib.sh"
: >"$results/noop-floor.jsonl"
for task in "$@"; do
  tmp=$(mktemp -d)
  real_setup "$here/$task" "$tmp"
  if real_grade "$here/$task" "$tmp/pytest.txt"; then pass=true; else pass=false; fi
  jq -nc --arg task "$task" --argjson pass "$pass" --argjson p "$tests_passed" --argjson f "$tests_failed" \
    '{task: $task, pass: $pass, tests_passed: $p, tests_failed: $f}' | tee -a "$results/noop-floor.jsonl"
  rm -rf "$tmp"
done
