#!/usr/bin/env bash
# Runs one experiment arm over a set of tasks, repeated.
#   agentic/run_arms.sh <arm> <repeats> <task>...
# Arms:
#   sonnet                       Claude Code on its own login, --model sonnet
#   qwen4-off | qwen4-low | qwen4-high | qwen4-xhigh
#                                Claude Code through effort_proxy.py (default port 4100) to the self-hosted Qwen4 vLLM
#                                server, at that reasoning effort. Capped at MAX_TURNS turns (default 100).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
arm=$1 repeats=$2; shift 2
runner=${RUNNER:-$here/run_task.sh}

qwen4_env() {
  local m=$1
  export ANTHROPIC_BASE_URL=http://127.0.0.1:${PROXY_PORT:-4100}
  export ANTHROPIC_AUTH_TOKEN=local
  for v in ANTHROPIC_MODEL ANTHROPIC_DEFAULT_OPUS_MODEL ANTHROPIC_DEFAULT_SONNET_MODEL ANTHROPIC_DEFAULT_HAIKU_MODEL \
    ANTHROPIC_SMALL_FAST_MODEL CLAUDE_CODE_SUBAGENT_MODEL; do export "$v=$m"; done
  export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 API_TIMEOUT_MS=1800000
  unset CLAUDE_CODE_USE_BEDROCK ANTHROPIC_API_KEY
}

for _ in $(seq "$repeats"); do
  for task in "$@"; do
    case $arm in
      sonnet)
        (unset ANTHROPIC_BASE_URL ANTHROPIC_AUTH_TOKEN ANTHROPIC_MODEL ANTHROPIC_DEFAULT_OPUS_MODEL \
          ANTHROPIC_DEFAULT_SONNET_MODEL ANTHROPIC_DEFAULT_HAIKU_MODEL ANTHROPIC_SMALL_FAST_MODEL \
          CLAUDE_CODE_SUBAGENT_MODEL CLAUDE_CODE_USE_BEDROCK ANTHROPIC_API_KEY
          "$runner" "$task" claude-sonnet --model sonnet) || true ;;
      qwen4-off | qwen4-low | qwen4-high | qwen4-xhigh)
        (qwen4_env "$arm"; "$runner" "$task" "$arm" --max-turns "${MAX_TURNS:-100}") || true ;;
      *) echo "unknown arm $arm" >&2; exit 2 ;;
    esac
  done
done
