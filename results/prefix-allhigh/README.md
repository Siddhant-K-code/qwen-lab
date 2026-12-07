# A, before the effort fix: every arm ran at high

The first 11 real-task runs of experiment A (7 Dec, 15:25 to 15:50 IST), stopped when the bug below turned up.

Claude Code sends `output_config: {"effort": "high"}` on every request. vLLM's Anthropic endpoint maps that onto Qwen4's `reasoning_effort` ahead of the `chat_template_kwargs.reasoning_effort` that `effort_proxy.py` set per arm, so the labels here (`qwen4-none`, `qwen4-low`, `qwen4-high`, `qwen4-xhigh`) all ran at `high`. Evidence from the box:

- `chat_template_kwargs: {"reasoning_effort": "bogus"}` with Claude Code's `output_config` present: HTTP 200, normal reply.
- The same request without `output_config`: `unsupported reasoning_effort value: 'bogus'`.
- In this log the `qwen4-none` arm returned thinking on 167 of 169 requests; after the fix, `off` with no `output_config` returned no thinking on 4 of 4 replays of a captured Claude Code request.

`effort_proxy.py` now drops `output_config` and logs the dropped value as `dropped_output_effort`. These runs are kept as evidence and are not part of the A results. The smoke row (01-lru-bug) is here too.

Stopping the matrix left five `claude -p` agents orphaned. They kept calling the restarted (fixed) proxy for a few minutes before they were killed; those rows are in `proxy-orphans-after-fix.jsonl` and are not used. The fix check itself (one captured Claude Code request, `output_config` intact, replayed three times per arm: `off` 0 thinking chars on all three, `low`, `high` and `xhigh` all thinking) is in `../effort-fixcheck.jsonl`.

## Was the Ergo study hit too?

No. The Ergo arms (2 Dec) ran the same Claude Code, 2.1.330, so they sent the same `output_config: {"effort": "high"}`, but through LiteLLM to Bedrock, not vLLM. Replaying one captured Claude Code request through LiteLLM 1.112.0 with `../../../ergo-mi350x-dec02-2026/litellm-bedrock.yaml` (upstream pointed at a local capture server) shows LiteLLM calls `/v1/responses` with `reasoning: {"effort": "low"}` for `ergo-low` and `"high"` for `ergo-high`. The arm's pinned effort is what Bedrock saw; Claude Code's effort did not reach it.
