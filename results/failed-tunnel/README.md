# Failed A run: the tunnel dropped (7 Dec, 15:55 to 16:47)

This is the second A matrix, the first one after the effort fix (see ../prefix-allhigh/README.md). It is kept for the record and is not used in any result.

At about 16:00 the SSH control master that held the `localhost:18000 -> box:8000` tunnel exited. The vLLM server on the box kept running (its log shows its last requests at 10:30 UTC, 16:00 IST, and no crash). From then on every model request the effort proxy forwarded was refused, the proxy answered 500 without logging it, and Claude Code gave up after its retries, about 3 minutes into each run.

- 60 rows in agentic.jsonl; only one (qwen4-high on #149, 41 turns) finished before the drop. The other 59 end with `terminal_reason: api_error`, `api_error_status: 500`, one turn and no diff.
- proxy.jsonl has 444 requests, the last at 16:00:21. Nothing after it, because the old proxy only logged requests that reached upstream.
- The failed runs still score 80 to 97% of hidden tests, because that many already pass on the untouched parent commit. ../noop-floor.jsonl (agentic/noop_floor.sh) now measures that floor directly, and analyze_A.py reports fix tests recovered against it.

What changed for the rerun:

- The tunnel is its own `ssh -N -L` process in a reconnect loop, outside the control master.
- effort_proxy.py retries an upstream that refuses connections for up to 5 minutes (`--retry-s`), answers 502 after that, and logs every request with `error` and `retries`.
- analyze_A.py drops runs that Claude Code ended on an API error and warns on any run with failed model requests.
