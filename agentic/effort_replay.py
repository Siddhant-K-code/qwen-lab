#!/usr/bin/env python3
"""Does Qwen4 think less at xhigh than at high? A controlled replay.

In the A matrix, xhigh thought less per request than low or high, and skipped thinking on about half of its requests
late in a session. The arms saw different histories, so this replays one fixed history instead: a saved Claude Code
transcript, cut after a tool result at several depths, sent N times at each effort. Each request goes through the
effort proxy, which sets the arm's reasoning_effort. Variant `kept` sends the history's earlier thinking back, as
Claude Code does; `stripped` removes it.

  python3 agentic/effort_replay.py results/agentic/qwen4-high/<run> [--n 6] [--depths 12 40 80]
"""
import argparse
import json
import statistics as st
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "results" / "effort-replay.jsonl"
PROXY = "http://127.0.0.1:4100/v1/messages"
EFFORTS = ("low", "high", "xhigh")


def history(transcript):
    lines = [json.loads(l) for l in open(transcript)]
    shape = next(x["shape"] for x in lines if x.get("type") == "api-request-shape")
    msgs = []
    for m in lines:
        if m.get("type") not in ("user", "assistant") or m.get("isSidechain"):
            continue
        c = m["message"]["content"]
        c = [{"type": "text", "text": c}] if isinstance(c, str) else c
        same_reply = m["type"] == "assistant" and msgs and msgs[-1]["role"] == "assistant" and msgs[-1]["id"] == m["message"].get("id")
        if msgs and msgs[-1]["role"] == m["type"] and (m["type"] == "user" or same_reply):
            msgs[-1]["content"] += c
        else:
            msgs.append({"role": m["type"], "id": m["message"].get("id"), "content": list(c)})
    return shape, [{"role": m["role"], "content": m["content"]} for m in msgs]


def cut(msgs, depth):
    """The prefix ending in a tool result whose length is closest to depth."""
    ends = [i + 1 for i, m in enumerate(msgs) if m["role"] == "user" and any(b.get("type") == "tool_result" for b in m["content"])]
    return msgs[: min(ends, key=lambda n: abs(n - depth))]


def strip(msgs):
    return [{"role": m["role"], "content": [b for b in m["content"] if b.get("type") not in ("thinking", "redacted_thinking")]} for m in msgs]


def send(job):
    shape, msgs, meta = job
    body = {"model": f"qwen4-{meta['effort']}", "max_tokens": 32000, "stream": True, "system": shape["system"],
            "tools": shape["tools"], "messages": msgs}
    run = "replay-{depth}-{variant}-{effort}-{i}".format(**meta)
    req = urllib.request.Request(PROXY, data=json.dumps(body).encode(), headers={
        "content-type": "application/json", "x-api-key": "x", "anthropic-version": "2023-06-01", "x-run-id": run})
    think = text = tools = out_tokens = 0
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=900) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data:"):
                continue
            try:
                ev = json.loads(line[5:])
            except ValueError:
                continue
            if ev.get("type") == "content_block_delta":
                d = ev["delta"]
                think += len(d.get("thinking", "")) if d.get("type") == "thinking_delta" else 0
                text += len(d.get("text", "")) if d.get("type") == "text_delta" else 0
            elif ev.get("type") == "content_block_start" and ev["content_block"].get("type") == "tool_use":
                tools += 1
            elif ev.get("type") == "message_delta":
                out_tokens = (ev.get("usage") or {}).get("output_tokens", out_tokens)
    return {**meta, "n_messages": len(msgs), "thinking_chars": think, "text_chars": text, "tools": tools,
            "output_tokens": out_tokens, "secs": round(time.time() - t0, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--depths", type=int, nargs="+", default=[12, 40, 80])
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    shape, msgs = history(Path(a.run_dir) / "transcript.jsonl")
    jobs = []
    for depth in a.depths:
        prefix = cut(msgs, depth)
        for variant, h in (("kept", prefix), ("stripped", strip(prefix))):
            for i in range(a.n):
                for effort in EFFORTS:
                    jobs.append((shape, h, {"source": Path(a.run_dir).name, "depth": depth, "variant": variant, "effort": effort, "i": i}))
    with ThreadPoolExecutor(a.workers) as pool, open(OUT, "a") as f:
        rows = []
        for row in pool.map(send, jobs):
            f.write(json.dumps(row) + "\n")
            f.flush()
            rows.append(row)
    print("depth variant   effort  median thinking  no thinking  median output tokens")
    for depth in a.depths:
        for variant in ("kept", "stripped"):
            for effort in EFFORTS:
                v = [r for r in rows if (r["depth"], r["variant"], r["effort"]) == (depth, variant, effort)]
                th = [r["thinking_chars"] for r in v]
                print(f"{v[0]['n_messages']:5} {variant:9} {effort:6} {st.median(th):16.0f} {sum(t == 0 for t in th):>6} of {len(th)} {st.median(r['output_tokens'] for r in v):21.0f}")


if __name__ == "__main__":
    main()
