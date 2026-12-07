#!/usr/bin/env python3
"""Anthropic Messages proxy in front of vLLM that pins Qwen4's reasoning effort per model name.

Claude Code talks to this proxy; the proxy forwards /v1/messages to vLLM's Anthropic-compatible endpoint.
A model name of the form qwen4-<effort> (off, low, high, xhigh) is rewritten to the served model and the
effort goes in as chat_template_kwargs.reasoning_effort, so one server can run every arm at once.

Claude Code also sends its own effort as output_config.effort ("high" by default), and vLLM's Anthropic endpoint
maps that onto reasoning_effort ahead of chat_template_kwargs. The proxy drops output_config so the arm's effort
is the one the model sees. (Before this fix every arm ran at high: on 7 Dec a bogus chat_template_kwargs effort
went through without error while output_config was present, and failed validation once it was removed.)

Every request is logged as one JSON line: run id (x-run-id header), effort, message count, prompt tokens,
output tokens, stop reason, the tool calls it made and the length of the thinking text. analyze.py reads
this log for loop detection (identical tool calls in a row, turns where thinking collapses to zero).

  uv run -q --with aiohttp python effort_proxy.py --upstream http://127.0.0.1:18000 --port 4100 --log proxy.jsonl
"""
import argparse
import asyncio
import hashlib
import json
import time

from aiohttp import ClientConnectionError, ClientSession, ClientTimeout, web

EFFORTS = {"off", "low", "high", "xhigh"}


def parse_model(name):
    if name and name.startswith("qwen4-") and name.split("-", 1)[1] in EFFORTS:
        return name.split("-", 1)[1]
    return None


class Stats:
    """Collects what a streamed Anthropic reply contained."""

    def __init__(self):
        self.blocks = {}
        self.stop_reason = None
        self.usage = {}
        self.buf = b""

    def feed(self, chunk):
        self.buf += chunk
        while b"\n\n" in self.buf:
            event, self.buf = self.buf.split(b"\n\n", 1)
            for line in event.split(b"\n"):
                if line.startswith(b"data:"):
                    try:
                        self.on(json.loads(line[5:].strip()))
                    except ValueError:
                        pass

    def on(self, d):
        t = d.get("type")
        if t == "message_start":
            self.usage.update(d.get("message", {}).get("usage") or {})
        elif t == "content_block_start":
            b = d.get("content_block") or {}
            self.blocks[d.get("index")] = {"type": b.get("type"), "name": b.get("name"), "text": "", "input": ""}
        elif t == "content_block_delta":
            b = self.blocks.setdefault(d.get("index"), {"type": "?", "name": None, "text": "", "input": ""})
            delta = d.get("delta") or {}
            b["text"] += delta.get("text") or delta.get("thinking") or ""
            b["input"] += delta.get("partial_json") or ""
        elif t == "message_delta":
            self.stop_reason = (d.get("delta") or {}).get("stop_reason") or self.stop_reason
            self.usage.update(d.get("usage") or {})

    def from_json(self, d):
        self.stop_reason = d.get("stop_reason")
        self.usage = d.get("usage") or {}
        for i, b in enumerate(d.get("content") or []):
            self.blocks[i] = {"type": b.get("type"), "name": b.get("name"),
                              "text": b.get("text") or b.get("thinking") or "",
                              "input": json.dumps(b.get("input")) if "input" in b else ""}

    def summary(self):
        tools = [{"name": b["name"], "sha": hashlib.sha1(b["input"].encode()).hexdigest()[:10],
                  "input": b["input"][:300]} for b in self.blocks.values() if b["type"] == "tool_use"]
        thinking = sum(len(b["text"]) for b in self.blocks.values() if b["type"] == "thinking")
        text = "".join(b["text"] for b in self.blocks.values() if b["type"] == "text")
        return {"stop_reason": self.stop_reason, "usage": self.usage, "tools": tools,
                "thinking_chars": thinking, "text_chars": len(text), "text_head": text[:200]}


async def handle(request):
    app = request.app
    body = await request.read()
    path = request.path_qs
    effort = claude_effort = None
    data = None
    if request.method == "POST" and body:
        try:
            data = json.loads(body)
        except ValueError:
            data = None
    model_in = data.get("model") if isinstance(data, dict) else None
    if isinstance(data, dict) and "model" in data:
        effort = parse_model(data["model"])
        if effort:
            data["model"] = app["served"]
            kw = dict(data.get("chat_template_kwargs") or {})
            kw["reasoning_effort"] = effort
            data["chat_template_kwargs"] = kw
            # Claude Code's thinking and effort settings would override the arm's effort; drop both.
            data.pop("thinking", None)
            claude_effort = (data.pop("output_config", None) or {}).get("effort")
            if app["sampling"]:
                data.setdefault("temperature", 1.0)
                data.setdefault("top_p", 0.95)
                data.setdefault("top_k", 20)
            body = json.dumps(data).encode()
    headers = {k: v for k, v in request.headers.items()
               if k.lower() not in ("host", "content-length", "accept-encoding")}
    t0 = time.time()
    stats = Stats()
    error, retries = None, 0
    # A dropped tunnel or a restarting server refuses the connection before any reply; wait for it to come back
    # rather than hand Claude Code a 500 it gives up on after a few minutes.
    while True:
        try:
            up = await app["client"].request(request.method, app["upstream"] + path, data=body, headers=headers)
            break
        except ClientConnectionError as e:
            if time.time() - t0 >= app["retry_s"]:
                up, error = None, f"upstream unreachable: {e!r}"
                break
            retries += 1
            await asyncio.sleep(5)
    if up is None:
        status = 502
        resp = web.json_response({"type": "error", "error": {"type": "api_error", "message": error}}, status=status)
    else:
        async with up:
            status = up.status
            is_stream = "text/event-stream" in up.headers.get("content-type", "")
            resp = web.StreamResponse(status=up.status, headers={
                k: v for k, v in up.headers.items()
                if k.lower() not in ("content-length", "transfer-encoding", "content-encoding")})
            await resp.prepare(request)
            raw = b""
            try:
                async for chunk in up.content.iter_any():
                    await resp.write(chunk)
                    if is_stream:
                        stats.feed(chunk)
                    elif len(raw) < 2_000_000:
                        raw += chunk
                await resp.write_eof()
            except (ClientConnectionError, asyncio.TimeoutError) as e:
                error = f"upstream dropped mid-reply: {e!r}"
            if not is_stream and raw:
                try:
                    stats.from_json(json.loads(raw))
                except ValueError:
                    pass
    if path.startswith("/v1/messages") and isinstance(data, dict) and "messages" in data:
        rec = {"time": t0, "secs": round(time.time() - t0, 2), "run": request.headers.get("x-run-id"),
               "status": status, "error": error, "retries": retries, "model_in": model_in, "effort": effort,
               "dropped_output_effort": claude_effort,
               "n_messages": len(data.get("messages") or []), "stream": bool(data.get("stream"))}
        rec.update(stats.summary())
        app["log"].write(json.dumps(rec) + "\n")
        app["log"].flush()
    return resp


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--upstream", default="http://127.0.0.1:18000")
    ap.add_argument("--port", type=int, default=4100)
    ap.add_argument("--served", default="qwen4-35b-a3b")
    ap.add_argument("--log", default="proxy.jsonl")
    ap.add_argument("--retry-s", type=float, default=300,
                    help="how long to keep retrying an upstream that refuses connections before replying 502")
    ap.add_argument("--no-sampling", dest="sampling", action="store_false",
                    help="do not fill in the model card's thinking-mode sampling (temp 1.0, top_p 0.95, top_k 20)")
    a = ap.parse_args()
    app = web.Application(client_max_size=256 * 1024 * 1024)
    app["upstream"] = a.upstream.rstrip("/")
    app["served"] = a.served
    app["sampling"] = a.sampling
    app["retry_s"] = a.retry_s
    app["log"] = open(a.log, "a")
    app["client"] = ClientSession(timeout=ClientTimeout(total=3600, sock_read=1800))
    app.router.add_route("*", "/{tail:.*}", handle)
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", a.port).start()
    print(f"effort proxy on 127.0.0.1:{a.port} -> {a.upstream}", flush=True)
    await asyncio.Event().wait()


if __name__ == "__main__":
    asyncio.run(main())
