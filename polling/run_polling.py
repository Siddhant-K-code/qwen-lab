#!/usr/bin/env python3
"""The polling curve from QwenLM/Qwen4#16, with reasoning effort as an extra axis.

synthetic.py is Suaroman's stdlib-only repro, unmodified, from the bottom of
https://github.com/QwenLM/Qwen4/issues/16 (fetch_synthetic.sh downloads it). This wrapper only adds
chat_template_kwargs.reasoning_effort to every request, so the conversation, the classifier and the
sampling (the model's generation_config defaults) are exactly the issue's.

  python3 run_polling.py --url http://127.0.0.1:18000 --model qwen4-35b-a3b \
      --efforts none,low,high,xhigh --polls 0,1,2,5,10,25,50,100 --reasoning both --n 20 --out polling.jsonl
"""
import argparse
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import synthetic  # noqa: E402

EFFORT = {"value": None}


def call(url, model, msgs, max_tokens, temperature, timeout):
    import time
    body = {"model": model, "messages": msgs, "tools": synthetic.TOOLS, "max_tokens": max_tokens}
    if temperature is not None:
        body["temperature"] = temperature
    if EFFORT["value"]:
        body["chat_template_kwargs"] = {"reasoning_effort": EFFORT["value"]}
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"content-type": "application/json", "authorization": "Bearer local"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read()), time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--efforts", default="none,low,high,xhigh")
    ap.add_argument("--out", default="polling.jsonl")
    a, rest = ap.parse_known_args()
    synthetic.call = call
    for effort in a.efforts.split(","):
        EFFORT["value"] = effort
        tmp = Path(a.out).with_suffix(f".{effort}.tmp.jsonl")
        tmp.unlink(missing_ok=True)
        print(f"== effort={effort}", flush=True)
        sys.argv = ["synthetic.py", *rest, "--out", str(tmp)]
        synthetic.main()
        with open(a.out, "a") as fh:
            for line in tmp.read_text().splitlines():
                rec = json.loads(line)
                rec["effort"] = effort
                fh.write(json.dumps(rec) + "\n")
        tmp.unlink()


if __name__ == "__main__":
    main()
