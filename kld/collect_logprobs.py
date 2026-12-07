#!/usr/bin/env python3
"""Collect top-K prompt logprobs on fixed token windows, for one server configuration.

Run once per server config (weights x KV-cache dtype). The windows are token ids built once by --make-windows and
reused, so every config scores the same tokens. compare.py turns the outputs into KLD against the BF16 reference.

  python3 collect_logprobs.py --make-windows --windows windows.json          # once, on any server
  python3 collect_logprobs.py --windows windows.json --label fp8-nvfp4 --out logprobs/
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "indexer"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "routing"))
import hay  # noqa: E402
import texts  # noqa: E402

K = 20


def post(url, path, body):
    return hay.post(url, path, body, timeout=3600)


def stdlib_python():
    import inspect
    import argparse as m1, json.decoder as m2, logging as m3, pathlib as m4, subprocess as m5, typing as m6
    return "\n\n".join(inspect.getsource(m) for m in (m1, m2, m3, m4, m5, m6))


def make_windows(url, model, cache):
    sources = {"english": hay.corpus(cache), "python": stdlib_python(),
               "chinese": texts.wiki_text("zh", "月球") + "\n\n" + texts.wiki_text("zh", "太阳系"),
               "maths": texts.domains()["maths"]}
    plan = [("english", 2048), ("python", 2048), ("chinese", 2048), ("maths", 2048), ("english", 32768),
            ("python", 32768)]
    out = {}
    for src, n in plan:
        ids = hay.tokenize(url, model, sources[src][: n * 8])
        if len(ids) < n:
            sys.exit(f"{src}: only {len(ids)} tokens")
        out[f"{src}-{n // 1024}k"] = ids[:n]
    return out


def collect(url, model, ids):
    r = post(url, "/v1/completions", {"model": model, "prompt": ids, "max_tokens": 1, "temperature": 0,
                                      "prompt_logprobs": K})
    plp = r["choices"][0]["prompt_logprobs"]
    n = len(ids)
    top_ids = np.full((n, K), -1, np.int32)
    top_lps = np.full((n, K), -np.inf, np.float32)
    actual = np.full(n, np.nan, np.float32)
    for i, entry in enumerate(plp):
        if not entry:
            continue
        ranked = sorted(((int(t), v["logprob"], v.get("rank") or 0) for t, v in entry.items()), key=lambda x: -x[1])
        for j, (t, lp, rank) in enumerate(ranked[:K]):
            top_ids[i, j], top_lps[i, j] = t, lp
        for t, lp, _ in ranked:
            if t == ids[i]:
                actual[i] = lp
    return top_ids, top_lps, actual


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--windows", default="windows.json")
    ap.add_argument("--make-windows", action="store_true")
    ap.add_argument("--cache", default="/data/wiki_corpus.txt")
    ap.add_argument("--label")
    ap.add_argument("--out", default="logprobs")
    a = ap.parse_args()
    if a.make_windows:
        with open(a.windows, "w") as fh:
            json.dump(make_windows(a.url, a.model, a.cache), fh)
        print(f"wrote {a.windows}")
        return
    windows = json.load(open(a.windows))
    os.makedirs(a.out, exist_ok=True)
    arrays = {}
    for name, ids in windows.items():
        t0 = time.time()
        top_ids, top_lps, actual = collect(a.url, a.model, ids)
        arrays[f"{name}/ids"], arrays[f"{name}/lps"], arrays[f"{name}/actual"] = top_ids, top_lps, actual
        ppl = float(np.exp(-np.nanmean(actual)))
        print(f"{a.label:<14} {name:<12} {len(ids):6d} tokens  ppl={ppl:.3f}  {time.time() - t0:.1f}s", flush=True)
    np.savez_compressed(os.path.join(a.out, f"{a.label}.npz"), **arrays)
    print(f"wrote {a.out}/{a.label}.npz")


if __name__ == "__main__":
    main()
