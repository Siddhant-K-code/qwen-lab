#!/usr/bin/env python3
"""Record which of Qwen4's 256 routed experts every prompt token picks, in all 40 layers.

Needs a vLLM server started with --enable-return-routed-experts (which requires prefix caching; every text here is
distinct, and the script exits if the routes miss any prompt token). Each text goes to /v1/completions as token ids
with max_tokens=1; the response carries the routes as a base64 .npy array shaped [tokens, layers, top_k].

  python3 collect.py --url http://127.0.0.1:8000 --tokens 2048 --out results/routing

Writes routes.npz (one int16 array per text) and meta.json (token ids and pieces, groups, tokenizer cost).
"""
import argparse
import base64
import io
import json
import os
import sys

import numpy as np

import texts

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "indexer"))
import hay  # noqa: E402


def post(url, path, body):
    return hay.post(url, path, body, timeout=600)


def tokenize(url, model, text):
    r = post(url, "/tokenize", {"model": model, "prompt": text, "add_special_tokens": False, "return_token_strs": True})
    return r["tokens"], r.get("token_strs")


def routes(url, model, ids):
    r = post(url, "/v1/completions", {"model": model, "prompt": ids, "max_tokens": 1, "temperature": 0})
    blob = r["choices"][0].get("routed_experts")
    if blob is None:
        sys.exit("no routed_experts in the response: start the server with --enable-return-routed-experts")
    arr = np.load(io.BytesIO(base64.b64decode(blob)))
    if arr.shape[0] < len(ids):
        sys.exit(f"routes cover {arr.shape[0]} of {len(ids)} prompt tokens (a prefix-cache hit?)")
    return arr[: len(ids)].astype(np.int16)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--tokens", type=int, default=2048, help="tokens per map domain")
    ap.add_argument("--probe-tokens", type=int, default=512)
    ap.add_argument("--out", default="results/routing")
    ap.add_argument("--texts", help="JSON cache of the input texts; written on first use so every server config "
                                    "routes the same Wikipedia revision")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    if a.texts and os.path.exists(a.texts):
        with open(a.texts) as fh:
            cached = json.load(fh)
        domains, probes = cached["domains"], {k: tuple(v) for k, v in cached["probes"].items()}
    else:
        domains, probes = texts.domains(), texts.probes()
        if a.texts:
            with open(a.texts, "w") as fh:
                json.dump({"domains": domains, "probes": probes}, fh, ensure_ascii=False)
    items = [(name, "domain", name, text, a.tokens) for name, text in domains.items()]
    items += [(name, "probe", group, text, a.probe_tokens) for name, (group, text) in probes.items()]
    meta = {"model": a.model, "python": sys.version.split()[0], "texts": {}, "parallel": {}}
    for lang, text in texts.PARALLEL.items():
        meta["parallel"][lang] = {"chars": len(text), "tokens": len(tokenize(a.url, a.model, text)[0])}
    arrays = {}
    for i, (name, kind, group, text, limit) in enumerate(items):
        ids, pieces = tokenize(a.url, a.model, text)
        corpus_tokens = len(ids)
        ids, pieces = ids[:limit], (pieces or [])[:limit]
        arr = routes(a.url, a.model, ids)
        key = f"t{i:02d}"
        arrays[key] = arr
        meta["texts"][name] = {"key": key, "kind": kind, "group": group, "tokens": len(ids), "chars": len(text),
                               "corpus_tokens": corpus_tokens, "ids": ids, "pieces": pieces}
        meta.update(layers=int(arr.shape[1]), top_k=int(arr.shape[2]))
        print(f"{kind:6s} {name:28s} {len(ids):5d} tokens  routes {arr.shape}", flush=True)
    np.savez_compressed(os.path.join(a.out, "routes.npz"), **arrays)
    with open(os.path.join(a.out, "meta.json"), "w") as fh:
        json.dump(meta, fh, ensure_ascii=False)
    print(f"wrote {a.out}/routes.npz and meta.json")


if __name__ == "__main__":
    main()
