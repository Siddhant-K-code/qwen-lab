#!/usr/bin/env python3
"""Is Qwen4 at temperature 0 deterministic, and does it depend on context length?

For each context length, the same request (a Wikipedia haystack, then "summarise it") is sent R times one after
another (batch of one) and R times at once (one batch), at temperature 0 with effort none. We record the output
token ids and report how many distinct outputs came back and where the first one split from the rest. Run once on a
normal server and once with VLLM_BATCH_INVARIANT=1, labelled with --label.

  python3 determinism.py --url http://127.0.0.1:8000 --lengths 1024,4096,32768,131072 --repeats 5 \
      --label default --out determinism.jsonl
"""
import argparse
import concurrent.futures as cf
import json
import time

import hay

QUESTION = "\n\nSummarise the document above in about 150 words."


def one(url, model, text, max_tokens):
    t0 = time.time()
    r = hay.post(url, "/v1/chat/completions", {
        "model": model, "messages": [{"role": "user", "content": text + QUESTION}], "temperature": 0,
        "max_tokens": max_tokens, "return_token_ids": True, "chat_template_kwargs": {"reasoning_effort": "none"}})
    ch = r["choices"][0]
    ids = ch.get("token_ids")
    if ids is None:
        ids = (ch.get("message") or {}).get("token_ids")
    return {"ids": ids, "text": (ch.get("message") or {}).get("content") or "", "secs": round(time.time() - t0, 2),
            "prompt_tokens": r["usage"]["prompt_tokens"], "completion_tokens": r["usage"]["completion_tokens"]}


def first_split(seqs):
    """Index of the first position where the sequences do not all agree, or None if they are identical."""
    n = min(len(s) for s in seqs)
    for i in range(n):
        if len({s[i] for s in seqs}) > 1:
            return i
    return None if len({len(s) for s in seqs}) == 1 else n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--lengths", default="1024,4096,32768,131072")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--label", default="default")
    ap.add_argument("--cache", default="/data/wiki_corpus.txt")
    ap.add_argument("--out", default="determinism.jsonl")
    a = ap.parse_args()
    with open(a.out, "a") as fh:
        for n in (int(x) for x in a.lengths.split(",")):
            text = hay.haystack(a.url, a.model, a.cache, n)
            for mode in ("sequential", "batched"):
                if mode == "sequential":
                    outs = [one(a.url, a.model, text, a.max_tokens) for _ in range(a.repeats)]
                else:
                    with cf.ThreadPoolExecutor(a.repeats) as ex:
                        outs = list(ex.map(lambda _: one(a.url, a.model, text, a.max_tokens), range(a.repeats)))
                seqs = [tuple(o["ids"] or o["text"]) for o in outs]
                rec = {"label": a.label, "context": n, "mode": mode, "repeats": a.repeats,
                       "distinct": len(set(seqs)), "first_split": first_split(seqs),
                       "prompt_tokens": outs[0]["prompt_tokens"], "lens": [len(s) for s in seqs],
                       "secs": [o["secs"] for o in outs], "texts": [o["text"] for o in outs],
                       "ids": [list(s) for s in seqs] if outs[0]["ids"] is not None else None}
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                print(f"{a.label:<10} ctx={n:<7} {mode:<10} distinct={rec['distinct']}/{a.repeats} "
                      f"first_split={rec['first_split']} prompt={rec['prompt_tokens']}", flush=True)


if __name__ == "__main__":
    main()
