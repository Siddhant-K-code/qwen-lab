#!/usr/bin/env python3
"""Aggregation cliff: can Qwen4 combine N facts scattered through a long document?

Qwen4's full-attention layers use a sparse indexer that lets each query token look at 2,048 selected tokens. Needle
tests ask for one fact. Here we plant N facts ("The locker code for <name> is <4 digits>.") at random places in a
Wikipedia haystack and ask three questions about the same document:

  count  How many locker codes are there?              (one integer; needs every fact at once)
  max    Whose locker code is the highest?             (one name; needs every fact at once)
  list   List every name with its code.                (recall and precision over N pairs)

context 0 means the facts alone with no haystack, which separates "too many facts" from "too much document". The
three questions share the document prefix, so prefix caching pays for the prefill once per document.

  python3 aggregate.py --contexts 0,32768,131072 --ns 1,4,16,64,256,1024 --seeds 3 --out aggregate.jsonl
"""
import argparse
import json
import random
import re
import time

import hay

FIRST = ["Ada", "Bram", "Cleo", "Dov", "Esme", "Finn", "Gita", "Hugo", "Ines", "Jory", "Kai", "Lena", "Milo", "Nora",
         "Otto", "Pia", "Quinn", "Rhea", "Sami", "Tove", "Ugo", "Vera", "Wim", "Xena", "Yuri", "Zara", "Arlo", "Bea",
         "Cyrus", "Dara", "Elio", "Faye"]
LAST = ["Abbott", "Barlow", "Castell", "Dunmore", "Ellery", "Fenwick", "Garrow", "Hollis", "Ingram", "Jessop",
        "Kendall", "Lowry", "Marsh", "Nettle", "Orme", "Pargeter", "Quayle", "Rook", "Sallow", "Thorne", "Underhill",
        "Vane", "Wexley", "Yarrow", "Zeller", "Ashby", "Brook", "Corwin", "Dacre", "Eastwood", "Frome", "Gale"]
QUESTIONS = {
    "count": "How many different people have a locker code in the document above? Answer with a single integer on "
             "the last line, like: ANSWER: 12",
    "max": "Which person has the highest locker code in the document above? Answer with the full name on the last "
           "line, like: ANSWER: Ada Abbott",
    "list": "List every person who has a locker code in the document above, with their code, one per line, like: "
            "Ada Abbott: 1234. Write nothing else.",
}


def make_facts(n, rng):
    names = rng.sample([f"{f} {l}" for f in FIRST for l in LAST], n)
    codes = rng.sample(range(1000, 10000), n)
    return list(zip(names, codes))


def build(url, model, cache, context, facts, rng):
    lines = [f"The locker code for {name} is {code}." for name, code in facts]
    if context == 0:
        return "\n".join(lines)
    paras = hay.haystack(url, model, cache, context).split("\n")
    for line in lines:
        paras.insert(rng.randrange(len(paras) + 1), line)
    return "\n".join(paras)


def ask(url, model, doc, q, effort, max_tokens):
    t0 = time.time()
    r = hay.post(url, "/v1/chat/completions", {
        "model": model, "messages": [{"role": "user", "content": doc + "\n\n" + QUESTIONS[q]}],
        "temperature": 1.0, "top_p": 0.95, "top_k": 20, "max_tokens": max_tokens,
        "chat_template_kwargs": {"reasoning_effort": effort}})
    m = r["choices"][0]["message"]
    return {"text": m.get("content") or "", "reasoning_chars": len(m.get("reasoning_content") or m.get("reasoning") or ""),
            "finish": r["choices"][0]["finish_reason"], "prompt_tokens": r["usage"]["prompt_tokens"],
            "completion_tokens": r["usage"]["completion_tokens"], "secs": round(time.time() - t0, 2)}


def score(q, text, facts):
    truth = dict(facts)
    if q == "list":
        got = {}
        for name, code in re.findall(r"([A-Z][a-z]+ [A-Z][a-z]+)\s*[:\-]\s*(\d{4})", text):
            got[name] = int(code)
        right = sum(1 for k, v in got.items() if truth.get(k) == v)
        return {"recall": right / len(facts), "precision": right / len(got) if got else 0.0, "listed": len(got)}
    tail = text.strip().splitlines()[-1] if text.strip() else ""
    m = re.search(r"ANSWER:\s*(.+)", text)
    ans = (m.group(1) if m else tail).strip().rstrip(".")
    if q == "count":
        d = re.search(r"\d+", ans)
        got = int(d.group()) if d else None
        return {"answer": got, "correct": got == len(facts), "abs_err": abs(got - len(facts)) if got is not None else None}
    best = max(facts, key=lambda f: f[1])[0]
    return {"answer": ans[:80], "correct": ans.lower() == best.lower(), "truth": best}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--contexts", default="0,32768,131072")
    ap.add_argument("--ns", default="1,4,16,64,256,1024")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--seed-ids", help="comma-separated seeds to run (overrides --seeds), to split work across processes")
    ap.add_argument("--efforts", default="none,high", help="efforts for count and max; list always uses none")
    ap.add_argument("--cache", default="/data/wiki_corpus.txt")
    ap.add_argument("--out", default="aggregate.jsonl")
    a = ap.parse_args()
    done = set()  # rows already answered, so a rerun after a crash picks up where it stopped
    try:
        with open(a.out) as fh:
            done = {(r["context"], r["n"], r["seed"], r["question"], r["effort"])
                    for r in map(json.loads, fh) if not r.get("error")}
    except FileNotFoundError:
        pass
    with open(a.out, "a") as fh:
        for context in (int(x) for x in a.contexts.split(",")):
            for n in (int(x) for x in a.ns.split(",")):
                seeds = [int(s) for s in a.seed_ids.split(",")] if a.seed_ids else range(a.seeds)
                for seed in seeds:
                    jobs = [(q, e) for q in ("count", "max") for e in a.efforts.split(",")] + [("list", "none")]
                    jobs = [(q, e) for q, e in jobs if not (q == "max" and n == 1)
                            and (context, n, seed, q, e) not in done]
                    if not jobs:
                        continue
                    rng = random.Random(f"{context}-{n}-{seed}")
                    facts = make_facts(n, rng)
                    doc = build(a.url, a.model, a.cache, context, facts, rng)
                    for q, effort in jobs:
                        max_tokens = n * 16 + 512 if q == "list" else 16384
                        try:
                            res = ask(a.url, a.model, doc, q, effort, max_tokens)
                        except Exception as exc:  # noqa: BLE001 - record and keep going
                            res = {"error": repr(exc)[:300]}
                        rec = {"context": context, "n": n, "seed": seed, "question": q, "effort": effort, **res}
                        if "text" in res:
                            rec.update(score(q, res["text"], facts))
                            rec["text"] = res["text"][-2000:]
                        fh.write(json.dumps(rec) + "\n")
                        fh.flush()
                        keys = ("correct", "answer", "recall", "precision", "error")
                        print(f"ctx={context:<7} n={n:<5} seed={seed} {q:<5} {effort:<5} "
                              + " ".join(f"{k}={rec[k]}" for k in keys if k in rec)
                              + f" secs={rec.get('secs')}", flush=True)


if __name__ == "__main__":
    main()
