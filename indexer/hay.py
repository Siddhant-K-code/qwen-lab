"""Shared helpers for the long-context experiments: a Wikipedia haystack cut to an exact token count.

Standard library only, so it runs on the GPU box next to the server. Wikipedia text is fetched at run time and cached
in --cache; it is not committed.
"""
import http.client
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

UA = {"User-Agent": "qwen4-long-context-study/0.1 (https://github.com/Siddhant-K-code)"}
ARTICLES = ["History of the United Kingdom", "Roman Empire", "Moon", "History of India", "Chemistry", "Byzantine Empire",
            "History of China", "Industrial Revolution", "Ottoman Empire", "Ancient Egypt", "History of Japan",
            "Renaissance", "Solar System", "Evolution", "History of Europe", "Mughal Empire", "Cold War", "Mathematics",
            "History of the Internet", "Climate change", "French Revolution", "Photosynthesis", "Plate tectonics",
            "History of medicine", "Silk Road", "Printing press", "Steam engine", "Black Death"]


def post(url, path, body, timeout=1800, retry_s=600):
    """POST JSON and return the reply. A refused or dropped connection (the SSH tunnel to the box drops now and then)
    is retried every 10 s for up to retry_s; an HTTP error or a timeout is raised at once."""
    deadline = time.time() + retry_s
    while True:
        req = urllib.request.Request(url.rstrip("/") + path, data=json.dumps(body).encode(),
                                     headers={"content-type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError:
            raise
        except (urllib.error.URLError, http.client.RemoteDisconnected, ConnectionError) as exc:
            if isinstance(getattr(exc, "reason", None), TimeoutError) or time.time() > deadline:
                raise
            print(f"  {path}: {exc!r}; retrying in 10 s", file=sys.stderr, flush=True)
            time.sleep(10)


def wiki(title):
    q = urllib.parse.urlencode({"action": "query", "format": "json", "redirects": 1, "titles": title,
                                "prop": "extracts", "explaintext": 1})
    req = urllib.request.Request(f"https://en.wikipedia.org/w/api.php?{q}", headers=UA)
    with urllib.request.urlopen(req, timeout=60) as r:
        page = next(iter(json.loads(r.read())["query"]["pages"].values()))
    return page.get("extract") or ""


def corpus(cache):
    if os.path.exists(cache):
        return open(cache).read()
    parts = [wiki(t) for t in ARTICLES]
    text = "\n\n".join(p for p in parts if p)
    with open(cache, "w") as fh:
        fh.write(text)
    return text


def tokenize(url, model, text):
    return post(url, "/tokenize", {"model": model, "prompt": text, "add_special_tokens": False})["tokens"]


def detokenize(url, model, ids):
    return post(url, "/detokenize", {"model": model, "tokens": ids})["prompt"]


def haystack(url, model, cache, n_tokens):
    """The first n_tokens tokens of the corpus, as text."""
    text = corpus(cache)
    ids = tokenize(url, model, text[: n_tokens * 6])
    if len(ids) < n_tokens:
        raise SystemExit(f"corpus too short: {len(ids)} < {n_tokens} tokens")
    return detokenize(url, model, ids[:n_tokens])
