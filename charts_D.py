"""Experiment D charts and summary: is greedy decoding repeatable at long context, and can the model combine many
facts spread through a long document?

    uv run --with matplotlib --with numpy python charts_D.py --fonts DIR

Reads results/indexer/determinism.jsonl and results/indexer/aggregate.*.jsonl (run_servers.sh D-*). Writes
results/indexer/summary.json and results/charts/indexer-{determinism,aggregate}.svg|png.
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
from pathlib import Path

import numpy as np

import house as H

R = H.HERE / "results" / "indexer"
LABELS = {"default": "Default server", "batch-invariant": "VLLM_BATCH_INVARIANT=1", "sorted-topk": "Indexer top-k sorted"}
MODES = {"sequential": "one at a time", "batched": "all at once"}
CTX_NAMES = {0: "facts only", 32768: "32K document", 131072: "128K document"}
CTX_COLORS = {0: H.STONE, 32768: H.INK2, 131072: H.TEAL}


def load(paths):
    rows = []
    for p in paths:
        rows += [json.loads(line) for line in Path(p).read_text().splitlines() if line.strip()]
    return rows


def ctx_label(n: int) -> str:
    return f"{n // 1024}K" if n >= 1024 else str(n)


def summarise(det, agg):
    out = {"determinism": [], "aggregate": {}}
    for r in det:
        out["determinism"].append({k: r.get(k) for k in ("label", "context", "mode", "repeats", "distinct",
                                                         "first_split", "prompt_tokens")})
    cells = collections.defaultdict(list)
    for r in agg:
        if r.get("error"):
            continue
        cells[(r["question"], r["effort"], r["context"], r["n"])].append(r)
    for (q, e, c, n), rs in sorted(cells.items()):
        cell = {"samples": len(rs), "prompt_tokens": int(np.mean([r["prompt_tokens"] for r in rs]))}
        if q == "list":
            cell["recall"] = float(np.mean([r["recall"] for r in rs]))
            cell["precision"] = float(np.mean([r["precision"] for r in rs]))
        else:
            cell["accuracy"] = float(np.mean([bool(r["correct"]) for r in rs]))
            if q == "count":
                errs = [r["abs_err"] for r in rs if r.get("abs_err") is not None]
                cell["mean_abs_err"] = float(np.mean(errs)) if errs else None
            cell["finish_length"] = sum(r.get("finish") == "length" for r in rs)
        out["aggregate"][f"{q}/{e}/{c}/{n}"] = cell
    out["errors"] = sum(bool(r.get("error")) for r in agg)
    return out


def chart_determinism(plt, det):
    contexts = sorted({r["context"] for r in det})
    labels = [l for l in LABELS if any(r["label"] == l for r in det)]
    fig, axes = plt.subplots(1, len(labels), figsize=(H.WIDTH, 4.6), sharey=True, squeeze=False)
    repeats = max(r["repeats"] for r in det)
    width = 0.38
    for ax, label in zip(axes[0], labels):
        for j, (mode, colour) in enumerate((("sequential", H.STONE), ("batched", H.TEAL))):
            for i, c in enumerate(contexts):
                rs = [r for r in det if r["label"] == label and r["mode"] == mode and r["context"] == c]
                if not rs:
                    continue
                d = rs[-1]["distinct"]
                x = i + (j - 0.5) * width
                ax.bar(x, d, width * 0.92, color=colour)
                ax.text(x, d + 0.08, str(d), ha="center", va="bottom", fontsize=10, color=H.INK)
                if d > 1 and rs[-1].get("first_split") is not None:
                    ax.text(x, d - 0.12, f"t{rs[-1]['first_split']}", ha="center", va="top", fontsize=8.5,
                            color=H.PAPER if colour == H.TEAL else H.INK)
        ax.set_xticks(range(len(contexts)), [ctx_label(c) for c in contexts])
        ax.set_xlabel("Prompt length (tokens)")
        ax.set_ylim(0, repeats + 0.6)
        ax.set_yticks(range(1, repeats + 1))
        ax.grid(axis="x", visible=False)
        ax.set_title(LABELS[label])
    axes[0][0].set_ylabel(f"Distinct outputs (of {repeats})")
    from matplotlib.patches import Patch
    legend = ([Patch(color=H.STONE), Patch(color=H.TEAL)],
              [f"Sent {MODES['sequential']}", f"Sent {MODES['batched']}"])
    return fig, legend


def chart_aggregate(plt, agg_summary):
    keys = [k.split("/") for k in agg_summary]
    contexts = sorted({int(k[2]) for k in keys})
    ns = sorted({int(k[3]) for k in keys})
    panels = [("count", "Count the facts", "accuracy"), ("max", "Find the largest code", "accuracy"),
              ("list", "List every fact", "recall")]
    fig, axes = plt.subplots(1, 3, figsize=(H.WIDTH, 4.6), sharey=True)
    for ax, (q, title, metric) in zip(axes, panels):
        for c in contexts:
            for effort, style in (("none", "-"), ("high", "--")):
                pts = [(n, agg_summary.get(f"{q}/{effort}/{c}/{n}", {}).get(metric)) for n in ns]
                pts = [(n, v) for n, v in pts if v is not None]
                if not pts:
                    continue
                xs, ys = zip(*pts)
                ax.plot(xs, [100 * y for y in ys], style, color=CTX_COLORS.get(c, H.INK), lw=2.2 if c else 1.6,
                        marker="o", ms=4)
        refusal = agg_summary.get(f"list/none/0/{ns[0]}", {}).get("recall")
        if q == "list" and refusal is not None and refusal < 0.5:
            ax.annotate("one line, no document:\n\"I don't have access\"", (ns[0], 100 * refusal), xytext=(18, 4),
                        textcoords="offset points", fontsize=9, color=H.MUTED, va="bottom")
        ax.set_xscale("log", base=4)
        ax.set_xticks(ns, [str(n) for n in ns])
        ax.minorticks_off()
        ax.set_xlabel("Facts planted (N)")
        ax.set_ylim(-4, 104)
        ax.set_yticks([0, 50, 100], ["0%", "50%", "100%"])
        ax.set_title(title)
    axes[0].set_ylabel("Correct (list: facts recalled)")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=CTX_COLORS.get(c, H.INK), lw=2.2) for c in contexts]
    labels = [CTX_NAMES.get(c, ctx_label(c)) for c in contexts]
    if any(k[1] == "high" for k in keys):
        handles.append(Line2D([], [], color=H.MUTED, lw=1.6, ls="--"))
        labels.append("high effort (dashed)")
    return fig, (handles, labels)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fonts", type=Path)
    ap.add_argument("--dir", type=Path, default=H.HERE / "results" / "indexer")
    a = ap.parse_args()
    global R
    R = a.dir
    plt = H.setup_style(a.fonts)
    det = load([R / "determinism.jsonl"]) if (R / "determinism.jsonl").exists() else []
    agg = load(sorted(glob.glob(str(R / "aggregate.*.jsonl"))))
    s = summarise(det, agg)
    (R / "summary.json").write_text(json.dumps(s, indent=1))
    if det:
        fig, legend = chart_determinism(plt, det)
        sorted_note = (" With the top-k sorted, runs 2 to 5 one at a time match each other; only run 1, the one that "
                       "fills the prefix cache, differs." if any(r["label"] == "sorted-topk" for r in det) else "")
        H.finish(fig, "indexer-determinism", "Past 2K tokens, the same prompt gives a different answer",
                 "Greedy decoding (temperature 0), the same Wikipedia prompt plus one question, sent five times. "
                 "Inside split bars, tN is the first output token where the answers differ." + sorted_note,
                 legend=legend)
    if agg:
        fig, legend = chart_aggregate(plt, s["aggregate"])
        H.finish(fig, "indexer-aggregate", "How many scattered facts can it combine?",
                 "N locker codes planted at random in a Wikipedia document; the model counts them, names the "
                 "highest, and lists them all. Three seeds per point.", legend=legend)
    print(json.dumps({k: v for k, v in s.items() if k != "aggregate"}, indent=1)[:1500])


if __name__ == "__main__":
    main()
