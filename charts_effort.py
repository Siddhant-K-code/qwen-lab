"""Effort inversion charts: how much Qwen4 thinks per request in real Claude Code sessions, by reasoning effort and
conversation depth, and the controlled replay that tests why.

    uv run --with matplotlib --with numpy python charts_effort.py --fonts DIR

Reads results/proxy.jsonl (effort_proxy.py, one line per model request; only experiment A's final matrix, the rows
after MATRIX_START) and, if present, results/effort-replay.jsonl (agentic/effort_replay.py). Writes
results/effort-summary.json and results/charts/effort-{depth,replay}.svg|png.

Depth is the number of messages in the request. Thinking is the length of the thinking text the model streamed back,
in characters; effort_proxy.py counts it from the same stream Claude Code receives.
"""

from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path

import house as H

RES = H.HERE / "results"
MATRIX_START = 1796642400  # 7 Dec 2026 16:40 local, after the effort override fix and the tunnel fix
EFFORTS = ["low", "high", "xhigh"]
COLORS = {"low": H.TEAL_LIGHT, "high": H.TEAL, "xhigh": H.INK}
MARKERS = {"low": "o", "high": "s", "xhigh": "D"}
BUCKETS = [(1, 20), (21, 40), (41, 60), (61, 80), (81, 120), (121, 10_000)]
LABELS = ["1-20", "21-40", "41-60", "61-80", "81-120", "121+"]
MIN_N = 15  # hide a point with fewer requests than this


def load(path: Path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def depth_stats(rows):
    out = {}
    for e in EFFORTS:
        mine = [r for r in rows if r.get("effort") == e and r.get("status") == 200]
        cells = []
        for lo, hi in BUCKETS:
            th = [r["thinking_chars"] for r in mine if lo <= r["n_messages"] <= hi]
            cells.append({"n": len(th), "median": st.median(th) if th else None,
                          "none": sum(t == 0 for t in th) / len(th) if th else None})
        th = [r["thinking_chars"] for r in mine]
        # Long runs make most of the requests, so also summarise each run first, then take the median across runs.
        per_run = {}
        for r in mine:
            per_run.setdefault(r["run"], []).append(r["thinking_chars"])
        run_med = [st.median(v) for v in per_run.values()]
        run_none = [sum(t == 0 for t in v) / len(v) for v in per_run.values()]
        out[e] = {"requests": len(th), "median": st.median(th) if th else None,
                  "none": sum(t == 0 for t in th) / len(th) if th else None,
                  "runs": len(per_run), "run_median_of_medians": st.median(run_med) if run_med else None,
                  "run_median_none": st.median(run_none) if run_none else None,
                  "runs_mostly_no_thinking": sum(x > 0.5 for x in run_none), "buckets": cells}
    return out


def source_label(source):
    hit = next(RES.glob(f"agentic/qwen4-*/{source}"), None)
    return hit.parent.name.split("-", 1)[1] if hit else source


def replay_stats(rows):
    out = {}
    for r in rows:
        key = f"{source_label(r['source'])}/{r['depth']}/{r['variant']}/{r['effort']}"
        out.setdefault(key, []).append(r)
    return {k: {"n": len(v), "n_messages": v[0]["n_messages"], "median": st.median(x["thinking_chars"] for x in v),
                "thought": sum(x["thinking_chars"] > 0 for x in v), "source": v[0]["source"],
                "output_tokens": st.median(x["output_tokens"] for x in v)} for k, v in sorted(out.items())}


def chart_depth(plt, s):
    import numpy as np
    fig, axes = plt.subplots(1, 2, figsize=(H.WIDTH, 4.3))
    x = np.arange(len(BUCKETS))
    for ax, key, title in ((axes[0], "median", "Median thinking per request, characters"),
                           (axes[1], "none", "Requests with no thinking at all")):
        top = 0
        for e in EFFORTS:
            ys = [c[key] if c["n"] >= MIN_N else None for c in s[e]["buckets"]]
            ys = [None if y is None else (100 * y if key == "none" else y) for y in ys]
            pts = [(i, y) for i, y in zip(x, ys) if y is not None]
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=COLORS[e], marker=MARKERS[e], markersize=5,
                    linewidth=2)
            top = max([top] + [p[1] for p in pts])
        ax.set_xticks(x, LABELS)
        ax.set_xlabel("Messages in the request")
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
        if key == "none":
            ax.set_ylim(0, 100)
            ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
        else:
            ax.set_ylim(0, top * 1.15)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=COLORS[e], marker=MARKERS[e], linewidth=2, markersize=5) for e in EFFORTS]
    return fig, (handles, [f"{e} ({s[e]['requests']} requests)" for e in EFFORTS])


def chart_replay(plt, s, sources, depths):
    """Rows: the session whose history is replayed. Columns: earlier thinking kept or removed. Bars: how many of the
    N replies at each effort contained any thinking."""
    fig, axes = plt.subplots(len(sources), 2, figsize=(H.WIDTH, 2.4 * len(sources) + 1.2), sharey=True,
                             squeeze=False)
    w = 0.26
    n = max(v["n"] for v in s.values())
    for row, src in enumerate(sources):
        for col, (variant, title) in enumerate((("kept", "thinking kept"), ("stripped", "thinking removed"))):
            ax = axes[row][col]
            for j, e in enumerate(EFFORTS):
                for i, d in enumerate(depths):
                    v = s.get(f"{src}/{d}/{variant}/{e}")
                    if v:
                        ax.bar(i + (j - 1) * w, v["thought"], w * 0.92, color=COLORS[e], linewidth=0)
            ns = [s.get(f"{src}/{d}/{variant}/{EFFORTS[0]}", {}).get("n_messages", d) for d in depths]
            ax.set_xticks(range(len(depths)), [f"{m} messages" for m in ns])
            ax.set_ylim(0, n)
            ax.set_yticks([0, n // 2, n], [str(0), str(n // 2), str(n)])
            ax.set_title(f"{src.capitalize()}-arm session, {title}")
            ax.grid(axis="x", visible=False)
        axes[row][0].set_ylabel(f"Replies that thought, of {n}")
    from matplotlib.patches import Patch
    return fig, ([Patch(color=COLORS[e]) for e in EFFORTS], [f"replayed at {e}" for e in EFFORTS])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fonts", type=Path)
    a = ap.parse_args()
    proxy = [r for r in load(RES / "proxy.jsonl") if r.get("time", 0) > MATRIX_START
             and not str(r.get("run", "")).startswith("replay-")]
    replay = load(RES / "effort-replay.jsonl")
    summary = {"depth": depth_stats(proxy), "replay": replay_stats(replay) if replay else None}
    (RES / "effort-summary.json").write_text(json.dumps(summary, indent=1))
    for e in EFFORTS:
        d = summary["depth"][e]
        print(f"{e:6} {d['requests']:5} requests, {d['runs']:3} runs, median thinking {d['median']}, "
              f"no thinking {100 * (d['none'] or 0):.0f}%; per run: median {d['run_median_of_medians']}, "
              f"no thinking {100 * (d['run_median_none'] or 0):.0f}%, {d['runs_mostly_no_thinking']} runs >50% none")
        print("       " + "  ".join(f"{lab}: {c['median']} / {100 * (c['none'] or 0):.0f}% (n={c['n']})"
                                    for lab, c in zip(LABELS, d["buckets"])))
    plt = H.setup_style(a.fonts)
    src = "Qwen4-35B-A3B FP8 on 1x RTX PRO 6000 via Claude Code, 7 Dec 2026; five agent-trace issues"
    fig, legend = chart_depth(plt, summary["depth"])
    H.finish(fig, "effort-depth", "At xhigh effort, Qwen4 skipped thinking more often",
             "Every model request in experiment A's sessions, grouped by how long the conversation was. Points "
             f"with fewer than {MIN_N} requests are left out.", source=src, legend=legend)
    if replay:
        for k, v in summary["replay"].items():
            print(f"{k:28} n={v['n']} msgs={v['n_messages']} thought={v['thought']} median={v['median']} "
                  f"out={v['output_tokens']}")
        depths = sorted({r["depth"] for r in replay})
        sources = [e for e in EFFORTS if any(k.startswith(e + "/") for k in summary["replay"])]
        n = max(v["n"] for v in summary["replay"].values())
        fig, legend = chart_replay(plt, summary["replay"], sources, depths)
        H.finish(fig, "effort-replay", "Qwen4 thinks when its history thinks, at any effort",
                 f"Two real sessions cut at three points and replayed {n} times at each effort, with the earlier "
                 "thinking kept or removed. Bars count the replies that contained any thinking.", source=src,
                 legend=legend)


if __name__ == "__main__":
    main()
