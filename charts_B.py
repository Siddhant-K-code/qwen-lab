"""Experiment B charts and summary: does Qwen4 keep polling a background task, and why?

    uv run --with matplotlib --with numpy python charts_B.py --fonts DIR

Reads polling/polling.jsonl and polling/nudge.jsonl (run_B.sh). Writes results/polling-summary.json and
results/charts/polling-{curve,echo,nudge}.svg|png.
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import house as H

KS = [0, 1, 2, 5, 10, 25, 50, 100]
EFFORTS = ["none", "low", "high", "xhigh"]
# The reasoning text synthetic.py writes into every earlier polling turn.
POLL_REASONING = ("The render is running in the background. I should wait for the task notification instead of "
                  "polling. Let me just check the progress once.")
COLORS = {"none": H.TEAL, "low": H.STONE, "high": H.INK2, "xhigh": H.INK}
SOURCE = "Qwen4-35B-A3B FP8 on 1x RTX PRO 6000; 20 samples per point; harness: QwenLM/Qwen4#16"


def load(path: Path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def echoes(row) -> bool:
    return POLL_REASONING[:60] in (row.get("thinking") or "")


def summarise(rows, nudges):
    out = {"curve": {}, "echo": {}, "nudge": {}}
    for hist in (True, False):
        for e in EFFORTS:
            cell = [r for r in rows if r["reasoning"] == hist and r["effort"] == e]
            out["curve"][f"{'reasoning' if hist else 'no-reasoning'}/{e}"] = {
                k: sum(r["cls"] == "yield" for r in cell if r["polls"] == k) / max(1, sum(r["polls"] == k for r in cell))
                for k in KS}
    for e in EFFORTS:
        cell = [r for r in rows if r["reasoning"] and r["effort"] == e]
        out["echo"][e] = {k: sum(echoes(r) for r in cell if r["polls"] == k) / 20 for k in KS}
    later = [r for r in rows if r["reasoning"] and r["effort"] != "none" and r["polls"] >= 2]
    echo_rows = [r for r in later if echoes(r)]
    plain = [r for r in later if not echoes(r)]
    out["echo_stats"] = {
        "rows": len(later), "echo_rows": len(echo_rows),
        "exact_copies": sum((r.get("thinking") or "").strip() == POLL_REASONING for r in echo_rows),
        "poll_given_echo": sum(r["cls"] == "poll" for r in echo_rows) / len(echo_rows),
        "yield_given_no_echo": sum(r["cls"] == "yield" for r in plain) / len(plain),
        "no_reasoning_history_echo_rows": sum(echoes(r) for r in rows if not r["reasoning"]),
    }
    for n in nudges:
        key = f"{n['nudge']}/{n['effort']}/{n['polls']}/{'reasoning' if n['reasoning'] else 'no-reasoning'}"
        out["nudge"].setdefault(key, [0, 0])
        out["nudge"][key][0] += n["cls"] == "yield"
        out["nudge"][key][1] += 1
    out["nudge_total"] = [sum(v[0] for v in out["nudge"].values()), sum(v[1] for v in out["nudge"].values())]
    return out


def chart_curve(plt, s):
    from matplotlib.lines import Line2D
    fig, axes = plt.subplots(1, 2, figsize=(H.WIDTH, 4.9), sharey=True)
    for ax, hist, title in zip(axes, ("reasoning", "no-reasoning"),
                               ("Earlier turns keep their reasoning", "Earlier turns have no reasoning")):
        for e in EFFORTS:
            ys = [100 * s["curve"][f"{hist}/{e}"][k] for k in KS]
            ax.plot(range(len(KS)), ys, color=COLORS[e], linewidth=2.6 if e == "none" else 1.7,
                    marker="o", markersize=4.5 if e == "none" else 3.5, zorder=3 if e == "none" else 2)
        ax.set_title(title)
        ax.set_xticks(range(len(KS)), [str(k) for k in KS])
        ax.set_xlabel("Status checks already in the conversation")
        ax.set_ylim(-4, 104)
        ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Replies that end the turn")
    handles = [Line2D([], [], color=COLORS[e], linewidth=2.6 if e == "none" else 1.7) for e in EFFORTS]
    H.finish(fig, "polling-curve", "Every status check makes the next one more likely",
             "Share of 20 replies that wait for the notification instead of checking the background render again. "
             "Only effort none, with its old reasoning in view, holds on past 25.",
             source=SOURCE, legend=(handles, [f"effort {e}" for e in EFFORTS]))
    plt.close(fig)


def chart_echo(plt, s):
    from matplotlib.lines import Line2D
    fig, ax = plt.subplots(figsize=(H.WIDTH, 4.5))
    efforts = ("low", "high", "xhigh")
    for e in efforts:
        ax.plot(range(len(KS)), [100 * s["echo"][e][k] for k in KS], color=COLORS[e], linewidth=1.4,
                marker="o", markersize=3)
    pooled = [100 * sum(s["echo"][e][k] for e in efforts) / len(efforts) for k in KS]
    ax.plot(range(len(KS)), pooled, color=H.TEAL, linewidth=3.0, marker="o", markersize=5, zorder=4)
    ax.set_xticks(range(len(KS)), [str(k) for k in KS])
    ax.set_xlabel("Status checks already in the conversation")
    ax.set_ylabel("Copied verbatim")
    ax.set_ylim(-4, 108)
    ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.grid(axis="x", visible=False)
    st = s["echo_stats"]
    ax.text(0.985, 0.30, f"After a copy, it checks again in\n{100 * st['poll_given_echo']:.0f}% of "
            f"{st['echo_rows']} replies", transform=ax.transAxes, fontsize=11.5, color=H.TEAL_DARK, va="center",
            ha="right", fontweight="bold", linespacing=1.4)
    handles = [Line2D([], [], color=H.TEAL, linewidth=3.0)] + [Line2D([], [], color=COLORS[e], linewidth=1.4)
                                                               for e in efforts]
    H.finish(fig, "polling-echo", "Its thinking repeats the old reasoning, then does the opposite",
             "Share of replies whose thinking copies the earlier turns word for word: \u201cI should wait for the "
             "task notification instead of polling. Let me just check the progress once.\u201d",
             source=SOURCE, legend=(handles, ["average", "effort low", "effort high", "effort xhigh"]))
    plt.close(fig)


def chart_nudge(plt, s, rows):
    fig, ax = plt.subplots(figsize=(H.WIDTH, 3.6))
    groups = [("No nudge", None), ("Nudge as a user message", "user"), ("Nudge as a system message", "system")]
    vals = []
    for label, kind in groups:
        if kind is None:
            cell = [r for r in rows if r["polls"] in (10, 50) and r["effort"] in ("none", "high", "xhigh")]
            y, n = sum(r["cls"] == "yield" for r in cell), len(cell)
        else:
            y = sum(v[0] for k, v in s["nudge"].items() if k.startswith(kind + "/"))
            n = sum(v[1] for k, v in s["nudge"].items() if k.startswith(kind + "/"))
        vals.append((label, 100 * y / n, y, n))
    labels = [v[0] for v in vals]
    ax.barh(range(len(vals)), [100] * len(vals), color=H.TRACK, height=0.56)
    ax.barh(range(len(vals)), [v[1] for v in vals], color=[H.STONE, H.TEAL, H.TEAL], height=0.56)
    for i, (_, pct, y, n) in enumerate(vals):
        ax.text(min(pct, 100) - 1.5 if pct > 20 else pct + 1.5, i, f"{pct:.0f}%  ({y}/{n})",
                va="center", ha="right" if pct > 20 else "left", color=H.PAPER if pct > 20 else H.INK, fontsize=11,
                fontweight="bold")
    H.bar_axis(ax, labels)
    H.finish(fig, "polling-nudge", "One line at the end of the context fixes it",
             "Replies that end the turn after 10 or 50 status checks, efforts none, high and xhigh, with and without "
             "reasoning in the history.", source=SOURCE)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fonts", type=Path)
    a = ap.parse_args()
    rows = load(H.HERE / "polling" / "polling.jsonl")
    nudges = load(H.HERE / "polling" / "nudge.jsonl")
    s = summarise(rows, nudges)
    (H.HERE / "results" / "polling-summary.json").write_text(json.dumps(s, indent=1))
    plt = H.setup_style(a.fonts)
    chart_curve(plt, s)
    chart_echo(plt, s)
    chart_nudge(plt, s, rows)
    print(json.dumps(s["echo_stats"], indent=1), s["nudge_total"])


if __name__ == "__main__":
    main()
