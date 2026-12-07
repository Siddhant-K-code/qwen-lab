"""Experiment A summary and charts: Qwen4 as a Claude Code backend on five closed agent-trace issues, at four
reasoning efforts, next to the Ergo and Sonnet runs from the Ergo study.

    uv run --with matplotlib --with numpy python analyze_A.py --fonts DIR

Reads results/agentic.jsonl (run_task.sh), results/proxy.jsonl (effort_proxy.py: one line per model request),
results/noop-floor.jsonl (agentic/noop_floor.sh) and the Ergo study's results/summary.json. Writes
results/agentic-summary.json, results/agentic-summary.md and results/charts/agentic-{recovered,work}.svg|png.

Grading is the Ergo study's: the agent works at the fix's parent commit, then the fix's own test files are copied in
and run. Strict pass needs every one of them to pass; hidden-test share is passed / (passed + failed). A test file
that fails to import scores 0 of 1.

Hidden-test share has a high floor: with no change at all, 80 to 97% of each fix's tests already pass on the parent
commit. So the headline is fix tests recovered, (passed - floor passed) / floor failed: the share of the tests that
fail before the fix that the run makes pass. It goes negative when a run breaks tests that passed before.

Runs that Claude Code ended on an API error (claude.json terminal_reason api_error) are dropped with a warning; they
measure the connection, not the model.

Turns are claude.json's num_turns, the Ergo study's measure, except for runs that a background-task notification
resumed: claude.json counts only their last segment, so bg_polls.fixed_turns() recounts them from the transcript.
"Background checks" are tool calls that read a background command's output before Claude Code's notification that it
finished (bg_polls.py), the real-session version of experiment B.

Every Qwen4 request must show the arm's own effort in the proxy log and Claude Code's output_config effort removed;
the script warns on any run that does not (see results/prefix-allhigh/README.md for why).
"""

from __future__ import annotations

import argparse
import collections
import json
import statistics as st
from pathlib import Path

import numpy as np

import bg_polls as BG
import house as H

RES = H.HERE / "results"
ERGO = H.HERE.parent / "ergo-mi350x-dec02-2026" / "results" / "summary.json"
EFFORTS = ["off", "low", "high", "xhigh"]
TASKS = ["real-149-hooks-pending-call-ids", "real-576-hook-result-json", "real-578-import-tool-pairing",
         "real-566-import-refuse-non-claude", "real-564-import-usage-cost-otlp"]
SHORT = {t: "#" + t.split("-")[1] for t in TASKS}
# Anything that could fetch or read the fixed agent-trace instead of the checkout under test.
LEAK_MARKERS = ("pypi.org", "pythonhosted", "pip download", "pip install", "pip index", "urllib.request",
                "curl ", "wget ", "github.com/Siddhant-K-code", "site-packages/agent_trace", "work/projects/agent-trace",
                "uv tool", "uvx ")
ARM_COLORS = {"Qwen4 off": H.TEAL_LIGHT, "Qwen4 low": H.TEAL_MID, "Qwen4 high": H.TEAL, "Qwen4 xhigh": H.TEAL_DARK,
              "Ergo medium": H.STONE, "Sonnet": H.INK2}


def load_jsonl(p: Path):
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def share(r):
    p, f = r.get("tests_passed"), r.get("tests_failed")
    return p / (p + f) if p is not None and f is not None and p + f else None


FLOOR = {r["task"]: r for r in load_jsonl(RES / "noop-floor.jsonl")}


def recovered(r):
    f0 = FLOOR.get(r["task"])
    if not f0 or r.get("tests_passed") is None or not f0["tests_failed"]:
        return None
    return (r["tests_passed"] - f0["tests_passed"]) / f0["tests_failed"]


def api_error(run_dir: Path):
    try:
        d = json.loads((run_dir / "claude.json").read_text())
    except (OSError, ValueError):
        return None
    return d.get("api_error_status") or (d.get("terminal_reason") == "api_error") or None


def proxy_stats(reqs):
    """Per-run numbers from the proxy log: requests, tokens, thinking, repeated identical tool calls, leak hits."""
    ok = [q for q in reqs if q.get("status") == 200]
    calls = [tuple(t.get("sha") for t in q.get("tools") or []) for q in ok]
    streak = best = 0
    for a, b in zip([None] + calls, calls):
        streak = streak + 1 if b and a == b else 1
        best = max(best, streak)
    inputs = [t.get("input") or "" for q in ok for t in q.get("tools") or []]
    leaks = sorted({m for m in LEAK_MARKERS for s in inputs if m in s})
    u = [q.get("usage") or {} for q in ok]
    return {
        "requests": len(reqs), "errors": len(reqs) - len(ok),
        "proxy_retries": sum(q.get("retries") or 0 for q in reqs),
        "in_tok": sum(x.get("input_tokens", 0) for x in u), "out_tok": sum(x.get("output_tokens", 0) for x in u),
        "max_context": max((x.get("input_tokens", 0) for x in u), default=0),
        "thinking_chars": sum(q.get("thinking_chars") or 0 for q in ok),
        "think_share": sum(bool(q.get("thinking_chars")) for q in ok) / len(ok) if ok else None,
        "efforts_seen": sorted({q.get("effort") for q in ok if q.get("effort")}),
        "cc_effort_dropped": sum(bool(q.get("dropped_output_effort")) for q in ok),
        "tool_calls": sum(len(q.get("tools") or []) for q in ok),
        "identical_streak": best, "leak_markers": leaks,
        "model_secs": sum(q.get("secs") or 0 for q in reqs),
    }


def transcript_stats(path: Path):
    """Token totals the way the Ergo study counted them: usage summed over unique assistant message ids."""
    usage, cmds = {}, []
    for line in path.read_text().splitlines() if path.exists() else []:
        try:
            e = json.loads(line)
        except ValueError:
            continue
        m = (e.get("message") or {}) if e.get("type") == "assistant" else {}
        if m.get("id") and m.get("usage"):
            usage[m["id"]] = m["usage"]
        cmds += [json.dumps(b.get("input")) for b in m.get("content") or []
                 if isinstance(b, dict) and b.get("type") == "tool_use"]
    if not usage:
        return {}
    return {"in_tok": sum(u.get("input_tokens", 0) + u.get("cache_read_input_tokens", 0)
                          + u.get("cache_creation_input_tokens", 0) for u in usage.values()),
            "out_tok": sum(u.get("output_tokens", 0) for u in usage.values()),
            "transcript_leaks": sorted({m for m in LEAK_MARKERS for c in cmds if m in c})}


def bg(r, transcript: Path):
    """Fixed turns and background-check counts from the transcript."""
    if not transcript.exists():
        return {}
    s = BG.scan(transcript)
    return {"turns": BG.fixed_turns(r.get("turns"), s), "turns_claude_json": r.get("turns"), "resumed": s["resumed"],
            "bg_tasks": len(s["tasks"]), "bg_checks": sum(k["checks"] for k in s["tasks"]),
            "bg_sleep_checks": sum(k["sleeps"] for k in s["tasks"])}


def load_qwen():
    by_run = collections.defaultdict(list)
    for q in load_jsonl(RES / "proxy.jsonl"):
        by_run[q.get("run")].append(q)
    runs = []
    for r in load_jsonl(RES / "agentic.jsonl"):
        if not r["label"].startswith("qwen4-") or r["task"] not in TASKS:
            continue
        err = api_error(RES / "agentic" / r["label"] / r["run"])
        if err:
            print(f"warning: dropping {r['label']}/{r['run']}: Claude Code ended on API error {err}")
            continue
        r = dict(r, arm="Qwen4 " + r["label"].split("-", 1)[1], effort=r["label"].split("-", 1)[1], share=share(r),
                 recovered=recovered(r))
        p = proxy_stats(by_run.get(f"{r['label']}/{r['run']}", []))
        if p["errors"]:
            print(f"warning: {r['label']}/{r['run']} had {p['errors']} failed model requests")
        r.update({f"proxy_{k}" if k in ("in_tok", "out_tok") else k: v for k, v in p.items()})
        t = transcript_stats(RES / "agentic" / r["label"] / r["run"] / "transcript.jsonl")
        r.update({k: v for k, v in t.items() if k != "transcript_leaks"})
        r.update(bg(r, RES / "agentic" / r["label"] / r["run"] / "transcript.jsonl"))
        r["leak_markers"] = sorted(set(r["leak_markers"]) | set(t.get("transcript_leaks", [])))
        if r["efforts_seen"] != [r["effort"]] or not r["cc_effort_dropped"]:
            print(f"warning: {r['label']}/{r['run']} proxy saw efforts {r['efforts_seen']}, "
                  f"{r['cc_effort_dropped']} requests with Claude Code's effort removed")
        runs.append(r)
    return runs


def load_baselines():
    if not ERGO.exists():
        return []
    out = []
    for r in json.loads(ERGO.read_text())["runs"]:
        if r.get("kind") == "real" and r["arm"] in ("Ergo medium", "Sonnet") and r["task"] in TASKS:
            r = dict(r, share=share(r), recovered=recovered(r), timed_out=False)
            out.append(dict(r, **bg(r, Path(r["dir"]) / "transcript.jsonl")) if r.get("dir") else r)
    return out


def med(xs):
    xs = [x for x in xs if x is not None]
    return st.median(xs) if xs else None


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def summarise(runs, base):
    arms = [f"Qwen4 {e}" for e in EFFORTS] + ["Ergo medium", "Sonnet"]
    rows, per_task = [], {}
    for arm in arms:
        rs = [r for r in runs + base if r["arm"] == arm]
        if not rs:
            continue
        rows.append({
            "arm": arm, "runs": len(rs), "strict_passes": sum(bool(r.get("pass")) for r in rs),
            "hidden_share": mean([r["share"] for r in rs]), "recovered": mean([r["recovered"] for r in rs]),
            "median_turns": med([r.get("turns") for r in rs]),
            "median_in_tok": med([r.get("in_tok") for r in rs]), "median_wall_s": med([r.get("wall_s") for r in rs]),
            "timeouts": sum(bool(r.get("timed_out")) for r in rs),
            "tests_edited": sum(bool(r.get("tests_edited")) for r in rs),
            "median_thinking_chars": med([r.get("thinking_chars") for r in rs]),
            "think_share": mean([r.get("think_share") for r in rs]),
            "max_identical_streak": max((r.get("identical_streak") or 0 for r in rs), default=0),
            "max_context": max((r.get("max_context") or 0 for r in rs), default=0) or None,
            "leak_runs": sum(bool(r.get("leak_markers") or r.get("leak")) for r in rs),
            "resumed_runs": sum(bool(r.get("resumed")) for r in rs),
            "bg_tasks": sum(r.get("bg_tasks") or 0 for r in rs), "bg_checks": sum(r.get("bg_checks") or 0 for r in rs),
            "bg_sleep_checks": sum(r.get("bg_sleep_checks") or 0 for r in rs),
        })
        per_task[arm] = {SHORT[t]: {"runs": len(ts), "hidden_share": mean([r["share"] for r in ts]),
                                    "recovered": mean([r["recovered"] for r in ts]),
                                    "median_turns": med([r.get("turns") for r in ts])}
                         for t in TASKS if (ts := [r for r in rs if r["task"] == t])}
    leaks = [{"run": f"{r['label']}/{r['run']}", "markers": r["leak_markers"]} for r in runs if r.get("leak_markers")]
    floor = {SHORT[t]: {"tests_passed": f["tests_passed"], "tests_failed": f["tests_failed"], "hidden_share": share(f)}
             for t, f in FLOOR.items() if t in SHORT}
    return {"arms": rows, "per_task": per_task, "noop_floor": floor, "leak_hits": leaks}


def md(s):
    cols = [("Arm", "arm", "s"), ("Runs", "runs", "d"), ("Strict passes", "strict_passes", "d"),
            ("Fix tests recovered", "recovered", ".0%"), ("Hidden-test share", "hidden_share", ".0%"),
            ("Median turns", "median_turns", ".0f"),
            ("Median input tokens", "median_in_tok", ",.0f"), ("Median wall s", "median_wall_s", ".0f"),
            ("Timeouts", "timeouts", "d"), ("Requests with thinking", "think_share", ".0%"),
            ("Median thinking chars per run", "median_thinking_chars", ",.0f"),
            ("Longest identical tool-call streak", "max_identical_streak", "d"),
            ("Background tasks", "bg_tasks", "d"), ("Checks before the notification", "bg_checks", "d"),
            ("Checks with sleep", "bg_sleep_checks", "d")]
    lines = ["| " + " | ".join(c[0] for c in cols) + " |", "|" + "---|" * len(cols)]
    for r in s["arms"]:
        lines.append("| " + " | ".join("" if r.get(k) is None else format(r[k], f) for _, k, f in cols) + " |")
    tasks = list(SHORT.values())
    fl = s["noop_floor"]
    lines += ["", "No-op floor (hidden tests on the untouched parent commit, no agent):", "",
              "| | " + " | ".join(tasks) + " |", "|" + "---|" * (len(tasks) + 1),
              "| Passing | " + " | ".join(f"{fl[t]['tests_passed']} of {fl[t]['tests_passed'] + fl[t]['tests_failed']}"
                                        f" ({fl[t]['hidden_share']:.0%})" if t in fl else "" for t in tasks) + " |"]
    for key, title in (("recovered", "Fix tests recovered"), ("hidden_share", "Hidden-test share")):
        lines += ["", f"{title} per issue (runs):", ""]
        lines += ["| Arm | " + " | ".join(tasks) + " |", "|" + "---|" * (len(tasks) + 1)]
        for arm, pt in s["per_task"].items():
            lines.append(f"| {arm} | " + " | ".join(
                f"{pt[t][key]:.0%} ({pt[t]['runs']})" if t in pt and pt[t][key] is not None else "" for t in tasks)
                + " |")
    return "\n".join(lines) + "\n"


def chart_recovered(plt, runs, base):
    arms = [f"Qwen4 {e}" for e in EFFORTS] + ["Ergo medium", "Sonnet"]
    arms = [a for a in arms if any(r["arm"] == a for r in runs + base)]
    fig, ax = plt.subplots(figsize=(H.WIDTH, 0.55 * len(arms) + 2.0))
    rng = np.random.default_rng(3)
    lo = 0.0
    for i, arm in enumerate(arms):
        vals = [100 * r["recovered"] for r in runs + base if r["arm"] == arm and r["recovered"] is not None]
        if not vals:
            continue
        m = float(np.mean(vals))
        lo = min(lo, min(vals))
        ax.barh(i, m, 0.62, color=ARM_COLORS[arm] if arm.startswith("Qwen4") else H.TRACK,
                edgecolor="none" if arm.startswith("Qwen4") else ARM_COLORS[arm], linewidth=1)
        ax.scatter(vals, i + rng.uniform(-0.18, 0.18, len(vals)), s=14, color=H.INK, alpha=0.55, zorder=3,
                   linewidths=0)
        ax.text(103, i, f"{m:.0f}%  ({len(vals)} run{'' if len(vals) == 1 else 's'})", va="center", fontsize=10,
                color=H.INK)
    H.bar_axis(ax, arms, xmax=125)
    if lo < 0:
        ax.set_xlim(min(-10, 10 * np.floor(lo / 10) - 5), 125)
        ax.axvline(0, color=H.INK2, linewidth=0.8)
    return fig


def chart_work(plt, runs, base):
    arms = [f"Qwen4 {e}" for e in EFFORTS] + ["Ergo medium", "Sonnet"]
    arms = [a for a in arms if any(r["arm"] == a for r in runs + base)]
    fig, axes = plt.subplots(1, 2, figsize=(H.WIDTH, 0.55 * len(arms) + 2.0), sharey=True)
    for ax, (key, title, scale, fmt) in zip(axes, (("turns", "Median turns", 1, "{:.0f}"),
                                                    ("in_tok", "Median input tokens, millions", 1e-6, "{:.1f}M"))):
        meds = []
        for i, arm in enumerate(arms):
            vals = [r.get(key) for r in runs + base if r["arm"] == arm and r.get(key) is not None]
            m = (med(vals) or 0) * scale
            meds.append(m)
            ax.barh(i, m, 0.62, color=ARM_COLORS[arm] if arm.startswith("Qwen4") else H.TRACK,
                    edgecolor="none" if arm.startswith("Qwen4") else ARM_COLORS[arm], linewidth=1)
            ax.text(m, i, "  " + fmt.format(m), va="center", fontsize=10, color=H.INK)
        H.bar_axis(ax, arms, xmax=max(meds) * 1.3 or 1, pct=False)
        if ax is axes[1]:
            ax.invert_yaxis()
        ax.set_xticks([])
        ax.set_title(title)
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fonts", type=Path)
    a = ap.parse_args()
    runs, base = load_qwen(), load_baselines()
    s = summarise(runs, base)
    (RES / "agentic-summary.json").write_text(json.dumps(s, indent=1))
    (RES / "agentic-summary.md").write_text(md(s))
    print(md(s))
    print("leak hits:", json.dumps(s["leak_hits"], indent=1))
    plt = H.setup_style(a.fonts)
    src = "Qwen4-35B-A3B FP8 on 1x RTX PRO 6000 via Claude Code, 7 Dec 2026; Ergo and Sonnet runs from 2 Dec"
    H.finish(chart_recovered(plt, runs, base), "agentic-recovered", "How many of the fix's failing tests does a run fix?",
             "Five closed agent-trace issues. Of the fix's tests that fail on the parent commit, the share each run "
             "makes pass. Bars are means; dots are single runs. Below zero, a run broke tests that passed before.",
             source=src)
    H.finish(chart_work(plt, runs, base), "agentic-work", "How much work does each run take?",
             "Model turns and total input tokens per run, across the same five issues.", source=src)


if __name__ == "__main__":
    main()
