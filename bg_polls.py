#!/usr/bin/env python3
"""How often each model checks a background command before Claude Code says it has finished.

Claude Code moves a Bash command to the background when the model asks for it or when it runs past its timeout,
and tells the model: "You will be notified when it completes ... To check interim output, use Read on that file
path." The notification arrives later as a <task-notification> message. A check is any tool call that names the
task's output file or ID after the task starts and before the notification is delivered (transcript order).
Experiment B measured the same habit on a synthetic conversation; this measures it in real Claude Code sessions,
for Qwen4 (this study) and for Ergo and Sonnet (the 2 Dec Ergo study), on the same five issues.

It also fixes the turn count of resumed runs. When a notification arrives after the model has ended its turn, Claude
Code starts a new segment, and claude.json's num_turns covers only the last one. fixed_turns() recounts those runs
from the transcript as tool-result messages plus prompts, which reproduces num_turns exactly on every run that was
neither resumed nor stopped at --max-turns.

  python3 bg_polls.py            # writes results/bg-polls.json and prints a table
"""
import collections
import json
import re
import statistics as st
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
ERGO = HERE.parent / "ergo-mi350x-dec02-2026"
TASKS = ("real-149-hooks-pending-call-ids", "real-564-import-usage-cost-otlp", "real-566-import-refuse-non-claude",
         "real-576-hook-result-json", "real-578-import-tool-pairing")
START = re.compile(r"(?:moved to the background \(ID: |running in background with ID: )(\w+)\)?\.?\s*"
                   r"Output is being written to: (\S+?\.output)")
NOTE = re.compile(r"<task-notification>\s*<task-id>(\w+)</task-id>")
SLEEP = re.compile(r"\bsleep\s+\d")


def texts(content):
    if isinstance(content, str):
        yield content
    elif isinstance(content, list):
        for c in content:
            if isinstance(c, dict):
                if c.get("type") == "text":
                    yield c.get("text") or ""
                elif c.get("type") == "tool_result":
                    yield from texts(c.get("content"))


def scan(path: Path):
    """Background tasks in one transcript, with the checks the model made on each before its notification."""
    tasks = {}          # id -> {"file", "checks", "sleeps", "notified"}
    tool_results = prompts = resumed = 0
    for line in path.read_text().splitlines():
        try:
            e = json.loads(line)
        except ValueError:
            continue
        t = e.get("type")
        if t == "assistant":
            m = e.get("message") or {}
            for b in m.get("content") or []:
                if not (isinstance(b, dict) and b.get("type") == "tool_use"):
                    continue
                inp = json.dumps(b.get("input"))
                for tid, k in tasks.items():
                    if not k["notified"] and (tid in inp or k["file"].rsplit("/", 1)[-1] in inp):
                        k["checks"] += 1
                        k["sleeps"] += bool(SLEEP.search(inp))
        elif t == "user":
            c = (e.get("message") or {}).get("content")
            if not e.get("isSidechain"):
                if isinstance(c, list) and any(isinstance(x, dict) and x.get("type") == "tool_result" for x in c):
                    tool_results += 1
                else:
                    prompts += 1
                    resumed += any(NOTE.search(x) for x in texts(c))
            for s in texts((e.get("message") or {}).get("content")):
                for tid, f in START.findall(s):
                    tasks.setdefault(tid, {"file": f, "checks": 0, "sleeps": 0, "notified": False})
                for tid in NOTE.findall(s):
                    if tid in tasks:
                        tasks[tid]["notified"] = True
        elif t == "queue-operation" and e.get("operation") == "remove":
            for tid in NOTE.findall(e.get("content") or ""):
                if tid in tasks:
                    tasks[tid]["notified"] = True
    return {"tool_results": tool_results, "prompts": prompts, "resumed": resumed,
            "tasks": [dict(k, id=i) for i, k in tasks.items()]}


def fixed_turns(claude_turns, s):
    """claude.json's num_turns, recounted from the transcript when a notification resumed the run."""
    return s["tool_results"] + s["prompts"] if s["resumed"] else claude_turns


def runs():
    for r in map(json.loads, (RES / "agentic.jsonl").read_text().splitlines()):
        d = RES / "agentic" / r["label"] / r["run"]
        if r["label"].startswith("qwen4-") and r["task"] in TASKS and (d / "transcript.jsonl").exists():
            yield "Qwen4 " + r["label"].split("-", 1)[1], r, d / "transcript.jsonl"
    summary = ERGO / "results" / "summary.json"
    if summary.exists():
        for r in json.loads(summary.read_text())["runs"]:
            if r.get("kind") == "real" and r["arm"] in ("Ergo medium", "Sonnet") and r["task"] in TASKS:
                p = ERGO / r["dir"] / "transcript.jsonl" if r.get("dir") else None
                if p and p.exists():
                    yield r["arm"], r, p


def main():
    out, by_arm = [], collections.defaultdict(list)
    for arm, r, path in runs():
        s = scan(path)
        row = {"arm": arm, "task": r["task"], "run": r["run"] if "run" in r else r.get("dir"),
               "turns_claude_json": r.get("turns"), "turns": fixed_turns(r.get("turns"), s), "resumed": s["resumed"],
               "bg_tasks": len(s["tasks"]), "checks": sum(k["checks"] for k in s["tasks"]),
               "sleep_checks": sum(k["sleeps"] for k in s["tasks"]), "tasks": s["tasks"]}
        out.append(row)
        by_arm[arm].append(row)
    summary = {}
    for arm, rs in by_arm.items():
        tasks = [k for x in rs for k in x["tasks"]]
        summary[arm] = {
            "runs": len(rs), "runs_with_bg": sum(x["bg_tasks"] > 0 for x in rs), "bg_tasks": len(tasks),
            "checks": sum(k["checks"] for k in tasks), "sleep_checks": sum(k["sleeps"] for k in tasks),
            "checks_per_task": sum(k["checks"] for k in tasks) / len(tasks) if tasks else None,
            "tasks_checked": sum(k["checks"] > 0 for k in tasks),
            "resumed_runs": sum(x["resumed"] > 0 for x in rs),
            "median_turns": st.median([x["turns"] for x in rs if x["turns"] is not None]),
        }
    (RES / "bg-polls.json").write_text(json.dumps({"summary": summary, "runs": out}, indent=1) + "\n")
    print(f"{'arm':14} {'runs':>4} {'w/bg':>4} {'tasks':>5} {'checks':>6} {'sleep':>5} {'per task':>8} "
          f"{'checked':>7} {'resumed':>7} {'med turns':>9}")
    for arm in sorted(summary):
        s = summary[arm]
        pt = f"{s['checks_per_task']:.1f}" if s["checks_per_task"] is not None else "-"
        print(f"{arm:14} {s['runs']:>4} {s['runs_with_bg']:>4} {s['bg_tasks']:>5} {s['checks']:>6} "
              f"{s['sleep_checks']:>5} {pt:>8} {s['tasks_checked']:>7} {s['resumed_runs']:>7} "
              f"{s['median_turns']:>9}")


if __name__ == "__main__":
    main()
