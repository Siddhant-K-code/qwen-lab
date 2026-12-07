#!/usr/bin/env python3
"""Copy the Claude Code transcript into runs that timed out.

run_task.sh finds the transcript by the session ID in claude.json, which is empty when `timeout` kills Claude Code.
The agent-strace hooks still name the session in traces/, so look it up by that ID instead. Only finished runs (rows
in results/agentic.jsonl) are touched, so a run still in progress never gets a partial copy. Idempotent.

  python3 agentic/recover_transcripts.py
"""
import json
import shutil
from pathlib import Path

RES = Path(__file__).resolve().parent.parent / "results"
PROJECTS = Path.home() / ".claude" / "projects"

for r in map(json.loads, (RES / "agentic.jsonl").read_text().splitlines()):
    run = RES / "agentic" / r["label"] / r["run"]
    if r.get("session_id") or (run / "transcript.jsonl").exists() or not (run / "traces").is_dir():
        continue
    found = [f for sid in (p.name for p in (run / "traces").iterdir()) for f in PROJECTS.glob(f"*/{sid}*.jsonl")]
    if len(found) == 1:
        shutil.copy(found[0], run / "transcript.jsonl")
        print(f"recovered {r['label']}/{r['run']} <- {found[0].name}")
    else:
        print(f"no unique transcript for {r['label']}/{r['run']}: {len(found)} matches")
