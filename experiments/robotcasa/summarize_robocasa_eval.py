#!/usr/bin/env python3
"""Aggregate per-task eval_results.json files from a Robocasa batch eval log tree.

Each simulation run writes ``eval_results.json`` (see simulation_env.write_eval_results_json).
This script produces a ``summary.json`` in the same style as Robotwin benchmarks:
``per_task`` entries plus ``overall`` mean success rate across tasks.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List


def load_task_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def summarize(log_dir: Path) -> Dict[str, Any]:
    files = sorted(log_dir.rglob("eval_results.json"))
    per_task: List[Dict[str, Any]] = []
    for p in files:
        data = load_task_json(p)
        task_name = data.get("task_name", "")
        per_task.append(
            {
                "task_name": task_name,
                "success_rate": float(data.get("success_rate", 0.0)),
                "n_episodes": int(data.get("n_episodes", 0)),
                "n_successes": int(data.get("n_successes", 0)),
            }
        )

    n_tasks = len(per_task)
    if n_tasks == 0:
        mean_sr = 0.0
    else:
        mean_sr = sum(t["success_rate"] for t in per_task) / n_tasks

    return {
        "per_task": per_task,
        "overall": {
            "mean_success_rate": mean_sr,
            "n_tasks": n_tasks,
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "log_dir",
        type=str,
        help="Batch eval root (e.g. CKPT.log/eval_YYYYMMDD_HHMMSS)",
    )
    ap.add_argument(
        "-o",
        "--out",
        type=str,
        default=None,
        help="Output JSON path (default: <log_dir>/summary.json)",
    )
    args = ap.parse_args()
    log_dir = Path(args.log_dir).resolve()
    if not log_dir.is_dir():
        print(f"error: not a directory: {log_dir}", file=sys.stderr)
        return 1

    out_path = Path(args.out) if args.out else log_dir / "summary.json"
    summary = summarize(log_dir)

    n_found = len(summary["per_task"])
    if n_found == 0:
        print(f"warning: no eval_results.json under {log_dir}", file=sys.stderr)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Wrote {out_path} ({n_found} tasks)")
    o = summary["overall"]
    print(f"mean_success_rate={o['mean_success_rate']:.4f} n_tasks={o['n_tasks']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
