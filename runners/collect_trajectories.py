#!/usr/bin/env python3
"""Collect local scripted trajectories into SFT JSONL format."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from envs.telecom_support.evaluator import load_tasks
from runners.run_baseline import scripted_trajectory


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["train", "test", "all"], default="train")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "sft_trajectories.jsonl")
    args = parser.parse_args()

    split = None if args.split == "all" else args.split
    tasks = load_tasks(split=split)
    if args.limit is not None:
        tasks = tasks[: args.limit]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as file:
        for task in tasks:
            trajectory = scripted_trajectory(task)
            record = {
                "task_id": task["task_id"],
                "category": task["category"],
                "messages": trajectory["messages"],
            }
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"wrote SFT trajectories: {args.output}")
    print(f"num_records: {len(tasks)}")


if __name__ == "__main__":
    main()
