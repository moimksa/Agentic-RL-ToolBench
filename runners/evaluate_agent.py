#!/usr/bin/env python3
"""Evaluate telecom_support trajectories."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from envs.telecom_support.evaluator import evaluate_many, load_tasks


def read_jsonl(path: Path) -> list[dict]:
    """Read JSONL records from disk."""
    records = []
    with path.open(encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trajectories", type=Path, default=ROOT / "logs" / "trajectories" / "baseline_scripted.jsonl")
    parser.add_argument("--split", choices=["train", "test", "all"], default="test")
    parser.add_argument("--output", type=Path, default=ROOT / "logs" / "metrics" / "evaluation_metrics.json")
    args = parser.parse_args()

    split = None if args.split == "all" else args.split
    tasks = load_tasks(split=split)
    trajectories = read_jsonl(args.trajectories)
    metrics = evaluate_many(tasks, trajectories)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(metrics["aggregate"], indent=2, ensure_ascii=False))
    print(f"wrote metrics: {args.output}")


if __name__ == "__main__":
    main()
