#!/usr/bin/env python3
"""ART GRPO entrypoint scaffold for telecom_support.

This file intentionally separates the reward calculation from the final ART
harness wiring. Use it now to validate shaped reward semantics; wire ART after
the RULER example notebook is selected for this repo.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from envs.telecom_support.evaluator import evaluate_trajectory, load_tasks


def _require_art() -> None:
    if importlib.util.find_spec("art") is None:
        raise SystemExit(
            "Missing ART dependency. Create env C first:\n"
            "python -m venv .venv-art && source .venv-art/bin/activate\n"
            "pip install openpipe-art pyyaml"
        )


def shaped_reward(task: dict, trajectory: dict) -> float:
    """Compute the hand-shaped reward from project docs."""
    result = evaluate_trajectory(task, trajectory)
    task_success = 1.0 if result["success"] else 0.0
    tool_call_valid = 1.0 if result["invalid_tool_calls"] == 0 else 0.0
    policy_followed = 1.0 if not result["policy_violations"] else 0.0
    reward = (
        1.0 * task_success
        + 0.2 * tool_call_valid
        + 0.3 * policy_followed
        - 0.1 * result["invalid_tool_calls"]
        - 0.03 * result["turns"]
        - 0.2 * len(result["policy_violations"])
        - 0.1 * result["hallucinations"]
    )
    return round(reward, 4)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["ruler", "shaped"], default="shaped")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--trajectory", type=Path, default=ROOT / "logs" / "trajectories" / "baseline_scripted.jsonl")
    args = parser.parse_args()

    if args.mode == "ruler":
        _require_art()
        raise SystemExit("RULER GRPO wiring needs the selected ART notebook/template before a real run.")

    if not args.trajectory.exists():
        raise SystemExit("Missing trajectory file. Run python runners/run_baseline.py --split test first.")
    tasks = {task["task_id"]: task for task in load_tasks(split=None)}
    rewards = []
    with args.trajectory.open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                trajectory = json.loads(line)
                task_id = trajectory["task_id"]
                if task_id not in tasks:
                    raise SystemExit(
                        f"Trajectory task_id {task_id!r} is not in current tasks.json. "
                        "Regenerate trajectories with runners/run_baseline.py."
                    )
                rewards.append({"task_id": task_id, "reward": shaped_reward(tasks[task_id], trajectory)})
    print(json.dumps(rewards[:10], indent=2, ensure_ascii=False))
    print(f"computed shaped rewards: {len(rewards)}")
    if not args.dry_run:
        _require_art()
        raise SystemExit("Real GRPO run is intentionally gated; confirm before launching long training.")


if __name__ == "__main__":
    main()
