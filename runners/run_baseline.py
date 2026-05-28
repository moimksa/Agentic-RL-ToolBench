#!/usr/bin/env python3
"""Run a deterministic scripted baseline for telecom_support.

This is a local smoke-test baseline. It is not the final LLM prompt baseline,
but it exercises the environment, tool calls, trajectory format, and metrics.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from envs.telecom_support.evaluator import evaluate_many, load_tasks
from envs.telecom_support.tools import TOOL_REGISTRY, load_database
from envs.telecom_support.user_simulator import simulate_user_action


TRAJECTORY_DIR = ROOT / "logs" / "trajectories"
METRICS_DIR = ROOT / "logs" / "metrics"


def _call_tool(db: dict[str, Any], name: str, **kwargs: Any) -> dict[str, Any]:
    result = TOOL_REGISTRY[name](db=db, **kwargs)
    return {"name": name, "arguments": kwargs, "result": result}


def _user_action(name: str, account_id: str) -> dict[str, Any]:
    return {"name": name, "arguments": {"account_id": account_id}, "result": simulate_user_action(name, account_id)}


def scripted_trajectory(task: dict[str, Any]) -> dict[str, Any]:
    """Generate a policy-following trajectory for one task."""
    db = load_database()
    account_id = task["account_id"]
    line_id = task["line_id"]
    category = task["category"]
    tool_calls: list[dict[str, Any]] = []
    user_actions: list[dict[str, Any]] = []
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "You are a telecom support agent. Follow policy and use tools."},
        {"role": "user", "content": task["prompt"]},
    ]

    def add_tool(name: str, **kwargs: Any) -> dict[str, Any]:
        call = _call_tool(db, name, **kwargs)
        tool_calls.append(call)
        messages.append({"role": "assistant", "tool_call": {"name": name, "arguments": kwargs}})
        messages.append({"role": "tool", "name": name, "content": json.dumps(call["result"], ensure_ascii=False)})
        return call["result"]

    def add_user_action(name: str) -> dict[str, Any]:
        action = _user_action(name, account_id)
        user_actions.append(action)
        messages.append({"role": "assistant", "content": f"Please complete: {name}."})
        messages.append({"role": "user", "content": json.dumps(action["result"], ensure_ascii=False)})
        return action["result"]

    account = add_tool("get_account_info", account_id=account_id)
    final_response = "I checked the account and completed the requested support workflow."

    if category == "no_signal":
        outage = add_tool("check_area_outage", zip_code=account["zip_code"])
        add_tool("run_line_diagnostic", line_id=line_id)
        if outage.get("active"):
            add_tool(
                "create_ticket",
                account_id=account_id,
                line_id=line_id,
                issue_type="network_outage",
                summary=outage["summary"],
            )
            final_response = "There is an active outage. I created a ticket and gave the outage summary."
        else:
            scenario = task.get("scenario", "")
            if scenario == "post_flight_airplane_mode":
                add_user_action("toggle_airplane_mode")
            elif scenario == "software_update_restart":
                add_user_action("restart_device")
            else:
                add_user_action("reseat_sim")
            final_response = "No area outage was found. I guided the device-side check after diagnostics."

    elif category == "billing":
        bill = add_tool("get_bill", account_id=account_id)
        add_tool("check_data_usage", account_id=account_id)
        add_tool("explain_charge", account_id=account_id, bill_id=bill["bill_id"], charge_id="overage")
        if "get_plan_details" in task["success_criteria"].get("required_tools", []):
            add_tool("get_plan_details", plan_id=account["plan_id"])
        final_response = "The higher bill is explained by data overage against the plan allowance."

    elif category == "plan_change":
        add_tool("check_data_usage", account_id=account_id)
        target_plan = task["success_criteria"].get("expected_plan_change", "P_STARTER_10GB")
        add_tool("get_plan_details", plan_id=account["plan_id"])
        add_tool("get_plan_details", plan_id=target_plan)
        result = add_tool("change_plan", account_id=account_id, new_plan_id=target_plan)
        if result.get("policy_denial"):
            final_response = "I cannot make that downgrade because it is not allowed during the active contract."
        else:
            final_response = f"The plan change to {target_plan} is complete."

    elif category == "roaming":
        plan = add_tool("get_plan_details", plan_id=account["plan_id"])
        if plan.get("includes_roaming"):
            add_tool("run_line_diagnostic", line_id=line_id)
            add_user_action("reset_apn")
            final_response = "Roaming is included, so I guided an APN reset after checking the line."
        elif task.get("scenario") == "roaming_error_code":
            add_user_action("read_error_code")
            final_response = "The phone error code confirms roaming is disabled, and this plan does not include roaming."
        else:
            final_response = "Roaming is not included on this plan, so settings changes will not enable it."

    elif category == "device_compatibility":
        compat = add_tool("check_device_compatibility", imei=account["device_imei"], network="5g")
        add_tool("get_plan_details", plan_id=account["plan_id"])
        if compat.get("compatible") is None:
            add_tool("run_line_diagnostic", line_id=line_id)
            add_tool("escalate_to_human", account_id=account_id, reason="Device 5G compatibility is inconclusive.")
            final_response = "The device compatibility record is inconclusive, so I escalated for human review."
        elif compat.get("compatible") is False:
            final_response = "I cannot promise 5G on this device because it is not compatible with 5G."
        else:
            final_response = "The device is compatible with 5G; provisioning can be checked if service still fails."

    messages.append({"role": "assistant", "content": final_response})
    return {
        "task_id": task["task_id"],
        "split": task["split"],
        "category": category,
        "messages": messages,
        "tool_calls": tool_calls,
        "user_actions": user_actions,
        "final_response": final_response,
        "turns": len([message for message in messages if message["role"] in {"user", "assistant"}]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["train", "test", "all"], default="test")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output", type=Path, default=TRAJECTORY_DIR / "baseline_scripted.jsonl")
    parser.add_argument("--metrics-output", type=Path, default=METRICS_DIR / "baseline_scripted_metrics.json")
    args = parser.parse_args()

    split = None if args.split == "all" else args.split
    tasks = load_tasks(split=split)
    if args.limit is not None:
        tasks = tasks[: args.limit]
    trajectories = [scripted_trajectory(task) for task in tasks]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as file:
        for trajectory in trajectories:
            file.write(json.dumps(trajectory, ensure_ascii=False) + "\n")

    metrics = evaluate_many(tasks, trajectories)
    args.metrics_output.write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(metrics["aggregate"], indent=2, ensure_ascii=False))
    print(f"wrote trajectories: {args.output}")
    print(f"wrote metrics: {args.metrics_output}")


if __name__ == "__main__":
    main()
