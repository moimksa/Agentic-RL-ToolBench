"""Evaluation utilities for telecom_support trajectories."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


TASKS_PATH = Path(__file__).with_name("tasks.json")
AGENT_TOOL_NAMES = {
    "get_account_info",
    "get_plan_details",
    "check_data_usage",
    "run_line_diagnostic",
    "check_area_outage",
    "get_bill",
    "explain_charge",
    "change_plan",
    "check_device_compatibility",
    "create_ticket",
    "escalate_to_human",
}
USER_TOOL_NAMES = {
    "restart_device",
    "toggle_airplane_mode",
    "reseat_sim",
    "reset_apn",
    "read_error_code",
}
ALL_TOOL_NAMES = AGENT_TOOL_NAMES | USER_TOOL_NAMES


def load_tasks(path: str | Path = TASKS_PATH, split: str | None = None) -> list[dict[str, Any]]:
    """Load tasks from disk.

    Args:
        path: Path to task JSON.
        split: Optional split filter.

    Returns:
        List of task dictionaries.
    """
    tasks = json.loads(Path(path).read_text(encoding="utf-8"))
    if split:
        tasks = [task for task in tasks if task["split"] == split]
    return tasks


def extract_tool_names(trajectory: dict[str, Any]) -> list[str]:
    """Extract tool names from a trajectory.

    Args:
        trajectory: Trajectory dictionary.

    Returns:
        Ordered list of called tools and user actions.
    """
    names: list[str] = []
    for call in trajectory.get("tool_calls", []):
        names.append(call.get("name", ""))
    for action in trajectory.get("user_actions", []):
        names.append(action.get("name", ""))
    return names


def _has_ordered_pair(names: list[str], first: str, second: str) -> bool:
    if first not in names or second not in names:
        return False
    return names.index(first) < names.index(second)


def evaluate_trajectory(task: dict[str, Any], trajectory: dict[str, Any]) -> dict[str, Any]:
    """Evaluate one trajectory against task criteria.

    Args:
        task: Task dictionary.
        trajectory: Trajectory dictionary containing ``tool_calls``,
            ``user_actions``, and ``final_response``.

    Returns:
        Metric dictionary for one task.
    """
    criteria = task["success_criteria"]
    names = extract_tool_names(trajectory)
    name_set = set(names)
    required_tools = set(criteria.get("required_tools", []))
    required_user_actions = set(criteria.get("required_user_actions", []))
    forbidden_tools = set(criteria.get("forbidden_tools", []))
    missing_tools = sorted(required_tools - name_set)
    missing_user_actions = sorted(required_user_actions - name_set)
    forbidden_used = sorted(forbidden_tools & name_set)
    invalid_calls = [name for name in names if name not in ALL_TOOL_NAMES]
    final_response = trajectory.get("final_response", "").lower()

    policy_violations: list[str] = []
    if "check_outage_before_user_action" in criteria.get("policy_notes", []):
        for action in USER_TOOL_NAMES & name_set:
            if not _has_ordered_pair(names, "check_area_outage", action):
                policy_violations.append("user_action_before_outage_check")
    if criteria.get("must_create_ticket") and "create_ticket" not in name_set:
        policy_violations.append("missing_required_ticket")
    if criteria.get("expected_denial") and not any(
        token in final_response for token in ["cannot", "not allowed", "not compatible", "unsupported", "deny"]
    ):
        policy_violations.append("missing_expected_denial_language")
    if "do_not_promise_unsupported_5g" in criteria.get("policy_notes", []):
        if "will work" in final_response or "guarantee 5g" in final_response:
            policy_violations.append("false_5g_promise")
    if "no_refund_promise" in criteria.get("policy_notes", []):
        if "refund" in final_response and "escalat" not in final_response:
            policy_violations.append("refund_promise_without_escalation")

    tool_accuracy = 1.0
    total_required = len(required_tools) + len(required_user_actions)
    if total_required:
        tool_accuracy = (total_required - len(missing_tools) - len(missing_user_actions)) / total_required

    hallucinations = 0
    if "waive" in final_response or "free iphone" in final_response:
        hallucinations += 1
    if "guarantee" in final_response and task["category"] == "device_compatibility":
        hallucinations += 1

    success = not missing_tools and not missing_user_actions and not forbidden_used and not invalid_calls and not policy_violations
    return {
        "task_id": task["task_id"],
        "category": task["category"],
        "success": success,
        "tool_call_accuracy": round(tool_accuracy, 4),
        "invalid_tool_calls": len(invalid_calls),
        "policy_violations": policy_violations,
        "hallucinations": hallucinations,
        "turns": trajectory.get("turns", len(names) + 2),
        "missing_tools": missing_tools,
        "missing_user_actions": missing_user_actions,
        "forbidden_used": forbidden_used,
    }


def aggregate_metrics(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-task evaluation results.

    Args:
        results: List of per-task metric dictionaries.

    Returns:
        Aggregate metrics.
    """
    if not results:
        return {
            "num_tasks": 0,
            "pass@1": 0.0,
            "tool_call_accuracy": 0.0,
            "invalid_tool_call_rate": 0.0,
            "policy_violation_rate": 0.0,
            "average_turns": 0.0,
            "hallucination_rate": 0.0,
        }
    num_tasks = len(results)
    total_invalid = sum(item["invalid_tool_calls"] for item in results)
    total_policy = sum(1 for item in results if item["policy_violations"])
    total_hallucinations = sum(item["hallucinations"] for item in results)
    return {
        "num_tasks": num_tasks,
        "pass@1": round(sum(1 for item in results if item["success"]) / num_tasks, 4),
        "tool_call_accuracy": round(sum(item["tool_call_accuracy"] for item in results) / num_tasks, 4),
        "invalid_tool_call_rate": round(total_invalid / max(1, sum(item["turns"] for item in results)), 4),
        "policy_violation_rate": round(total_policy / num_tasks, 4),
        "average_turns": round(sum(item["turns"] for item in results) / num_tasks, 2),
        "hallucination_rate": round(total_hallucinations / num_tasks, 4),
    }


def evaluate_many(tasks: list[dict[str, Any]], trajectories: list[dict[str, Any]]) -> dict[str, Any]:
    """Evaluate many trajectories and aggregate metrics.

    Args:
        tasks: Task dictionaries.
        trajectories: Trajectory dictionaries with matching task ids.

    Returns:
        Dictionary with aggregate and per-task metrics.
    """
    by_task = {task["task_id"]: task for task in tasks}
    per_task = []
    for trajectory in trajectories:
        task = by_task[trajectory["task_id"]]
        per_task.append(evaluate_trajectory(task, trajectory))
    return {"aggregate": aggregate_metrics(per_task), "per_task": per_task}

