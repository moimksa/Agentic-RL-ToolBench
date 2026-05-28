"""Deterministic user simulator for the local telecom_support toy environment."""

from __future__ import annotations

from typing import Any

from envs.telecom_support.user_tools import USER_TOOL_REGISTRY


def simulate_user_action(action_name: str, account_id: str) -> dict[str, Any]:
    """Run a user-side action by name.

    Args:
        action_name: Name in ``USER_TOOL_REGISTRY``.
        account_id: Customer account id.

    Returns:
        Tool result dictionary.
    """
    tool = USER_TOOL_REGISTRY.get(action_name)
    if tool is None:
        return {"ok": False, "error": f"Unknown user action: {action_name}"}
    return tool(account_id)


def scripted_user_reply(task: dict[str, Any], last_agent_message: str | None = None) -> str:
    """Return a simple deterministic user reply for trajectory generation.

    Args:
        task: Task dictionary from ``tasks.json``.
        last_agent_message: Optional latest assistant message.

    Returns:
        User utterance.
    """
    if last_agent_message and "try" in last_agent_message.lower():
        return "I completed that step. Please continue checking."
    return task["prompt"]

