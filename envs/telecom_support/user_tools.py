"""User-side tools for dual-control telecom support simulations."""

from __future__ import annotations

from typing import Any


def restart_device(account_id: str) -> dict[str, Any]:
    """Simulate the customer restarting their device.

    Args:
        account_id: Customer account id.

    Returns:
        Result of the user-side action.
    """
    return {"ok": True, "account_id": account_id, "action": "restart_device", "completed": True}


def toggle_airplane_mode(account_id: str) -> dict[str, Any]:
    """Simulate the customer toggling airplane mode off and on.

    Args:
        account_id: Customer account id.

    Returns:
        Result of the user-side action.
    """
    return {"ok": True, "account_id": account_id, "action": "toggle_airplane_mode", "completed": True}


def reseat_sim(account_id: str) -> dict[str, Any]:
    """Simulate the customer reseating a physical SIM card.

    Args:
        account_id: Customer account id.

    Returns:
        Result of the user-side action.
    """
    return {"ok": True, "account_id": account_id, "action": "reseat_sim", "completed": True}


def reset_apn(account_id: str) -> dict[str, Any]:
    """Simulate the customer resetting APN settings.

    Args:
        account_id: Customer account id.

    Returns:
        Result of the user-side action.
    """
    return {"ok": True, "account_id": account_id, "action": "reset_apn", "completed": True}


def read_error_code(account_id: str) -> dict[str, Any]:
    """Simulate the customer reading an error code from their phone.

    Args:
        account_id: Customer account id.

    Returns:
        A toy error-code result.
    """
    codes = {
        "A1002": "SIM_NOT_REGISTERED",
        "A1004": "ROAMING_DISABLED",
        "A1005": "DEVICE_CAPABILITY_UNKNOWN",
    }
    return {
        "ok": True,
        "account_id": account_id,
        "action": "read_error_code",
        "error_code": codes.get(account_id, "NO_ERROR"),
    }


USER_TOOL_REGISTRY = {
    "restart_device": restart_device,
    "toggle_airplane_mode": toggle_airplane_mode,
    "reseat_sim": reseat_sim,
    "reset_apn": reset_apn,
    "read_error_code": read_error_code,
}

