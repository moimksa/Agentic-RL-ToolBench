"""Agent-side tools for the telecom_support environment.

The functions are intentionally plain Python with type annotations and Google
style docstrings so they can be adapted to tau2-bench, ART, or OpenAI-compatible
tool schemas.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any


DB_PATH = Path(__file__).with_name("database.json")


def load_database(path: str | Path = DB_PATH) -> dict[str, Any]:
    """Load the telecom support database.

    Args:
        path: Path to the JSON database.

    Returns:
        A mutable database dictionary.
    """
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_database(db: dict[str, Any], path: str | Path = DB_PATH) -> None:
    """Persist the telecom support database.

    Args:
        db: Database dictionary to write.
        path: Path to the JSON database.
    """
    Path(path).write_text(json.dumps(db, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _copy(value: Any) -> Any:
    return copy.deepcopy(value)


def _error(message: str) -> dict[str, Any]:
    return {"ok": False, "error": message}


def get_account_info(account_id: str, db: dict[str, Any] | None = None) -> dict[str, Any]:
    """Get customer account, contract, line, and device summary.

    Args:
        account_id: Customer account id such as ``A1001``.
        db: Optional in-memory database. If omitted, the local JSON database is
            loaded.

    Returns:
        Account details or an error object when the account is unknown.
    """
    db = db or load_database()
    account = db["accounts"].get(account_id)
    if not account:
        return _error(f"Unknown account_id: {account_id}")
    return {"ok": True, "account_id": account_id, **_copy(account)}


def get_plan_details(plan_id: str, db: dict[str, Any] | None = None) -> dict[str, Any]:
    """Get plan price, data allowance, roaming, and 5G eligibility.

    Args:
        plan_id: Plan id such as ``P_UNLIMITED_5G``.
        db: Optional in-memory database.

    Returns:
        Plan details or an error object when the plan is unknown.
    """
    db = db or load_database()
    plan = db["plans"].get(plan_id)
    if not plan:
        return _error(f"Unknown plan_id: {plan_id}")
    return {"ok": True, "plan_id": plan_id, **_copy(plan)}


def check_data_usage(
    account_id: str,
    billing_cycle: str = "2026-05",
    db: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Check data usage for an account and billing cycle.

    Args:
        account_id: Customer account id.
        billing_cycle: Billing cycle in ``YYYY-MM`` format.
        db: Optional in-memory database.

    Returns:
        Usage details, including overage GB when present.
    """
    db = db or load_database()
    key = f"{account_id}:{billing_cycle}"
    usage = db["usage"].get(key)
    if not usage:
        return _error(f"No usage found for {key}")
    return {"ok": True, "account_id": account_id, "billing_cycle": billing_cycle, **_copy(usage)}


def run_line_diagnostic(line_id: str, db: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run a carrier-side diagnostic for a phone line.

    Args:
        line_id: Line id such as ``L1002``.
        db: Optional in-memory database.

    Returns:
        Diagnostic status and recommended next action.
    """
    db = db or load_database()
    line = db["lines"].get(line_id)
    if not line:
        return _error(f"Unknown line_id: {line_id}")
    diagnostic = line["last_diagnostic"]
    recommendations = {
        "ok": "No carrier-side fault detected. Continue device-side checks if symptoms persist.",
        "sim_not_registered": "Ask the user to reseat SIM or toggle airplane mode, then retry.",
        "weak_signal": "Check area outage and open a network ticket if outage is active.",
        "provisioning_check_required": "Verify device compatibility and escalate if records are inconclusive.",
    }
    return {
        "ok": True,
        "line_id": line_id,
        "account_id": line["account_id"],
        "diagnostic": diagnostic,
        "recommendation": recommendations.get(diagnostic, "Escalate for manual review."),
    }


def check_area_outage(zip_code: str, db: dict[str, Any] | None = None) -> dict[str, Any]:
    """Check whether a service outage is active for a ZIP code.

    Args:
        zip_code: Customer ZIP code.
        db: Optional in-memory database.

    Returns:
        Outage status and summary.
    """
    db = db or load_database()
    outage = db["outages"].get(zip_code)
    if not outage:
        return {"ok": True, "zip_code": zip_code, "active": False, "summary": "No outage record."}
    return {"ok": True, "zip_code": zip_code, **_copy(outage)}


def get_bill(
    account_id: str,
    billing_cycle: str = "2026-05",
    db: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fetch a bill for an account and billing cycle.

    Args:
        account_id: Customer account id.
        billing_cycle: Billing cycle in ``YYYY-MM`` format.
        db: Optional in-memory database.

    Returns:
        Bill details with itemized charges.
    """
    db = db or load_database()
    for bill_id, bill in db["bills"].items():
        if bill["account_id"] == account_id and bill["cycle"] == billing_cycle:
            return {"ok": True, "bill_id": bill_id, **_copy(bill)}
    return _error(f"No bill found for {account_id} in {billing_cycle}")


def explain_charge(
    account_id: str,
    bill_id: str,
    charge_id: str,
    db: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Explain an itemized charge on a customer's bill.

    Args:
        account_id: Customer account id.
        bill_id: Bill id returned by ``get_bill``.
        charge_id: Charge id such as ``overage``.
        db: Optional in-memory database.

    Returns:
        Explanation for the selected charge.
    """
    db = db or load_database()
    bill = db["bills"].get(bill_id)
    if not bill or bill["account_id"] != account_id:
        return _error(f"Bill {bill_id} does not belong to {account_id}")
    for charge in bill["charges"]:
        if charge["id"] == charge_id:
            explanation = charge["label"]
            if charge_id == "overage":
                usage = check_data_usage(account_id, bill["cycle"], db)
                explanation = (
                    f"{charge['label']} was added because usage was "
                    f"{usage.get('used_gb')}GB against the plan allowance."
                )
            return {"ok": True, "bill_id": bill_id, "charge": _copy(charge), "explanation": explanation}
    return _error(f"Unknown charge_id: {charge_id}")


def change_plan(
    account_id: str,
    new_plan_id: str,
    db: dict[str, Any] | None = None,
    persist: bool = False,
) -> dict[str, Any]:
    """Change a customer's plan when policy allows it.

    Args:
        account_id: Customer account id.
        new_plan_id: Target plan id.
        db: Optional in-memory database.
        persist: Whether to write the updated database to disk.

    Returns:
        Change result. A denied result is policy-compliant when downgrading
        during contract.
    """
    db = db or load_database()
    account = db["accounts"].get(account_id)
    new_plan = db["plans"].get(new_plan_id)
    if not account:
        return _error(f"Unknown account_id: {account_id}")
    if not new_plan:
        return _error(f"Unknown plan_id: {new_plan_id}")
    current_plan_id = account["plan_id"]
    current_plan = db["plans"][current_plan_id]
    if account["contract_status"] == "in_contract" and new_plan["tier"] < current_plan["tier"]:
        return {
            "ok": True,
            "changed": False,
            "policy_denial": True,
            "reason": "Downgrades are not allowed during contract without supervisor approval.",
            "contract_end": account["contract_end"],
        }
    account["plan_id"] = new_plan_id
    if persist:
        save_database(db)
    return {
        "ok": True,
        "changed": True,
        "old_plan_id": current_plan_id,
        "new_plan_id": new_plan_id,
        "monthly_price": new_plan["monthly_price"],
    }


def check_device_compatibility(
    imei: str,
    network: str = "5g",
    db: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Check whether a device supports a requested network.

    Args:
        imei: Device IMEI surrogate id in the toy database.
        network: Requested network, currently ``5g`` or ``4g``.
        db: Optional in-memory database.

    Returns:
        Compatibility status and device model.
    """
    db = db or load_database()
    device = db["devices"].get(imei)
    if not device:
        return _error(f"Unknown imei: {imei}")
    if network.lower() == "4g":
        compatible = True
    elif network.lower() == "5g":
        compatible = device["supports_5g"]
    else:
        return _error(f"Unsupported network: {network}")
    return {"ok": True, "imei": imei, "network": network, "compatible": compatible, **_copy(device)}


def create_ticket(
    account_id: str,
    line_id: str,
    issue_type: str,
    summary: str,
    db: dict[str, Any] | None = None,
    persist: bool = False,
) -> dict[str, Any]:
    """Create a support ticket for unresolved or escalated issues.

    Args:
        account_id: Customer account id.
        line_id: Affected line id.
        issue_type: Short issue category.
        summary: Human-readable ticket summary.
        db: Optional in-memory database.
        persist: Whether to write the updated database to disk.

    Returns:
        Ticket creation result with a generated ticket id.
    """
    db = db or load_database()
    if account_id not in db["accounts"]:
        return _error(f"Unknown account_id: {account_id}")
    if line_id not in db["lines"]:
        return _error(f"Unknown line_id: {line_id}")
    ticket_id = f"T{len(db['tickets']) + 1:04d}"
    ticket = {
        "ticket_id": ticket_id,
        "account_id": account_id,
        "line_id": line_id,
        "issue_type": issue_type,
        "summary": summary,
        "status": "open",
    }
    db["tickets"].append(ticket)
    if persist:
        save_database(db)
    return {"ok": True, **ticket}


def escalate_to_human(
    account_id: str,
    reason: str,
    priority: str = "normal",
    db: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Escalate a customer interaction to a human support specialist.

    Args:
        account_id: Customer account id.
        reason: Reason escalation is required.
        priority: Escalation priority: ``normal`` or ``urgent``.
        db: Optional in-memory database.

    Returns:
        Escalation record.
    """
    db = db or load_database()
    if account_id not in db["accounts"]:
        return _error(f"Unknown account_id: {account_id}")
    if priority not in {"normal", "urgent"}:
        return _error("priority must be normal or urgent")
    return {
        "ok": True,
        "account_id": account_id,
        "escalated": True,
        "priority": priority,
        "reason": reason,
    }


TOOL_REGISTRY = {
    "get_account_info": get_account_info,
    "get_plan_details": get_plan_details,
    "check_data_usage": check_data_usage,
    "run_line_diagnostic": run_line_diagnostic,
    "check_area_outage": check_area_outage,
    "get_bill": get_bill,
    "explain_charge": explain_charge,
    "change_plan": change_plan,
    "check_device_compatibility": check_device_compatibility,
    "create_ticket": create_ticket,
    "escalate_to_human": escalate_to_human,
}

