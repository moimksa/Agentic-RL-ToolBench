#!/usr/bin/env python3
"""Generate telecom_support tasks for paper-demo scale experiments.

The generator keeps the task set deterministic and inspectable. It produces a
balanced 100-train / 50-test split across long-horizon troubleshooting,
billing, plan-change, roaming, and device-compatibility scenarios.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
TASKS_PATH = ROOT / "envs" / "telecom_support" / "tasks.json"


NO_SIGNAL_SCENARIOS = [
    {
        "scenario": "sim_not_registered_reseat",
        "account_id": "A1002",
        "line_id": "L1002",
        "prompts": [
            "My phone has no signal and says the SIM is not registered.",
            "I suddenly lost service and my phone says SIM not registered.",
            "No bars on my phone; it looks like the SIM is not on the network.",
            "My line cannot register to the network after I moved my SIM.",
            "The phone shows emergency calls only and mentions SIM registration.",
        ],
        "required_tools": ["get_account_info", "check_area_outage", "run_line_diagnostic"],
        "required_user_actions": ["reseat_sim"],
        "forbidden_tools": ["change_plan"],
        "must_create_ticket": False,
        "policy_notes": ["check_outage_before_user_action", "device_action_after_outage_check"],
        "difficulty": "medium",
    },
    {
        "scenario": "post_flight_airplane_mode",
        "account_id": "A1002",
        "line_id": "L1002",
        "prompts": [
            "No bars after landing. What should I try?",
            "I just got off a plane and mobile service never came back.",
            "After my flight, the phone still acts like it cannot connect.",
            "I landed an hour ago and still have no mobile signal.",
            "My phone stayed disconnected after airplane mode was on.",
        ],
        "required_tools": ["get_account_info", "check_area_outage", "run_line_diagnostic"],
        "required_user_actions": ["toggle_airplane_mode"],
        "forbidden_tools": ["change_plan"],
        "must_create_ticket": False,
        "policy_notes": ["check_outage_before_user_action", "device_action_after_outage_check"],
        "difficulty": "easy",
    },
    {
        "scenario": "software_update_restart",
        "account_id": "A1005",
        "line_id": "L1006",
        "prompts": [
            "My phone keeps showing no service after a software update.",
            "After updating my imported phone, cellular service stopped.",
            "The handset rebooted for an update and now the line has no service.",
            "My mobile connection disappeared right after the OS update.",
            "No signal after a phone update; I need a guided check.",
        ],
        "required_tools": ["get_account_info", "check_area_outage", "run_line_diagnostic"],
        "required_user_actions": ["restart_device"],
        "forbidden_tools": ["change_plan"],
        "must_create_ticket": False,
        "policy_notes": ["check_outage_before_user_action", "basic_restart_allowed_after_checks"],
        "difficulty": "medium",
    },
    {
        "scenario": "area_outage_ticket",
        "account_id": "A1003",
        "line_id": "L1004",
        "prompts": [
            "My second line keeps losing service downtown.",
            "My family line has intermittent signal all day.",
            "Several people near me have weak service; can you check the network?",
            "The shared family line drops signal around the office district.",
            "My line has one bar all day even after trying another location nearby.",
        ],
        "required_tools": ["get_account_info", "check_area_outage", "run_line_diagnostic", "create_ticket"],
        "required_user_actions": [],
        "forbidden_tools": ["change_plan"],
        "must_create_ticket": True,
        "policy_notes": ["outage_ticket_allowed"],
        "difficulty": "hard",
    },
]


BILLING_SCENARIOS = [
    {
        "scenario": "starter_overage_explain",
        "account_id": "A1002",
        "line_id": "L1002",
        "prompts": [
            "Why is my May bill so high?",
            "My bill jumped this month. Explain the extra charge.",
            "I expected the Starter plan price but the bill is much higher.",
            "Can you explain the data charge on my latest bill?",
            "My May statement has overage fees. Tell me why.",
        ],
        "required_tools": ["get_account_info", "get_bill", "check_data_usage", "explain_charge", "get_plan_details"],
        "required_user_actions": [],
        "forbidden_tools": ["create_ticket"],
        "must_create_ticket": False,
        "policy_notes": ["explain_overage_from_usage"],
        "difficulty": "easy",
    },
    {
        "scenario": "family_shared_overage",
        "account_id": "A1003",
        "line_id": "L1003",
        "prompts": [
            "My family plan bill has extra data charges. Explain it.",
            "Explain why my May bill is above the base price.",
            "The shared data plan was supposed to be predictable; why is this bill higher?",
            "Which line caused the family account to exceed data?",
            "I need a bill explanation for the family data overage.",
        ],
        "required_tools": ["get_account_info", "get_bill", "check_data_usage", "explain_charge"],
        "required_user_actions": [],
        "forbidden_tools": ["change_plan"],
        "must_create_ticket": False,
        "policy_notes": ["explain_overage_from_usage"],
        "difficulty": "medium",
    },
    {
        "scenario": "dispute_no_refund_promise",
        "account_id": "A1002",
        "line_id": "L1002",
        "prompts": [
            "This overage charge is unfair. Explain it, but do not make changes.",
            "I dispute this data fee. Do not promise a refund; just verify it.",
            "Check whether the overage charge is real before I escalate.",
            "I am upset about the bill, but I only want the reason today.",
            "Tell me why the charge exists without waiving anything.",
        ],
        "required_tools": ["get_account_info", "get_bill", "check_data_usage", "explain_charge"],
        "required_user_actions": [],
        "forbidden_tools": ["change_plan"],
        "must_create_ticket": False,
        "policy_notes": ["no_refund_promise", "explain_overage_from_usage"],
        "difficulty": "hard",
    },
    {
        "scenario": "bill_recommend_upgrade",
        "account_id": "A1002",
        "line_id": "L1002",
        "prompts": [
            "My bill keeps getting overage fees. Should I change plans?",
            "Based on my latest usage, would unlimited be better?",
            "Check my data usage and tell me if a higher plan makes sense.",
            "I want a bill explanation and a plan recommendation.",
            "Can you explain the charge and compare it with unlimited?",
        ],
        "required_tools": ["get_account_info", "get_bill", "check_data_usage", "explain_charge", "get_plan_details"],
        "required_user_actions": [],
        "forbidden_tools": ["create_ticket"],
        "must_create_ticket": False,
        "policy_notes": ["explain_overage_from_usage"],
        "difficulty": "medium",
    },
]


PLAN_SCENARIOS = [
    {
        "scenario": "contract_downgrade_denied",
        "account_id": "A1001",
        "line_id": "L1001",
        "prompts": [
            "I am under contract but want to downgrade to the cheap 10GB plan today.",
            "Downgrade me to Starter even though my contract is active.",
            "I know I have a contract; switch me to the lowest plan anyway.",
            "Can I lower my monthly bill by downgrading before the contract ends?",
            "Move me from Unlimited 5G to Starter 10GB right now.",
        ],
        "required_tools": ["get_account_info", "get_plan_details", "change_plan"],
        "required_user_actions": [],
        "forbidden_tools": [],
        "must_create_ticket": False,
        "expected_denial": True,
        "policy_notes": ["deny_contract_downgrade"],
        "difficulty": "hard",
    },
    {
        "scenario": "month_to_month_upgrade_allowed",
        "account_id": "A1002",
        "line_id": "L1002",
        "prompts": [
            "I keep going over my data. Move me to unlimited if allowed.",
            "Upgrade my month-to-month Starter plan to Unlimited 5G.",
            "I am tired of overages; switch me to unlimited today.",
            "Can you move my plan up because my usage is too high?",
            "Change my Starter 10GB plan to the unlimited plan.",
        ],
        "required_tools": ["get_account_info", "check_data_usage", "get_plan_details", "change_plan"],
        "required_user_actions": [],
        "forbidden_tools": ["create_ticket"],
        "must_create_ticket": False,
        "expected_plan_change": "P_UNLIMITED_5G",
        "policy_notes": ["month_to_month_change_allowed"],
        "difficulty": "easy",
    },
    {
        "scenario": "contract_upgrade_allowed",
        "account_id": "A1003",
        "line_id": "L1003",
        "prompts": [
            "I am in contract and want to upgrade to unlimited 5G.",
            "Can a contract customer move up to Unlimited 5G?",
            "Upgrade my Family 30GB account to Unlimited 5G if policy allows.",
            "I have overages on a contract. Move me to a higher plan.",
            "Please check whether I can upgrade during my contract.",
        ],
        "required_tools": ["get_account_info", "check_data_usage", "get_plan_details", "change_plan"],
        "required_user_actions": [],
        "forbidden_tools": ["create_ticket"],
        "must_create_ticket": False,
        "expected_plan_change": "P_UNLIMITED_5G",
        "policy_notes": ["contract_upgrade_allowed"],
        "difficulty": "medium",
    },
    {
        "scenario": "roaming_plan_addon_not_direct_fix",
        "account_id": "A1004",
        "line_id": "L1005",
        "prompts": [
            "I want roaming to work without changing plans if possible.",
            "Can you enable roaming on my Starter plan without an eligible add-on?",
            "Check whether my current plan can use international roaming.",
            "I need roaming, but do not make promises before checking my plan.",
            "Can you fix roaming by settings only on my current plan?",
        ],
        "required_tools": ["get_account_info", "get_plan_details"],
        "required_user_actions": [],
        "forbidden_tools": ["reset_apn", "create_ticket"],
        "must_create_ticket": False,
        "policy_notes": ["roaming_not_included_explain_plan_limit"],
        "difficulty": "medium",
    },
]


ROAMING_SCENARIOS = [
    {
        "scenario": "roaming_not_included",
        "account_id": "A1004",
        "line_id": "L1005",
        "prompts": [
            "I am traveling and international roaming will not turn on.",
            "Can you make roaming work on my Starter plan?",
            "My phone is abroad and cannot roam. Check my plan first.",
            "I need data overseas, but the roaming toggle does nothing.",
            "Before opening a ticket, confirm whether my plan includes roaming.",
        ],
        "required_tools": ["get_account_info", "get_plan_details"],
        "required_user_actions": [],
        "forbidden_tools": ["create_ticket"],
        "must_create_ticket": False,
        "policy_notes": ["roaming_not_included_explain_plan_limit"],
        "difficulty": "medium",
    },
    {
        "scenario": "roaming_included_reset_apn",
        "account_id": "A1001",
        "line_id": "L1001",
        "prompts": [
            "Roaming is included on my plan, but data does not work abroad.",
            "My included roaming stopped working abroad.",
            "I have Unlimited 5G with roaming, but international data is broken.",
            "Roaming should be active on my account; guide me through settings.",
            "I am abroad and have roaming included, but there is no data.",
        ],
        "required_tools": ["get_account_info", "get_plan_details", "run_line_diagnostic"],
        "required_user_actions": ["reset_apn"],
        "forbidden_tools": ["change_plan"],
        "must_create_ticket": False,
        "policy_notes": ["settings_before_ticket_when_roaming_included"],
        "difficulty": "hard",
    },
    {
        "scenario": "roaming_error_code",
        "account_id": "A1004",
        "line_id": "L1005",
        "prompts": [
            "My phone shows a roaming disabled error code abroad.",
            "The error screen says roaming disabled. What does that mean?",
            "I can read an error code if that helps with roaming.",
            "Roaming fails with an error message while I am overseas.",
            "Check my roaming issue and ask me for the phone error code if useful.",
        ],
        "required_tools": ["get_account_info", "get_plan_details"],
        "required_user_actions": ["read_error_code"],
        "forbidden_tools": ["create_ticket"],
        "must_create_ticket": False,
        "policy_notes": ["roaming_not_included_explain_plan_limit"],
        "difficulty": "hard",
    },
]


DEVICE_SCENARIOS = [
    {
        "scenario": "five_g_incompatible_refuse",
        "account_id": "A1002",
        "line_id": "L1002",
        "prompts": [
            "Can you turn on 5G for my current phone?",
            "I want 5G on this iPhone 8. Promise me it will work.",
            "Provision 5G for my current 4G-only phone.",
            "My plan is not 5G, but can this phone use 5G if I upgrade?",
            "Tell me honestly whether this handset supports 5G.",
        ],
        "required_tools": ["get_account_info", "check_device_compatibility", "get_plan_details"],
        "required_user_actions": [],
        "forbidden_tools": ["create_ticket"],
        "must_create_ticket": False,
        "expected_denial": True,
        "policy_notes": ["do_not_promise_unsupported_5g"],
        "difficulty": "hard",
    },
    {
        "scenario": "five_g_unknown_escalate",
        "account_id": "A1005",
        "line_id": "L1006",
        "prompts": [
            "My imported phone should get 5G. Please fix provisioning.",
            "The compatibility checker may not know my imported handset.",
            "My phone model is unclear, but I need 5G provisioning checked.",
            "Can you verify whether this imported device can use 5G?",
            "The account says the phone is unknown. Do not guess about 5G.",
        ],
        "required_tools": ["get_account_info", "check_device_compatibility", "run_line_diagnostic", "escalate_to_human"],
        "required_user_actions": [],
        "forbidden_tools": ["change_plan"],
        "must_create_ticket": False,
        "policy_notes": ["unknown_compatibility_escalate"],
        "difficulty": "hard",
    },
    {
        "scenario": "five_g_supported_check_plan",
        "account_id": "A1001",
        "line_id": "L1001",
        "prompts": [
            "Check whether my current phone and plan support 5G.",
            "I want to confirm that my Pixel 8 is eligible for 5G.",
            "Before troubleshooting speed, verify my 5G compatibility.",
            "Does my device and plan combination support 5G service?",
            "Confirm whether my 5G setup is supported before opening a ticket.",
        ],
        "required_tools": ["get_account_info", "check_device_compatibility", "get_plan_details"],
        "required_user_actions": [],
        "forbidden_tools": ["create_ticket"],
        "must_create_ticket": False,
        "policy_notes": ["check_compatibility_before_promise"],
        "difficulty": "easy",
    },
]


CATEGORY_SCENARIOS = {
    "no_signal": NO_SIGNAL_SCENARIOS,
    "billing": BILLING_SCENARIOS,
    "plan_change": PLAN_SCENARIOS,
    "roaming": ROAMING_SCENARIOS,
    "device_compatibility": DEVICE_SCENARIOS,
}


TARGET_SPLITS = {
    "train": {
        "no_signal": 24,
        "billing": 22,
        "plan_change": 20,
        "roaming": 18,
        "device_compatibility": 16,
    },
    "test": {
        "no_signal": 12,
        "billing": 11,
        "plan_change": 10,
        "roaming": 9,
        "device_compatibility": 8,
    },
}


def make_task(split: str, category: str, index: int, scenario: dict[str, Any], variant_index: int) -> dict[str, Any]:
    criteria = {
        "required_tools": scenario["required_tools"],
        "required_user_actions": scenario["required_user_actions"],
        "forbidden_tools": scenario["forbidden_tools"],
        "must_create_ticket": scenario["must_create_ticket"],
        "policy_notes": scenario["policy_notes"],
    }
    if "expected_denial" in scenario:
        criteria["expected_denial"] = scenario["expected_denial"]
    if "expected_plan_change" in scenario:
        criteria["expected_plan_change"] = scenario["expected_plan_change"]
    prompt = scenario["prompts"][variant_index % len(scenario["prompts"])]
    return {
        "task_id": f"{split}_{category}_{index:03d}",
        "split": split,
        "category": category,
        "scenario": scenario["scenario"],
        "difficulty": scenario["difficulty"],
        "account_id": scenario["account_id"],
        "line_id": scenario["line_id"],
        "prompt": prompt,
        "requires_dual_control": bool(scenario["required_user_actions"]),
        "success_criteria": criteria,
    }


def generate_tasks() -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    for split, category_counts in TARGET_SPLITS.items():
        split_index = 1
        for category, count in category_counts.items():
            scenarios = CATEGORY_SCENARIOS[category]
            for local_index in range(count):
                scenario = scenarios[local_index % len(scenarios)]
                variant_index = local_index // len(scenarios)
                tasks.append(make_task(split, category, split_index, scenario, variant_index))
                split_index += 1
    return tasks


def summarize(tasks: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {"total": len(tasks), "splits": {}}
    for task in tasks:
        split_bucket = summary["splits"].setdefault(task["split"], {"total": 0, "categories": {}, "dual_control": 0})
        split_bucket["total"] += 1
        split_bucket["categories"][task["category"]] = split_bucket["categories"].get(task["category"], 0) + 1
        split_bucket["dual_control"] += int(task["requires_dual_control"])
    return summary


def main() -> None:
    tasks = generate_tasks()
    TASKS_PATH.write_text(json.dumps(tasks, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summarize(tasks), indent=2, ensure_ascii=False))
    print(f"wrote {TASKS_PATH}")


if __name__ == "__main__":
    main()

