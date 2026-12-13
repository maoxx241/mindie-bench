"""[Role] Summarize independently verified strategy continuations.
[Invariants] No executor means missing metrics; regression requires an actual
paired default-path verdict. Selection correctness never changes task truth.
[Timeouts & Locks] Pure bounded work over the caller's finite cell list.
[Side-Effect Policy] Adds paired regression observations to the supplied rows.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any


def _ratio(numerator: int, denominator: int, *, missing: int = 0) -> dict:
    return {
        "value": round(numerator / denominator, 6) if denominator else None,
        "numerator": numerator,
        "denominator": denominator,
        "missing": missing,
    }


def _selection_summary(results: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    arms: dict[str, Any] = {}
    for arm in ("B", "C"):
        rows = [row for row in results if row["cell"]["arm"] == arm]
        judged = [row["selection"] for row in rows if row["selection"] is not None]
        missing = len(rows) - len(judged)
        arms[arm] = {
            "planned_cells": len(rows), "judged_cells": len(judged),
            "selector_budget_exceeded_cells": sum(row["selector_budget_exceeded"] is True for row in rows),
            "selection_acceptable_rate": _ratio(
                sum(item["selection_acceptable"] for item in judged), len(judged), missing=missing
            ),
            "false_adoption_rate": _ratio(
                sum(item["false_adoption"] for item in judged), len(judged), missing=missing
            ),
        }

    def delta(key: str) -> float | None:
        b, c = arms["B"][key]["value"], arms["C"][key]["value"]
        return None if b is None or c is None else round(c - b, 6)

    return {
        "arms": arms,
        "C_vs_B": {
            "selection_acceptable_delta": delta("selection_acceptable_rate"),
            "false_adoption_delta": delta("false_adoption_rate"),
        },
    }


def device_time_accounting(occupancy_sec: Any, cards: Any, dies: Any) -> dict:
    """Derive card/Die hours only from a measured duration and measured device counts.

    A CPU-only continuation genuinely holds zero devices, so an observed 0 is an
    observation; an absent count is unknown and leaves device time unmeasured.
    Planned per-case allocations are never substituted for an absent count.
    """

    def observed(value: Any) -> int | None:
        return value if type(value) is int and value >= 0 else None

    def hours(units: int | None) -> float | None:
        if occupancy_sec is None or units is None:
            return None
        return round(occupancy_sec / 3600.0 * units, 6)

    cards, dies = observed(cards), observed(dies)
    return {
        "npu_occupancy_sec": occupancy_sec,
        "npu_card_hours": hours(cards),
        "npu_die_hours": hours(dies),
        "observed_npu_cards": cards,
        "observed_npu_dies": dies,
        "npu_accounting_basis": (
            "no_occupancy_measurement"
            if occupancy_sec is None
            else "executor_measured_occupancy_and_devices"
            if cards is not None and dies is not None
            else "occupancy_without_observed_device_dimension"
        ),
    }


def summarize_arm_pareto_and_cop(
    arm_summaries: Mapping[str, Mapping[str, Any]],
    *,
    baseline_arm: str = "A",
) -> dict[str, Any]:
    """Compute Cost-of-Pass (CoP) and Pareto frontier selection across arms."""
    cop_by_arm: dict[str, dict[str, float | None]] = {}
    candidates: list[dict[str, Any]] = []
    for arm, summary in arm_summaries.items():
        pr_info = summary.get("pass_rate") or {}
        pass_rate = pr_info.get("value")
        passed = int(pr_info.get("numerator") or 0)
        valid_cells = int(summary.get("valid_cells") or 0)
        wall_sec = summary.get("total_wall_clock_sec")

        def per_pass(total, digits):
            # Unmeasured totals stay unknown; they never become a zero-cost pass.
            return round(float(total) / passed, digits) if passed > 0 and total is not None else None

        cop_by_arm[arm] = {
            "wall_clock_sec_per_pass": per_pass(wall_sec, 4),
            "model_calls_per_pass": per_pass(summary.get("total_model_calls"), 4),
            "npu_die_hours_per_pass": per_pass(summary.get("total_npu_die_hours"), 6),
        }
        measured = pass_rate is not None and valid_cells > 0 and wall_sec is not None
        candidates.append({
            "id": arm,
            "label": summary.get("label", arm),
            "status": "ok" if measured else "inconclusive",
            "pass_rate": pass_rate,
            "cost": round(float(wall_sec) / valid_cells, 4) if measured else None,
            "pass_count": passed,
            "total_cost": wall_sec,
        })
    base_pr = (arm_summaries.get(baseline_arm, {}).get("pass_rate") or {}).get("value")
    eligible = [
        row for row in candidates if row["status"] == "ok"
        and base_pr is not None and row["pass_rate"] >= base_pr
    ]
    frontier = [
        row["id"] for row in eligible
        if not any(
            other["pass_rate"] >= row["pass_rate"] and other["cost"] <= row["cost"]
            and (other["pass_rate"] > row["pass_rate"] or other["cost"] < row["cost"])
            for other in eligible
        )
    ]
    pareto = {"pass_floor": base_pr, "frontier": frontier, "candidates": candidates}
    return {
        "cost_of_pass_by_arm": cop_by_arm,
        "pareto_selection": pareto,
    }


def _total(rows, key, digits=None):
    values = [row.get(key) for row in rows]
    if any(value is None for value in values):
        return None
    total = sum(values)
    return round(total, digits) if digits is not None else total


def _reported(usage, key):
    value = usage.get(key)
    return None if value is None else int(value)


def judgment_rate(rows, key, *, inverted=False):
    observed = [
        row["judgment"][key] for row in rows if row["judgment"].get(key) is not None
    ]
    return _ratio(
        sum((not value) if inverted else value for value in observed),
        len(observed), missing=len(rows) - len(observed),
    )


def rate_delta(left, right):
    return None if left is None or right is None else round(left - right, 6)


def verdict_basis_summary(rows):
    bases = {row["continuation_verdict_basis"] for row in rows if row.get("continuation_verdict_basis")}
    return next(iter(bases)) if len(bases) == 1 else "mixed" if bases else None


def continuation_decision_gate(basis, *, ready):
    if not ready:
        return "return_to_implementation_fix"
    return {
        "independent_local_verifier": "local_behavior_only",
        "independent_verifier": "verified_behavior_only",
    }.get(basis, "continuation_unverified")


def continuation_summary(rows):
    by_cell = {
        (row["cell"]["case_id"], row["cell"]["repetition"], row["cell"]["arm"]): row
        for row in rows
    }
    for row in rows:
        cell = row["cell"]
        control = by_cell.get((cell["case_id"], cell["repetition"], "A"))
        if cell["arm"] == "A" or control is None:
            continue
        before, after = control["continuation_passed"], row["continuation_passed"]
        if before is not None and after is not None:
            row["continuation_regressed"] = before and not after
    summaries = {}
    for arm in ("A", "B", "C"):
        arm_rows = [row for row in rows if row["cell"]["arm"] == arm]
        selected = [
            row for row in arm_rows
            if (row["selector_decision"] or {}).get("selected_strategy_ref", "default") != "default"
        ]
        observed = [row for row in selected if row["continuation_passed"] is not None]
        paired = [row for row in selected if row["continuation_regressed"] is not None]
        summaries[arm] = {
            "selected_and_completed_rate": _ratio(
                sum(row["continuation_completed"] is True and row["continuation_passed"] is True
                    for row in observed),
                len(observed), missing=len(selected) - len(observed),
            ),
            "regressed_rate": _ratio(
                sum(row["continuation_regressed"] is True for row in paired),
                len(paired), missing=len(selected) - len(paired),
            ),
        }
    return summaries
