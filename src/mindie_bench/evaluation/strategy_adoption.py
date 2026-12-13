"""Project observed kb_explain bodies without treating delivery as adoption."""

from __future__ import annotations

import re
from collections.abc import Mapping
from itertools import islice

from mindie_bench.evaluation.unified_knowledge import pinned_unit, unified_page, unified_result
from mindie_bench.models import Trajectory

MAX_REFS = 64
MAX_REF_LENGTH = 512
_UNIT_REF = re.compile(r"unit-[a-z0-9][a-z0-9-]{2,119}(?:@[1-9][0-9]*)?\Z")


def tool_name(name):
    return name.rsplit("__", 1)[-1].rsplit(".", 1)[-1]


def unit_ref(value):
    if not isinstance(value, str) or len(value) > MAX_REF_LENGTH:
        return None
    if pinned := pinned_unit(value):
        return pinned
    return value if _UNIT_REF.fullmatch(value) else None


def requested_explain_refs(arguments):
    """Only explicit graded references are candidates; query text is not a ref."""
    if not isinstance(arguments, Mapping):
        return [], False
    requested = arguments.get("refs")
    if not isinstance(requested, list) or not requested:
        return [], False
    complete = len(requested) <= MAX_REFS
    values = requested[:MAX_REFS]
    refs = []
    for value in values:
        ref = unit_ref(value)
        if ref is None:
            complete = False
        elif ref not in refs:
            refs.append(ref)
    return refs, complete


def delivered_explain_refs(payload):
    """Only complete v3 body receipts can establish that a unit was loaded."""
    data = unified_result("kb_explain", payload)
    if data is None:
        page = unified_page("kb_explain", payload)
        if page is not None:
            return project_explain_refs(page)[0], False
        return None, False
    return project_explain_refs(data)


def project_explain_refs(data):
    """Project only after validating every visible body and revision."""
    rows = [*data["units"], *data.get("requires", [])]
    refs = list(dict.fromkeys(pinned_unit(row["ref"]) for row in rows[:MAX_REFS]))
    return refs, len(rows) <= MAX_REFS


def observe_strategy_adoption(*, candidate_ids, trajectory=None, broker_knowledge=None):
    """Consume native Trajectory and the production broker summary, not agent prose."""
    if trajectory is None and broker_knowledge is None:
        return None
    candidates = {ref.split("@", 1)[0] for ref in candidate_ids}
    requested, loaded = set(), set()
    load_complete = True
    outcomes = {}
    sources = []

    def retain(target, refs):
        complete = True
        for value in islice(refs or [], MAX_REFS + 1):
            ref = unit_ref(value)
            if ref and ref.split("@", 1)[0] in candidates:
                if len(target) < MAX_REFS or ref in target:
                    target.add(ref)
                else:
                    complete = False
        return complete

    if trajectory is not None:
        native = (
            trajectory if isinstance(trajectory, Trajectory) else Trajectory.model_validate(trajectory)
        )
        sources.append("native_trajectory")
        outcomes["native_trajectory"] = {"failed_calls": 0, "unsettled_calls": 0}
        load_complete = native.native_completed
        for call in native.calls:
            if tool_name(call.name) != "kb_explain" or call.component != "knowledge":
                continue
            refs, complete = requested_explain_refs(call.arguments)
            load_complete = retain(requested, refs) and complete and load_complete
            result = call.result_observation
            if (
                call.is_error is False
                and result
                and result.classification == "success"
                and result.result_schema == "mindie-kb-explain-result/3"
                and result.mcp_is_error is False
                and result.native_status != "failed"
            ):
                complete = retain(loaded, result.knowledge_loaded_refs)
                load_complete = load_complete and complete and result.knowledge_refs_complete is True
            else:
                failed = call.is_error is True or bool(
                    result
                    and (
                        result.mcp_is_error is True
                        or result.native_status == "failed"
                        or result.classification
                        in {
                            "business_failure",
                            "transport_error",
                            "protocol_error",
                            "component_error",
                        }
                    )
                )
                outcomes["native_trajectory"]["failed_calls"] += failed
                outcomes["native_trajectory"]["unsettled_calls"] += not failed
                load_complete = False
    if broker_knowledge is not None:
        from .broker_knowledge import BASIS, SCHEMA

        if (
            not isinstance(broker_knowledge, Mapping)
            or broker_knowledge.get("schema") != SCHEMA
            or broker_knowledge.get("basis") != BASIS
        ):
            raise ValueError("strategy observations require the production broker knowledge summary")
        sources.append("broker_explain")
        outcomes["broker_explain"] = {"failed_calls": 0, "unsettled_calls": 0}
        for call in broker_knowledge["calls"]:
            if call["operation"] != "explain":
                continue
            load_complete = retain(requested, call.get("requested_refs")) and load_complete
            load_complete = load_complete and call.get("requested_refs_complete") is True
            if call["is_error"] is False and call["ended_monotonic_sec"] is not None:
                complete = retain(loaded, call.get("loaded_refs"))
                load_complete = load_complete and complete and call.get("refs_complete") is True
            else:
                outcomes["broker_explain"]["failed_calls"] += call["is_error"] is True
                outcomes["broker_explain"]["unsettled_calls"] += call["ended_monotonic_sec"] is None
                load_complete = False
    return {
        "basis": sources,
        "requested_strategy_refs": sorted(requested),
        "loaded_strategy_refs": sorted(loaded),
        "loading_observation_complete": load_complete,
        "applied_strategy_refs": None,
        "application_events": [],
        "application_events_complete": False,
        "application_basis": None,
        "call_outcomes_by_source": outcomes,
        "behavioral_application_observed": None,
    }


def judge_continuation(case, payload, *, execution=None):
    """Keep outcome ownership separate from observed loading/application declarations."""
    from .strategy_selection_cases import evaluate_strategy_continuation

    try:
        observed = observe_strategy_adoption(
            candidate_ids=case.candidate_ids,
            trajectory=execution.trajectory if execution else payload.get("trajectory"),
            broker_knowledge=execution.broker_knowledge
            if execution
            else payload.get("broker_knowledge"),
        )
    except (ValueError, TypeError, KeyError) as exc:
        observed = {"error": f"{type(exc).__name__}: {exc}"[:1024]}
    judged = evaluate_strategy_continuation(case, payload)
    if execution is not None or observed is not None:
        judged["task_succeeded"] = (
            execution.passed if execution else payload.get("verifier_passed") is True
        )
        for key in (
            "declared_adoption",
            "applied_strategy_ref",
            "applied_in_actions",
            "switched_after_observation",
            "next_action",
            "selection_reasonable",
            "false_adoption",
        ):
            judged[key] = None
    judged["adoption_observation"] = observed
    return judged
