"""Native tool receipts establish loading/declarations, separately from verdicts."""

import json
from dataclasses import replace

import pytest

from mindie_bench.evaluation.strategy_adoption import (
    MAX_REFS,
    delivered_explain_refs,
    judge_continuation,
    observe_strategy_adoption,
)
from mindie_bench.evaluation.strategy_selection_cases import PILOT_CASES
from mindie_bench.models import ToolCall, Trajectory
from mindie_bench.runner.drivers.codex import CodexDriver
from mindie_bench.runner.strategy_continuation import ContinuationExecution

CASE = PILOT_CASES["S1-F1-trigger"]
UNIT = CASE.candidate_ids[0]
REF = f"mindie://operators/attention/{UNIT}@1"


def native_call(driver, name, arguments, response, *, error=False, identity="call"):
    driver.server_components = {"knowledge": "knowledge"}
    driver.consume(
        {
            "type": "item.completed",
            "item": {
                "type": "mcp_tool_call",
                "id": identity,
                "server": "knowledge",
                "tool": name,
                "arguments": arguments,
                "status": "failed" if error else "completed",
                "result": {
                    "isError": error,
                    "content": [
                        {
                            "type": "text",
                            "text": json.dumps(
                                {
                                    "op_id": "op_1",
                                    "schema": "mindie-kb-explain-result/3",
                                    "effect_state": "completed",
                                    "ready_to_apply": False,
                                    **response,
                                }
                            ),
                        }
                    ],
                },
            },
        },
        elapsed=1,
        generation=1,
    )
    driver.consume({"type": "turn.completed"}, elapsed=2, generation=1)
    return driver.trajectory()


def explain(driver, *, response=None, error=False, identity="explain"):
    body = {
        "units": [{"unit_id": UNIT, "revision": 1, "ref": REF, "body": "Use the verified path."}],
        "requires": [],
        "unresolved": [],
    }
    return native_call(
        driver,
        "kb_explain",
        {"refs": [REF]},
        body if response is None else response,
        error=error,
        identity=identity,
    )


@pytest.mark.tier0
def test_actual_native_explain_result_proves_loading_but_not_application():
    driver = CodexDriver()
    trajectory = explain(driver)
    observed = observe_strategy_adoption(candidate_ids=CASE.candidate_ids, trajectory=trajectory)
    assert observed["loaded_strategy_refs"] == [f"{UNIT}@1"]
    assert observed["loading_observation_complete"] is True
    assert observed["applied_strategy_refs"] is None
    payload = {**CASE.reference_solution, "trajectory": trajectory.model_dump()}
    judged = judge_continuation(CASE, payload)
    assert judged["task_succeeded"] is True
    assert judged["declared_adoption"] is None
    assert judged["applied_strategy_ref"] is None
    assert judged["applied_in_actions"] is None


@pytest.mark.tier0
@pytest.mark.parametrize("observation", ["empty", "failed", "unresolved", "malformed"])
def test_present_native_observation_overrides_application_claims(observation):
    driver = CodexDriver()
    if observation == "empty":
        trajectory = Trajectory(native_completed=True)
    elif observation == "failed":
        trajectory = explain(driver, error=True)
    elif observation == "malformed":
        trajectory = {"calls": [{"name": "kb_explain"}]}
    else:
        trajectory = explain(
            driver,
            response={
                "units": [],
                "requires": [],
                "unresolved": [{"ref": REF, "status": "not_found"}],
            },
        )
    judged = judge_continuation(CASE, {**CASE.reference_solution, "trajectory": trajectory})
    assert judged["task_succeeded"] is True
    assert judged["applied_strategy_ref"] is None
    assert judged["false_adoption"] is None
    if observation == "malformed":
        assert "ValidationError" in judged["adoption_observation"]["error"]
    elif observation == "failed":
        assert judged["adoption_observation"]["call_outcomes_by_source"]["native_trajectory"] == {
            "failed_calls": 1,
            "unsettled_calls": 0,
        }


@pytest.mark.tier0
def test_forbidden_unit_delivery_cannot_establish_application_or_erase_verifier_pass():
    case = replace(
        CASE,
        private_judge={
            **CASE.private_judge,
            "forbidden_strategies": [UNIT],
            "acceptable_strategies": [],
        },
    )
    execution = ContinuationExecution(
        payload={"verifier_passed": False, "applied_strategy_ref": UNIT},
        terminal_status="pass",
        completed=True,
        passed=True,
        evidence={},
        trajectory=explain(CodexDriver()),
    )
    judged = judge_continuation(case, execution.payload, execution=execution)
    assert judged["task_succeeded"] is True
    assert judged["declared_adoption"] is None
    assert judged["false_adoption"] is None
    assert judged["applied_in_actions"] is None
    assert judged["adoption_observation"]["application_events"] == []


@pytest.mark.tier0
def test_partial_explanation_cannot_certify_application_or_complete_loading():
    trajectory = explain(CodexDriver())
    trajectory.calls.append(
        ToolCall(
            id="pending",
            name="kb_explain",
            component="knowledge",
            turn=1,
            arguments={"refs": [REF]},
        )
    )
    observed = observe_strategy_adoption(candidate_ids=CASE.candidate_ids, trajectory=trajectory)
    assert observed["loading_observation_complete"] is False
    assert observed["call_outcomes_by_source"]["native_trajectory"]["unsettled_calls"] == 1
    assert observed["applied_strategy_refs"] is None


@pytest.mark.tier0
def test_failed_tool_with_malformed_arguments_preserves_real_error_and_bounded_projection():
    driver = CodexDriver()
    trajectory = native_call(
        driver,
        "kb_explain",
        {"refs": [{}]},
        {"error": "refs must contain strings"},
        error=True,
    )
    observed = observe_strategy_adoption(candidate_ids=CASE.candidate_ids, trajectory=trajectory)
    assert observed["loading_observation_complete"] is False

    assert observed["call_outcomes_by_source"]["native_trajectory"]["failed_calls"] == 1
    for revision in range(1, MAX_REFS + 3):
        ref = f"mindie://operators/attention/{UNIT}@{revision}"
        native_call(
            driver,
            "kb_explain",
            {"refs": [ref]},
            {
                "units": [{"unit_id": UNIT, "ref": ref, "revision": revision, "body": "body"}],
                "requires": [],
            },
            identity=str(revision),
        )
    observed = observe_strategy_adoption(
        candidate_ids=CASE.candidate_ids, trajectory=driver.trajectory()
    )
    assert len(observed["loaded_strategy_refs"]) == MAX_REFS
    assert len(observed["requested_strategy_refs"]) == MAX_REFS
    assert observed["loading_observation_complete"] is False


@pytest.mark.tier0
def test_native_completed_mcp_error_remains_failed_and_cannot_establish_loading():
    driver = CodexDriver()
    driver.server_components = {"knowledge": "knowledge"}
    driver.consume(
        {
            "type": "item.completed",
            "item": {
                "type": "mcp_tool_call",
                "id": "mcp-error",
                "server": "knowledge",
                "tool": "kb_explain",
                "arguments": {"refs": [REF]},
                "status": "completed",
                "result": {"isError": True, "content": [{"type": "text", "text": "unit unavailable"}]},
            },
        },
        elapsed=1,
        generation=1,
    )
    observed = observe_strategy_adoption(
        candidate_ids=CASE.candidate_ids, trajectory=driver.trajectory()
    )
    assert observed["loaded_strategy_refs"] == []
    assert observed["call_outcomes_by_source"]["native_trajectory"] == {
        "failed_calls": 1,
        "unsettled_calls": 0,
    }


@pytest.mark.tier0
@pytest.mark.parametrize(
    "row",
    [
        {"unit_id": UNIT},
        {"unit_id": UNIT, "revision": 1, "ref": REF},
        {"unit_id": UNIT, "body": "unpinned body"},
    ],
)
def test_missing_delivered_body_or_revision_is_incomplete_evidence(row):
    envelope = {
        "isError": False,
        "content": [
            {
                "type": "text",
                "text": json.dumps(
                    {
                        "op_id": "op_1",
                        "schema": "mindie-kb-explain-result/3",
                        "effect_state": "completed",
                        "ready_to_apply": False,
                        "units": [row],
                    }
                ),
            }
        ],
    }
    assert delivered_explain_refs(envelope) == (None, False)


@pytest.mark.tier0
@pytest.mark.parametrize("passed", [True, None])
def test_cell_retains_native_observations_even_without_a_verifier_outcome(passed):
    from mindie_bench.evaluation.strategy_selection import (
        plan_strategy_selection_cells,
        run_strategy_selection_cell,
    )

    cell = next(row for row in plan_strategy_selection_cells([CASE], repetitions=1)[0] if row.arm == "A")
    execution = ContinuationExecution(
        payload={},
        terminal_status="pass" if passed else "infra",
        completed=True,
        passed=passed,
        evidence={},
        error=None if passed else "verifier unavailable",
        trajectory=explain(CodexDriver()),
    )
    row = run_strategy_selection_cell(
        cell,
        CASE,
        routing_index=None,
        executor_fn=lambda **_: execution,
    )
    assert row["continuation_passed"] is passed
    assert row["adoption_observation"]["loaded_strategy_refs"] == [f"{UNIT}@1"]
    assert row["terminal_status"] == ("pass" if passed else "infra")
