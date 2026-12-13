import pytest

from mindie_bench.models import TerminalStatus, Trajectory, TrialReceipt
from mindie_bench.runner.drivers.codex import CodexDriver
from mindie_bench.runner.trial_finalize import score_trial_trajectory
from mindie_bench.scorer.components import summarize_five_components
from mindie_bench.scorer.metrics import summarize


@pytest.mark.parametrize("requires_broker,named_calls", [(True, False), (True, True), (False, True)])
def test_knowledge_coverage_with_missing_private_journal_survives_aggregation(
    case, tmp_path, requires_broker, named_calls
):
    driver = CodexDriver()
    driver.server_components = {"knowledge": "knowledge"}
    item = {
        "id": "item_28",
        "type": "command_execution",
        "command": (
            "mindie-agent kb query --input-file - <<'JSON'\n"
            '{"query":"missing invariant","navigation_only":true}\nJSON'
        ),
        "status": "in_progress",
    }
    driver.consume({"type": "item.started", "item": item}, 1, 1)
    driver.consume(
        {
            "type": "item.completed",
            "item": dict(item, status="completed", exit_code=0),
        },
        2,
        1,
    )
    if named_calls:
        for index, operation in enumerate(("kb_query", "kb_explain")):
            named = dict(
                id=f"named_{index}",
                type="mcp_tool_call",
                server="knowledge",
                tool=operation,
                arguments={"query": "invariant"} if index == 0 else {"refs": ["unit-rule@1"]},
            )
            driver.consume({"type": "item.started", "item": named}, 2 + index / 4, 1)
            driver.consume(
                {"type": "item.completed", "item": dict(named, status="completed")},
                2 + (index + 1) / 4,
                1,
            )
    driver.consume(
        dict(type="turn.completed", usage=dict(
            input_tokens=30, cached_input_tokens=20, output_tokens=3
        )),
        3,
        1,
    )
    config = case["config"].model_copy(
        update={
            "backend": "native",
            "harness": case["config"].harness.model_copy(update={
                "name": "codex",
                "input_usd_per_million": 2,
                "cached_usd_per_million": 0.5,
                "output_usd_per_million": 8,
            }),
        }
    )
    errors = []
    fingerprint = {"components": ["knowledge"] if requires_broker else []}
    result = score_trial_trajectory(
        driver=driver,
        gateway=None,
        result=None,
        trajectory=Trajectory(),
        config=config,
        environment=None,
        task=case["spec"],
        trial_dir=tmp_path,
        task_root=case["task"],
        wall_clock=3,
        tier="l2",
        fingerprint=fingerprint,
        errors=errors,
        primary={},
        auxiliary={},
        primary_verdict=TerminalStatus.PASS,
        status=TerminalStatus.PASS,
        reason=None,
    )
    assert errors == []
    primary, auxiliary = result["primary"], result["auxiliary"]
    assert primary["estimated_cost_usd"] == pytest.approx(54 / 1_000_000)
    assert primary["cost_complete"] is True
    assert primary["tokens"]["input_uncached"] == 10
    timing = auxiliary["tool_timing"]
    assert timing["native_knowledge"]["observed_union_sec"] == (0.5 if named_calls else 0)
    if requires_broker:
        assert primary["foreground_knowledge_queries_count"] is None
        assert primary["foreground_knowledge_explains_count"] is None
        assert primary["knowledge_query_sec"] is None
        assert primary["llm_and_exploration_sec"] is None
        assert auxiliary["knowledge_measurement"]["preview_calls"] is None
        assert auxiliary["knowledge_measurement"]["page_calls"] is None
        assert auxiliary["knowledge_measurement"]["observed_named_page_count_lower_bound"] == 0
        assert auxiliary["knowledge_measurement"]["observed_named_preview_count_lower_bound"] == 0
        assert auxiliary["knowledge_queries_count"] is None
        assert auxiliary["knowledge_explains_count"] is None
        assert auxiliary["knowledge_measurement"]["observed_named_query_count_lower_bound"] == int(
            named_calls
        )
        assert timing["knowledge"]["calls"] is None
        assert timing["knowledge"]["observed_union_sec"] is None
        assert timing["combined"]["observed_union_sec"] is None
        assert timing["knowledge"]["complete"] is False
        assert auxiliary["tool_timing_complete"] is False
    else:
        assert primary["foreground_knowledge_queries_count"] == 1
        assert primary["foreground_knowledge_explains_count"] == 1
        assert primary["knowledge_query_sec"] == 0.5
        assert primary["llm_and_exploration_sec"] == 2.5
    receipt = TrialReceipt(
        trial_id="private-broker",
        instance_id="task",
        repetition=1,
        tier="l2",
        ablation_group="G2",
        knowledge_gradient="analogical",
        task_digest="task",
        experiment_digest="experiment",
        environment_fingerprint=fingerprint,
        terminal_status="completed_pass",
        primary_metrics=dict(primary, resolved=True, reward=1.0),
        auxiliary_metrics=auxiliary,
        evidence="synthetic",
    )
    summary = summarize([receipt])
    observed = summary["knowledge_observations"]
    components = summarize_five_components([receipt])["knowledge"]
    assert summary["cost_per_resolved_task"] == pytest.approx(54 / 1_000_000)
    assert observed["observed_query_count_lower_bound"] == int(named_calls)
    assert observed["observed_explain_count_lower_bound"] == int(named_calls)
    assert observed["attempts_with_observed_queries"] == int(named_calls)
    if requires_broker:
        assert observed["state"] == "not_measured"
        assert observed["query_count"] is None
        assert observed["explain_count"] is None
        assert observed["query_count_coverage"]["missing_attempts"] == 1
        assert components["queries_total"] is None
        assert components["explains_total"] is None
        assert components["mean_knowledge_query_sec"] is None
    else:
        assert observed["query_count"] == components["queries_total"] == 1
        assert observed["explain_count"] == components["explains_total"] == 1
        unknown = receipt.model_copy(deep=True)
        unknown.primary_metrics.update(
            foreground_knowledge_queries_count=None,
            foreground_knowledge_explains_count=None,
        )
        mixed = summarize_five_components([receipt, unknown])["knowledge"]
        assert mixed["queries_total"] is None
        assert mixed["explains_total"] is None
        assert mixed["query_count_observed_attempts"] == 1


def test_scoring_timeout_is_recorded_and_does_not_raise(case, tmp_path, monkeypatch):
    from mindie_bench.runner import trial_finalize

    def boom(*args, **kwargs):
        raise TimeoutError("trajectory scoring timed out")

    monkeypatch.setattr(trial_finalize, "trajectory_metrics", boom)
    errors = []
    result = score_trial_trajectory(
        driver=CodexDriver(),
        gateway=None,
        result=None,
        trajectory=Trajectory(),
        config=case["config"],
        environment=None,
        task=case["spec"],
        trial_dir=tmp_path,
        task_root=case["task"],
        wall_clock=3,
        tier="l2",
        fingerprint={},
        errors=errors,
        primary={"resolved": True, "reward": 1.0},
        auxiliary={},
        primary_verdict=TerminalStatus.PASS,
        status=TerminalStatus.PASS,
        reason=None,
    )
    assert result["status"] is TerminalStatus.PASS
    assert result["primary"]["resolved"] is True
    assert any(error["stage"] == "scoring" and error["type"] == "TimeoutError" for error in errors)
