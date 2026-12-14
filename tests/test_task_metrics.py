"""Check independent success, telemetry, cost and matched denominators."""

import json

import pytest

from mindie_bench.cli import main
from mindie_bench.io import read_json, write_json
from mindie_bench.scorer.acceptance import acceptance, tool_counts
from mindie_bench.scorer.study import study

SUCCESS, FAIL = "completed_pass", "completed_fail"
HOST = "agy"


def matrix(root, tasks, stamp="one"):
    plan = {
        "agent": "fixed", "version": {HOST: {"model": "model", "effort": "xhigh"}},
        "bindings": {task: {"kind": "field", "budget": 30, "oracle": task, "judge": "judge"} for task in tasks},
        "schedule": {HOST: [[task, group] for task in tasks for group in ("G0", "G2")]},
        "seed_sha256": stamp,
    }
    write_json(root / "plan.json", plan)
    return plan


def events(rpc=1, *, tool="kb_query", **values):
    attrs = dict(peer=1, rpc=rpc, tool=tool)
    result = dict(kind="receipt", **attrs, op_id=f"op-{rpc}", valid_rpc=True, error=False,
                  effect_state="completed", schema="mindie-kb-query-result/3")
    return [dict(kind="call", **attrs), {**result, **values}]


def record(root, task, group, status, *, time=10, calls=(), timeout=False, tokens=100):
    plan = read_json(root / "plan.json")
    work = root / f"{HOST}-{task}-{group}"
    verdict = dict(terminal_status=status, result=dict(reward=float(status == SUCCESS)),
                   judge_sha256="judge", oracle_sha256=task, source_sha256="solution",
                   seed_sha256=plan["seed_sha256"])
    write_json(work / "verdict.json", verdict)
    summary = tool_counts(HOST, group, calls)
    write_json(work / "result.json", dict(
        host=HOST, tid=task, group=group, status=status, solution="solution", version=plan["version"],
        budget=30, admission=plan["bindings"][task], model_started=True, seconds=time,
        agent=plan["agent"], reasons=["wall_deadline"] if timeout else [], verifier=verdict["result"],
        native=dict(reported_input_tokens=tokens, reported_cache_read_tokens=35, output_tokens=20),
        tools=dict(calls=summary.total, successful=summary.successful),
    ))
    (work / "tools.json").write_text(json.dumps(calls))
    return work


def test_host_echo_must_match_the_frozen_model_and_effort_for_a_valid_submission(tmp_path):
    matrix(tmp_path, ["service"])
    receipt = record(tmp_path, "service", "G0", SUCCESS) / "result.json"
    raw = read_json(receipt)
    for model, effort in [("other", "xhigh"), ("model", "low")]:
        raw["native"].update(reported_model=model, thought_level=effort)
        write_json(receipt, raw)
        with pytest.raises(ValueError, match="host reported"):
            acceptance([tmp_path])
    raw["native"].update(reported_model="model", thought_level="xhigh")
    write_json(receipt, raw)
    row = acceptance([tmp_path])["rows"][0]
    assert row["deployment"] == {"reported_model": 1, "reported_effort": 1, "policy_bound": 0}
    raw["native"]["reported_model"] = "wrong"
    write_json(receipt, dict(raw, status="infra_failed", reasons=["wrong_model"]))
    assert acceptance([tmp_path])["rows"][0]["infra_failed"] == 1


def test_dsh_policy_is_distinct_from_an_echo_and_must_match_across_arms(tmp_path, monkeypatch):
    monkeypatch.setitem(globals(), "HOST", "dsh")
    matrix(tmp_path, ["service"])
    for group in ("G0", "G2"):
        receipt = record(tmp_path, "service", group, SUCCESS) / "result.json"
        raw = read_json(receipt)
        raw.update(policy_model="model", model_config_sha256="a" * 64)
        write_json(receipt, raw)
    row = acceptance([tmp_path])["rows"][1]
    assert row["deployment"] == {"reported_model": 0, "reported_effort": 0, "policy_bound": 1}
    for model, digest in [("other", "a" * 64), ("model", "a" * 63), ("model", None), (None, "a" * 64)]:
        write_json(receipt, dict(raw, policy_model=model, model_config_sha256=digest))
        with pytest.raises(ValueError, match="effective model policy"):
            acceptance([tmp_path])
    write_json(receipt, dict(raw, model_config_sha256="b" * 64))
    with pytest.raises(ValueError, match="configuration changed"):
        acceptance([tmp_path])


def test_matched_denominators_and_telemetry_do_not_override_outcomes(tmp_path):
    matrix(tmp_path, ["win", "loss", "tie", "missing", "partial", "infra"])
    record(tmp_path, "win", "G0", FAIL)
    record(tmp_path, "win", "G2", SUCCESS)
    record(tmp_path, "loss", "G0", SUCCESS)
    record(tmp_path, "loss", "G2", FAIL, calls=events())
    record(tmp_path, "tie", "G0", SUCCESS, time=25)
    record(tmp_path, "tie", "G2", SUCCESS, time=15, calls=events(2, error=True))
    record(tmp_path, "missing", "G0", SUCCESS)
    write_json(tmp_path / f"{HOST}-partial-G0/started.json", {})
    t = record(tmp_path, "partial", "G2", "unknown", timeout=True, tokens=None)
    snapshots = [{"_meta": {"antigravity": {"turnUsage": dict(totalTokens=v, outputTokens=4, cachedReadTokens=3)}}}
                 for v in (15, 50)]
    write_json(t / "agy.json", dict(usage_updates=snapshots))
    record(tmp_path, "infra", "G2", "infra_failed")
    a, b = acceptance([tmp_path])["rows"]
    assert a["planned"] == b["planned"] == 6
    assert a["tools"]["success_rate"] is None
    assert a["unknown"] == 1 and a["blocked"] == 1
    assert b["valid"] == 3 and b["success_rate"] == pytest.approx(2/3)
    assert b["completed_pass"] == 2 and b["timeouts"] == 1 and b["infra_failed"] == b["blocked"] == 1
    assert b["paired"]["valid"] == 3 and b["paired"]["both_passed"] == 1
    assert [b["paired"][k] for k in ("wins", "losses", "ties", "net_success")] == [1, 1, 1, 0]
    assert b["paired"]["treatment_seconds"]["mean"] == 15
    assert b["tools"]["calls"] == 2 and b["tools"]["success_rate"] == 0.5
    assert b["usage"]["input_including_cache"] == 446 and b["usage"]["output"] == 84
    assert b["usage"]["cache_read"] == 143
    assert b["usage"]["lower_bound"] and b["usage"]["tokens_per_success"] is None


def test_pre_submission_quota_preserves_file_verdict_costs_and_pair_denominators(tmp_path):
    warning = "⚠ Individual quota reached. Please upgrade your subscription to increase your limits. Resets in 1h32m35s."
    matrix(tmp_path, ["finish", "partial", "empty"])
    for name, status in zip(("finish", "partial", "empty"), (SUCCESS, SUCCESS, FAIL), strict=True):
        record(tmp_path, name, "G0", FAIL)
        work = record(tmp_path, name, "G2", status, calls=events())
        text = f"Received {warning}" if name == "finish" else f"\n{warning}\n"
        write_json(work / "agy.json", dict(answer=text, stop_reason="end_turn"))
    result = acceptance([tmp_path])
    treatment = result["rows"][1]
    assert treatment["planned"] == 3 and treatment["started"] == 3 and treatment["valid"] == 1
    assert treatment["completed_pass"] == treatment["paired"]["wins"] == treatment["paired"]["valid"] == 1
    assert treatment["infra_failed"] == treatment["provider_quota"] == 2
    assert treatment["interrupted_statuses"] == {SUCCESS: 1, FAIL: 1}
    assert treatment["usage"]["input_including_cache"] == 300 and treatment["tools"]["successful"] == 3
    assert treatment["all_repetitions_passed"] == 1
    cell = next(c for c in result["cells"] if c["group"] == "G2" and c["tid"] == "partial")
    assert cell["status"] == SUCCESS and cell["quota_retry_seconds"] == 5555
    assert read_json(tmp_path / "agy-partial-G2/verdict.json")["terminal_status"] == SUCCESS


def test_partial_native_step_cost_is_a_lower_bound_even_with_numeric_counters(tmp_path):
    matrix(tmp_path, ["meter"])
    record(tmp_path, "meter", "G0", SUCCESS)
    work = record(tmp_path, "meter", "G2", SUCCESS)
    rec = read_json(work / "result.json")
    rec["native"]["usage_incomplete"] = True
    (work / "result.json").write_text(json.dumps(rec), encoding="utf-8")
    row = acceptance([tmp_path])["rows"][1]
    assert row["usage"]["input_including_cache"] == 100 and row["usage"]["output"] == 20
    assert row["usage"]["lower_bound"] and row["usage"]["complete"] == 0
    assert row["usage"]["tokens_per_success"] is None
    assert row["paired"]["both_passed"] == 1 and row["paired"]["both_passed_tokens"]["observed"] == 0
    assert row["paired"]["valid_tokens"] == {"observed": 0, "baseline": None, "treatment": None}


def test_matched_costs_include_losses_and_exclude_unmatched_calls(tmp_path):
    matrix(tmp_path, ["win", "loss", "solo"])
    record(tmp_path, "win", "G0", FAIL, tokens=75)
    record(tmp_path, "win", "G2", SUCCESS, tokens=150,
           calls=events() + events(2, tool="remote_list_dir", error=True, effect_state="not_applied"))
    record(tmp_path, "loss", "G0", SUCCESS, tokens=225)
    record(tmp_path, "loss", "G2", FAIL, tokens=50)
    record(tmp_path, "solo", "G2", SUCCESS, calls=events(3, tool="remote_read_file"))
    row = acceptance([tmp_path])["rows"][1]
    paired = row["paired"]
    assert row["completed_pass"] == 2 and row["tools"]["non_knowledge_success_rate"] == 0.5
    assert paired["baseline"]["completed_pass"] == paired["treatment"]["completed_pass"] == 1
    assert paired["baseline"]["tools"]["knowledge_success_rate"] is None
    assert paired["valid_tokens"] == {"observed": 2, "baseline": 340, "treatment": 240}
    assert paired["both_passed_tokens"] == {"observed": 0, "baseline": None, "treatment": None}
    calls = paired["treatment"]["tools"]
    assert calls["session_rate"] == calls["success_rate"] == 0.5
    assert calls["knowledge"] == calls["knowledge_successful"] == calls["knowledge_success_rate"] == 1
    assert calls["non_knowledge"] == 1 and calls["non_knowledge_successful"] == calls["non_knowledge_success_rate"] == 0


def test_quota_after_activity_keeps_metering_and_requires_a_bound_host_notice(tmp_path):
    matrix(tmp_path, ["limit"])
    work = record(tmp_path, "limit", "G2", "infra_failed", time=130)
    raw = read_json(work / "result.json")
    raw["native"].update(host_error="quota_exhausted", retry_after_seconds=75)
    (work / "result.json").write_text(json.dumps(raw), encoding="utf-8")
    row = acceptance([tmp_path])["rows"][1]
    assert row["provider_quota"] == row["infra_failed"] == 1 and row["valid"] == 0
    assert row["usage"]["input_including_cache"] == 100
    raw["native"]["retry_after_seconds"] = True
    (work / "result.json").write_text(json.dumps(raw), encoding="utf-8")
    assert acceptance([tmp_path])["rows"][1]["provider_quota"] == 0


def test_tool_counts_require_a_unique_completed_correlated_receipt():
    good = events()
    all_events = [
        good[1], *good, good[1], *events(2, error=True), *events(3, effect_state="unknown"),
        *events(4, schema="unrecognized"), *events(5, op_id="op-1"), *events(6, valid_rpc=False),
        *events(7, tool="remote_read_file", schema=None), events(8)[0], dict(events(8)[1], peer=9),
    ]
    counts = tool_counts(HOST, "G2", all_events)
    assert (counts.total, counts.successful, counts.knowledge, counts.knowledge_successful) == (8, 2, 7, 1)
    assert tool_counts(HOST, "G1", good).successful == 0
    assert tool_counts(HOST, "G0", good).successful == 0
    with pytest.raises(ValueError, match="ambiguous"):
        tool_counts(HOST, "G2", [good[0], good[0]])


@pytest.mark.parametrize("field,bad", [("rpc", True), ("rpc", 1.0), ("peer", True), ("peer", 1.0),
                                       ("tool", None), ("tool", " "), ("rpc", None), ("rpc", "")])
def test_invalid_rpc_identity_cannot_credit_a_call_or_change_a_verdict(tmp_path, field, bad):
    call, receipt = events()
    result = tool_counts(HOST, "G2", [call, {**receipt, field: bad}])
    assert result.total == 1 and result.successful == 0
    matrix(tmp_path, ["trial"])
    folder = record(tmp_path, "trial", "G2", SUCCESS)
    (folder / "tools.json").write_text(json.dumps([{**call, field: bad}, receipt]))
    report = acceptance([tmp_path])
    assert "invalid_tool_events" in report["cells"][1]["warnings"]
    assert report["rows"][1]["completed_pass"] == 1
    assert report["rows"][1]["tools"]["session_rate"] is None


def test_string_ids_stay_distinct_and_integral_summary_counts_are_required(tmp_path):
    first, second = events(1), events("1", op_id="string-id")
    both = [first[0], second[0], second[1], first[1]]
    assert tool_counts(HOST, "G2", both).successful == 2
    matrix(tmp_path, ["one"])
    folder = record(tmp_path, "one", "G2", SUCCESS, calls=first)
    result = read_json(folder / "result.json")
    result["tools"]["successful"] = True
    write_json(folder / "result.json", result)
    report = acceptance([tmp_path])
    assert "tool_summary_mismatch" in report["cells"][1]["warnings"]
    assert report["rows"][1]["tools"]["successful"] == 1


def test_repetition_requires_the_same_tool_exposure(tmp_path):
    roots = [tmp_path / name for name in ("one", "two")]
    for root, mode in zip(roots, ("readonly", "all"), strict=True):
        plan = matrix(root, ["task"], root.name)
        write_json(root / "plan.json", dict(plan, exposure=mode))
    with pytest.raises(ValueError, match="different experiments"):
        acceptance(roots)


def test_projected_catalog_never_credits_an_unavailable_operation(tmp_path):
    plan = matrix(tmp_path, ["trial"])
    write_json(tmp_path / "plan.json", dict(plan, exposure="readonly-catalog-1"))
    record(tmp_path, "trial", "G2", SUCCESS,
           calls=events(1, tool="remote_read_file") + events(2, tool="remote_write_file"))
    report = acceptance([tmp_path])
    tools = report["rows"][1]["tools"]
    assert tools["calls"] == 2 and tools["non_knowledge_successful"] == 1
    assert "tool_summary_mismatch" in report["cells"][1]["warnings"]
    assert report["rows"][1]["completed_pass"] == 1


def test_repetitions_include_all_costs_without_double_counting_cached_input(tmp_path):
    roots = [tmp_path / str(i) for i in range(2)]
    for i, root in enumerate(roots):
        matrix(root, ["a"], str(i))
        record(root, "a", "G0", SUCCESS)
        record(root, "a", "G2", SUCCESS if i else FAIL)
    report = tmp_path / "metrics.json"
    assert main(["task-metrics", "--input", str(roots[0]), "--input", str(roots[1]), "--output", str(report)]) == 0
    metrics = read_json(report)["rows"][1]
    assert metrics["usage"]["tokens_per_success"] == 240
    assert metrics["paired"]["losses"] == 1 and metrics["paired"]["net_success"] == -1
    with pytest.raises(ValueError, match="duplicate"):
        acceptance([roots[0], roots[0]])
    write_json(roots[0] / "plan.json", dict(read_json(roots[0] / "plan.json"), feed_sha256="other"))
    with pytest.raises(ValueError, match="different experiments"):
        acceptance(roots)


def test_explanation_transport_success_is_distinct_from_receiving_a_body(tmp_path):
    def explain(rpc, **values):
        return events(rpc, tool="kb_explain", schema="mindie-kb-explain-result/3", **values)

    matrix(tmp_path, ["a"])
    calls = (explain(1, spill=False, has_body=True) + explain(2, spill=True, has_body=True)
             + explain(3, spill=False, has_body=False) + explain(4, error=True, has_body=True)
             + explain(5)[:1] + events(6, has_body=True))
    d = record(tmp_path, "a", "G2", SUCCESS, calls=calls)
    tools = acceptance([tmp_path])["rows"][1]["tools"]
    assert tools["successful"] == 4 and tools["calls"] == 6
    assert tools["explain"] == dict(calls=5, successful=3, inline=1, prerequisite_only=0, spills=1, metadata_only=1,
                                    missing=0, inline_rate=0.2)
    write_json(d / "tools.json", calls + explain(7))
    result = acceptance([tmp_path])["rows"][1]
    assert result["completed_pass"] == 1
    assert result["tools"]["explain"]["missing"] == 1
    assert result["tools"]["explain"]["inline_rate"] is None


def test_prerequisite_pages_are_useful_but_cannot_claim_target_delivery(tmp_path):
    matrix(tmp_path, ["a"])
    calls = []
    for i, (target, spill) in enumerate([(False, False), (True, False), (False, True)]):
        calls.extend(events(i, tool="kb_explain", schema="mindie-kb-explain-result/3",
                            has_body=target, requires_body=True, spill=spill))
    record(tmp_path, "a", "G2", FAIL, calls=calls)
    row = acceptance([tmp_path])["rows"][1]
    assert row["completed_fail"] == 1
    assert row["tools"]["explain"] == dict(calls=3, successful=3, inline=1, prerequisite_only=1, spills=1,
                                           metadata_only=0, missing=0, inline_rate=1 / 3)


def test_incomplete_auxiliary_data_preserves_verified_result(tmp_path):
    matrix(tmp_path, ["a"])
    d = record(tmp_path, "a", "G2", SUCCESS)
    (d / "tools.json").unlink()
    row = acceptance([tmp_path])["rows"][1]
    assert row["completed_pass"] == 1 and row["tools"]["missing"] == 1
    assert row["tools"]["success_rate"] is None
    p = d / "verdict.json"
    write_json(p, dict(read_json(p), source_sha256="stale"))
    with pytest.raises(ValueError, match="verdict differs"):
        acceptance([tmp_path])


def test_recheck_requires_every_completed_patch_and_preserves_first_cost(tmp_path):
    plan = matrix(tmp_path, ["a"])
    binding = dict(kind="l2", instance_id="a", base="commit", oracle="v1", oracle_sha256="old", timeout=30)
    plan["bindings"]["a"] = binding
    write_json(tmp_path / "plan.json", plan)
    bundle = tmp_path / "corrected"
    write_json(bundle / "binding.json", dict(previous=binding, sha256="v2", oracle_sha256="new"))
    for group in ("G0", "G2"):
        d = record(tmp_path, "a", group, FAIL)
        initial = dict(terminal_status=FAIL, patch_sha256=group, source_commit="commit", task_sha256="v1",
                       oracle_sha256="old", result=dict(oracle_status="intact", reward=0))
        write_json(d / "verdict.json", {"proof": initial})
        write_json(d / "result.json", dict(read_json(d / "result.json"), patch_sha256=group, verifier=initial["result"]))
        if group == "G2":
            with pytest.raises(FileNotFoundError):
                acceptance([tmp_path], rechecks=[bundle])
        new = dict(initial, task_sha256="v2", oracle_sha256="new", terminal_status=SUCCESS,
                   result=dict(oracle_status="intact", reward=1))
        write_json(bundle / (d.name + ".json"), new)
    result = acceptance([tmp_path], rechecks=[bundle])
    assert all(c["status"] == SUCCESS and c["initial_verdict"] == FAIL for c in result["cells"])
    assert all(r["usage"]["tokens_per_success"] == 120 for r in result["rows"])
    write_json(bundle / (d.name + ".json"), dict(new, patch_sha256="replacement"))
    with pytest.raises(ValueError, match="verdict differs"):
        acceptance([tmp_path], rechecks=[bundle])


def frozen_study(root):
    bank = dict(schema="mindie-bench/task-plan/1", manifest_sha256="bank", bindings={}, lanes=[],
                scenarios={"cold": "functional", "regression": "accuracy", "live": "performance"})
    roots = []
    for i, task in enumerate(("cold", "regression", "regression")):
        folder = root / str(i)
        roots.append(folder)
        plan = matrix(folder, [task], str(i))
        plan.update(skills={HOST: "skill"}, exposure="native", source="rev", feed_sha256="kb", bank="bank")
        if not i:
            plan["bindings"][task] = dict(kind="l2", instance_id=task, base="head", timeout=30)
        elif i == 2:
            plan["schedule"][HOST].reverse()
        write_json(folder / "plan.json", plan)
        bank["bindings"].update(plan["bindings"])
        schedule = {**plan["schedule"], "dsh": plan["schedule"][HOST]}
        bank["lanes"].append(dict(kind="replay" if i else "repository", repetition=i or 1, schedule=schedule))
        if not i:
            continue
        for group in ("G0", "G2"):
            success = i == 1 or group == "G2"
            d = record(folder, task, group, SUCCESS if success else FAIL, tokens=i * 100)
            write_json(d / "result.json", dict(read_json(d / "result.json"),
                       mount="none" if group == "G0" else "all", skill_sha256=None if group == "G0" else "skill"))
    bank["lanes"].append(dict(kind="hardware", repetition=1, schedule={HOST: [["live", "G2"]]}))
    return bank, roots


def test_study_excludes_hardware_and_pairs_by_original_seed(tmp_path):
    bank, roots = frozen_study(tmp_path)
    spec, output = tmp_path / "plan.json", tmp_path / "report.json"
    write_json(spec, bank)
    args = [arg for folder in roots for arg in ("--input", str(folder))]
    assert main(["task-metrics", "--plan", str(spec), "--host", HOST, *args, "--output", str(output)]) == 0
    result = read_json(output)
    g0, g2 = result["rows"]
    assert (g2["planned"], g2["blocked"], g2["valid"], g2["completed_pass"]) == (3, 1, 2, 2)
    assert (g2["distinct_tasks"], g2["all_repetitions_passed"], g0["all_repetitions_passed"]) == (2, 1, 0)
    assert g2["paired"]["both_passed_tokens"] == {"observed": 1, "baseline": 120, "treatment": 120}
    assert g2["paired"]["valid"] == 2 and g2["paired"]["net_success"] == 1
    assert result["tasks"]["cold"][0]["blocked"] == result["populations"]["repository"][0]["planned"] == 1
    assert result["scenarios"]["performance"] == [] and result["separate_hardware"] == [{HOST: [["live", "G2"]]}]


def test_study_rejects_unplanned_exposure_coverage_order_and_seed_reuse(tmp_path):
    bank, roots = frozen_study(tmp_path)
    with pytest.raises(ValueError, match="every non-hardware"):
        study(bank, roots[1:], host=HOST)
    with pytest.raises(ValueError, match="host order"):
        study(bank, roots)
    with pytest.raises(ValueError, match="host order"):
        study(bank, roots[::-1], host=HOST)
    path = roots[2] / "plan.json"
    original = read_json(path)
    for key, value, error in (("seed_sha256", "1", "reused"), ("feed_sha256", "other", "changed product"),
                              ("bindings", {}, "original tasks"), ("exposure", "all", "changed product")):
        write_json(path, {**original, key: value})
        with pytest.raises(ValueError, match=error):
            study(bank, roots, host=HOST)
    write_json(path, original)
    receipt = roots[2] / f"{HOST}-regression-G0" / "result.json"
    write_json(receipt, dict(read_json(receipt), mount="all"))
    with pytest.raises(ValueError, match="exposure"):
        study(bank, roots, host=HOST)
