"""Differential tests for trusted, committed CPU controls. No candidate directories are loaded."""

import copy
import json
import runpy
from pathlib import Path

import pytest

PERFORMANCE = Path(__file__).resolve().parents[1] / "benchmarks/engineering/performance"
TASKS = ("rank-wait", "expert-prefill", "graph-memory")


@pytest.mark.tier0
@pytest.mark.parametrize("task", TASKS)
def test_performance_judges_separate_repairs_from_incomplete_fixes(task):
    root = PERFORMANCE / task
    assert sorted(p.name for p in (root / "public").iterdir() if p.is_file()) == [
        "instruction.md", "solution.py",
    ]
    judge = runpy.run_path(str(root / "judge.py"))
    verify = judge["verify"]
    cases = judge["cases"]()
    assert cases == judge["cases"]()
    assert len({json.dumps(c, sort_keys=True) for c in cases}) == len(cases)
    extra = [judge["_trace"](seed) for seed in range(1201, 1217)]
    assert not any(item in cases for item in extra)
    for variant in ("gold", "equivalent", "wrong", "partial", "public/solution"):
        solve = runpy.run_path(str(root / f"{variant}.py"))["solve"]
        success = 0
        reference = variant in {"gold", "equivalent"}
        for case in cases + (extra if reference else []):
            payload = copy.deepcopy(case)
            prediction = solve(payload)
            assert payload == case
            result = json.loads(json.dumps(prediction, allow_nan=False))
            accepted = verify(case, result)
            assert type(accepted) is bool
            if reference:
                assert accepted, (task, variant, case, result)
            success += accepted
        if not reference:
            assert success < len(cases)
            if variant == "partial":
                assert success > 0


@pytest.mark.tier0
@pytest.mark.parametrize("task", TASKS)
def test_performance_judges_require_exact_integer_results(task):
    root = PERFORMANCE / task
    judge = runpy.run_path(str(root / "judge.py"))
    verify = judge["verify"]
    sample = judge["cases"]()[0]
    prediction = runpy.run_path(str(root / "gold.py"))["solve"](sample)
    for malformed in (True, 0, None, [], {}, dict(prediction, extra=1)):
        assert not verify(sample, malformed)
    if task == "rank-wait":
        target, key = prediction["by_rank"]["a"], "busy_ns"
    elif task == "expert-prefill":
        target, key = prediction["move"], 0
    else:
        target, key = prediction, "batch"
    original = target[key]
    for invalid in (float(original), bool(original), float("nan"), float("inf"), str(original), None):
        target[key] = invalid
        assert not verify(sample, prediction)


@pytest.mark.tier0
def test_communication_wait_is_hidden_by_work_and_partial_traces_stay_uncertain():
    judge = runpy.run_path(str(PERFORMANCE / "rank-wait/judge.py"))
    case = judge["_pair"](
        judge["_card"]("a", [["collective", 0, 10, "tp", 7], ["compute", 1, 4]],
                       ["p", 0, 5], ["p", 2, 5], ["q", 0, 4], used=10),
        judge["_card"]("b", [["collective", 4, 7, "tp", 7], ["compute", -3, 4]], offset=3),
    )
    expected = judge["_expected"](case)
    assert expected["straggler"] == "b"
    assert expected["by_rank"]["a"] == {
        "compute_ns": 3, "comm_ns": 10, "busy_ns": 10, "overlap_ns": 3, "exposed_comm_ns": 7,
        "active_ns": 6, "wait_ns": 4, "unknown_ns": 0, "accounted_bytes": 11,
        "overreported_bytes": 1, "untracked_bytes": 0,
    }
    del case["ranks"][1]["events"][0]
    incomplete = judge["_expected"](case)
    assert incomplete["by_rank"]["a"]["unknown_ns"] == 7
    assert incomplete["candidates"] == ["a", "b"] and incomplete["straggler"] is None


@pytest.mark.tier0
def test_profitable_move_can_still_be_blocked_by_first_step_regression():
    judge = runpy.run_path(str(PERFORMANCE / "expert-prefill/judge.py"))
    steps = [dict(routes=[[6, 6, 0], [0, 0, 0]], base_us=[0, 0], slots=2)] + [
        dict(routes=[[10, 10, 0], [0, 0, 0]], base_us=[10, 0], slots=1) for _ in range(2)
    ]
    data = judge["_hot"](steps=steps, moves=[[0, 1, 5]], sla_us=16)
    plan = judge["_expected"](data)
    assert plan["baseline_us"] == [12, 30, 30]
    assert plan["move"] == [0, 1] and plan["gain_us"] == 2
    assert plan["decode_us"] == [16, 27, 27]
    assert judge["_expected"](dict(data, sla_us=15))["move"] is None


@pytest.mark.tier0
def test_a_graph_bucket_can_reopen_feasibility_above_an_unsafe_limit():
    judge = runpy.run_path(str(PERFORMANCE / "graph-memory/judge.py"))
    report = judge["_expected"](judge["_base"]())
    assert report == {
        "safe_ranges": [[1, 1], [3, 3]], "batch": 3,
        "at_limit": dict(order=[4], kv_blocks=8, p95_us=12, peak_bytes=[388], peak_stage=["capture/4"]),
    }
