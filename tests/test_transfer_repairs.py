"""Only trusted, in-repo controls are imported. Candidate execution belongs to the external judge."""

import copy
import json
import runpy
from pathlib import Path

import pytest

TRANSFER = Path(__file__).resolve().parents[1] / "benchmarks/engineering/transfer"
TASKS = ("kv-ownership", "route-inverse")


@pytest.mark.tier0
@pytest.mark.parametrize("task", TASKS)
def test_transfer_controls(task):
    root = TRANSFER / task
    assert sorted(p.name for p in (root / "public").iterdir()) == ["instruction.md", "solution.py"]
    judge = runpy.run_path(str(root / "judge.py"))
    verify, fixtures = judge["verify"], judge["cases"]()
    assert fixtures == judge["cases"]()
    assert len({json.dumps(c, sort_keys=True) for c in fixtures}) == len(fixtures)
    unseen = [judge["_trace"](seed) for seed in (*range(8001, 8017), 0, 2**31 - 1)]
    assert not any(c in fixtures for c in unseen)
    for role in ("gold", "equivalent", "wrong", "partial", "public/solution"):
        solve = runpy.run_path(str(root / f"{role}.py"))["solve"]
        correct = 0
        for case in fixtures:
            payload = copy.deepcopy(case)
            result = json.loads(json.dumps(solve(payload), allow_nan=False))
            assert payload == case
            ok = verify(case, result)
            assert type(ok) is bool
            correct += ok
        if role in ("gold", "equivalent"):
            assert correct == len(fixtures)
            for case in unseen:
                assert verify(case, json.loads(json.dumps(solve(copy.deepcopy(case)), allow_nan=False)))
        else:
            assert correct < len(fixtures)
            if role == "partial":
                assert correct > 0


@pytest.mark.tier0
@pytest.mark.parametrize("task", TASKS)
def test_transfer_judges_require_exact_nested_types(task):
    root = TRANSFER / task
    judge = runpy.run_path(str(root / "judge.py"))
    sample = judge["cases"]()[0]
    result = runpy.run_path(str(root / "gold.py"))["solve"](sample)
    for invalid in ([], True, 0, None, {}, dict(result, unrequested=0)):
        assert not judge["verify"](sample, invalid)
    row = result["frames"][0]["copies"][0] if task == "kv-ownership" else result["dropped"][0]
    assert row[0] == 0
    for invalid in (False, 0.0, "0", float("nan"), float("inf"), None):
        row[0] = invalid
        assert not judge["verify"](sample, result)


@pytest.mark.tier0
def test_kv_rotation_releases_unused_replicas_then_acked_pages_only():
    judge = runpy.run_path(str(TRANSFER / "kv-ownership/judge.py"))
    case = dict(heads=2, p_tp=4, d_tp=2, p_page=4, d_page=4, events=[
        judge["_open"]("p", 4, 3, 1, 5, [[1], [2], [3], [4]], [[20], [30]]),
        judge["_end"]("ack", "p", 4, 1),
        judge["_end"]("timeout", "p", 4),
    ])
    assert judge["_expected"](case) == {"frames": [
        dict(copies=[[0, 20, 1, 0, 1, 2, 1, 0, 2], [1, 30, 1, 0, 3, 4, 1, 0, 2]],
             released=[[0, 1], [2, 3]], pending=[["p", 4, [0, 1]]]),
        dict(copies=[], released=[[3, 4]], pending=[["p", 4, [0]]]),
        dict(copies=[], released=[[1, 2]], pending=[]),
    ]}


@pytest.mark.tier0
def test_kv_atomic_replacement_keeps_pages_shared_across_generations_and_requests():
    judge = runpy.run_path(str(TRANSFER / "kv-ownership/judge.py"))
    start, end = judge["_open"], judge["_end"]
    first = start("a", 1, 6, 0, 0, [[9, 7]], [[4, 2]])
    case = judge["_single"](
        first, start("b", 2, 3, 2, 0, [[9]], [[3]]),
        start("a", 3, 5, 2, 0, [[9, 1, 81]], [[2, 3, 72]]),
        end("ack", "a", 1, 0), end("cancel", "a", 3), first, end("timeout", "b", 2),
    )
    frames = judge["_expected"](case)["frames"]
    assert [f["released"] for f in frames] == [[], [], [[0, 7]], [], [[0, 1]], [], [[0, 9]]]
    assert frames[3]["pending"] == [["a", 3, [0]], ["b", 2, [0]]]
    assert frames[5] == dict(copies=[], released=[], pending=[["b", 2, [0]]])


@pytest.mark.tier0
def test_route_inversion_preserves_zero_packets_and_dropped_slot_numbers():
    judge = runpy.run_path(str(TRANSFER / "route-inverse/judge.py"))
    assert judge["_expected"](judge["_compact"]()) == {
        "returns": [[[[1], [0], [22]]]], "combined": [[[1], [24], [4]]],
        "dropped": [[0, 0, 0], [0, 0, 2]],
    }


@pytest.mark.tier0
def test_combine_rounds_once_after_all_packets_with_exact_signed_ties():
    judge = runpy.run_path(str(TRANSFER / "route-inverse/judge.py"))
    split = judge["_split"]
    exact = 2**55
    wide = split([1, 3, -1, -3], [1, -1, -1, 1], weights=(exact, 1), norm=2 * exact)
    ties = split([1, -1, 3, -3], [0, 0, 0, 0])
    assert judge["_expected"](wide)["combined"] == [[[1, 1, -1, -1]], []]
    assert judge["_expected"](ties)["combined"] == [[[0, 0, 2, -2]], []]
    assert judge["_expected"](split([1], [1]))["combined"] == [[[1]], []]
