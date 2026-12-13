"""Compare trusted calibration arms with independent decisions and small hand-derived cases."""

import copy
import json
import runpy
from pathlib import Path

import pytest

OPTIMIZATION = Path(__file__).resolve().parents[1] / "benchmarks/engineering/optimization"
TASKS = ("pd-frontier",)


@pytest.mark.tier0
@pytest.mark.parametrize("task", TASKS)
def test_decision_controls_accept_equivalent_solutions_and_reject_incomplete_ones(task):
    root = OPTIMIZATION / task
    assert sorted(p.name for p in (root / "public").iterdir()) == ["instruction.md", "solution.py"]
    judge = runpy.run_path(str(root / "judge.py"))
    cases, verify = judge["cases"](), judge["verify"]
    assert cases == judge["cases"]()
    assert len({json.dumps(c, sort_keys=True) for c in cases}) == len(cases)
    other = [judge["_trace"](seed) for seed in (*range(9901, 9917), 0, 2**31 - 1)]
    assert not any(case in cases for case in other)
    for variant in ("gold", "equivalent", "partial", "wrong", "public/solution"):
        solve = runpy.run_path(str(root / f"{variant}.py"))["solve"]
        reference = variant in ("gold", "equivalent")
        correct = 0
        for case in cases + (other if reference else []):
            payload = copy.deepcopy(case)
            answer = json.loads(json.dumps(solve(payload), allow_nan=False))
            assert payload == case
            ok = verify(case, answer)
            assert type(ok) is bool
            if reference:
                assert ok, (variant, case, answer)
            correct += ok
        if not reference:
            assert correct < len(cases)
            if variant == "partial":
                assert correct > 0


@pytest.mark.tier0
def test_pd_reassembly_ignores_late_retransmission_and_counts_idle_physical_cards():
    judge = runpy.run_path(str(OPTIMIZATION / "pd-frontier/judge.py"))
    case = judge["_resend"]()
    expected = {
        "invalid": [], "frontier": ["test"], "selected": "test",
        "profiles": {"test": {
            "tokens": 7, "cards": 2, "wall_us": 13,
            "p95_first_us": 5, "p95_tpot_us": [3, 2], "tps": [3500000, 13],
        }},
    }
    assert judge["verify"](case, expected)
    for wrong in (True, 2.0, "2", float("inf"), None):
        expected["profiles"]["test"]["cards"] = wrong
        assert not judge["verify"](case, expected)


@pytest.mark.tier0
def test_pd_equal_points_survive_the_frontier_and_card_tie_breaks_before_name():
    judge = runpy.run_path(str(OPTIMIZATION / "pd-frontier/judge.py"))
    a = judge["_single"]("aa", 1, 5, lease=(1, 2))
    b = judge["_single"]("bb", 1, 5, ready=5)
    c = judge["_single"]("cc", 2, 10, ready=1)
    case = judge["_set"]([{"q": [2, 5]}], a, b, c)
    answer = judge["_expected"](case)
    assert answer["frontier"] == ["aa", "bb"]
    assert answer["selected"] == "bb"
    case["tpot_limit_us"] = 1
    assert judge["_expected"](case)["selected"] is None


@pytest.mark.tier0
def test_pd_p95_is_pooled_nearest_rank():
    judge = runpy.run_path(str(OPTIMIZATION / "pd-frontier/judge.py"))
    assert judge["_expected"](judge["_tail"](19))["selected"] is None
    assert judge["_expected"](judge["_tail"](20))["selected"] == "tail"
