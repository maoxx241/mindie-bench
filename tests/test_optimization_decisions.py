"""Compare trusted calibration arms with independent decisions and small hand-derived cases."""

import copy
import json
import runpy
from pathlib import Path

import pytest

OPTIMIZATION = Path(__file__).resolve().parents[1] / "benchmarks/engineering/optimization"
TASKS = ("pd-frontier", "holdout", "search-pools")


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


@pytest.mark.tier0
def test_abba_uses_cycles_and_an_exact_noise_dead_band():
    judge = runpy.run_path(str(OPTIMIZATION / "holdout/judge.py"))
    expected = judge["_expected"]
    assert expected(judge["_steady"](4))["decision"] == "keep"
    case = judge["_steady"](5)
    report = expected(case)
    assert report["decision"] == "adopt"
    assert report["metrics"] == {
        "threshold": [51, 50], "pooled": [6, 5], "wins": 5, "losses": 0, "ties": 0,
        "p_up": [1, 32], "p_down": [1, 1], "mixed": [1, 1], "single": [1, 1],
        "ttft": [1, 1], "tpot": [1, 1],
    }
    report["metrics"]["p_up"][0] = True
    assert not judge["verify"](case, report)
    case["aa_us"] = [[100, 120]]
    tie = expected(case)
    assert tie["decision"] == "keep"
    assert tie["metrics"]["ties"] == 5
    assert tie["metrics"]["p_up"] == tie["metrics"]["p_down"] == [1, 1]


@pytest.mark.tier0
def test_abba_signs_do_not_mask_the_pooled_loss_and_guard_regressions():
    judge = runpy.run_path(str(OPTIMIZATION / "holdout/judge.py"))
    expected = judge["_expected"]
    example = expected(judge["_masked"]())
    assert example["metrics"]["p_up"] == [9, 256]
    assert example["metrics"]["pooled"] == [48, 185]
    assert example["decision"] == "keep"
    assert expected(judge["_edges"](2, 80, 109))["decision"] == "reject"
    assert expected(judge["_edges"](2, 94, 96))["decision"] == "adopt"
    assert expected(judge["_edges"](4, 110, 111))["decision"] == "reject"


@pytest.mark.tier0
def test_abba_never_silently_retries_business_failures_or_drops_incomplete_pairs():
    judge = runpy.run_path(str(OPTIMIZATION / "holdout/judge.py"))
    expected = judge["_expected"]
    cases = judge["_corrupt"]
    assert expected(cases("mixed")) == dict(
        decision="blocked", metrics=None, invalid=[[0, 0], [1, 0]], failed=[[2, 1]], retried=[[2, 1]]
    )
    assert expected(cases("failed")) == dict(
        decision="reject", metrics=None, failed=[[1, 0], [3, 0]], retried=[[3, 0]], invalid=[]
    )
    assert expected(cases("recovered"))["invalid"] == [[1, 0]]
    recovered = expected(cases("retry"))
    assert recovered["decision"] == "adopt" and recovered["retried"] == [[1, 0], [2, 0]]


@pytest.mark.tier0
def test_pool_deployment_needs_shared_build_reuse_and_half_open_communication():
    judge = runpy.run_path(str(OPTIMIZATION / "search-pools/judge.py"))
    fixture, expected = judge["_combo"], judge["_expected"]
    result = expected(fixture())
    assert result == {
        "feasible": 4, "best_count": 1,
        "plan": dict(choices=[["east", "one"], ["west", "one"]], cost_s=6, peaks=[[6, 6, 8]],
                     tokens=[220, 220], ratio=[11, 5], limiting=[0, 1]),
    }
    for sample in (fixture(shift=4), fixture(shared=False), fixture(budget=5)):
        answer = expected(sample)
        assert answer["feasible"] == 3
        assert answer["plan"]["choices"] == [["west", "two"]]
    result["plan"]["limiting"][0] = False
    assert not judge["verify"](fixture(), result)


@pytest.mark.tier0
def test_pool_all_optimal_plans_are_admitted_and_near_miss_is_rejected():
    judge = runpy.run_path(str(OPTIMIZATION / "search-pools/judge.py"))
    sample = judge["_compete"](([110, 150], 2), ([150, 110], 2), ([110, 149], 1))
    answers = judge["_answers"](sample)
    assert len(answers) == 2
    assert {a["plan"]["choices"][0][1] for a in answers} == {"cfg-0", "cfg-1"}
    assert all(a["feasible"] == 3 and a["best_count"] == 2 for a in answers)
    assert all(judge["verify"](sample, a) for a in answers)
    miss = answers[0]
    miss["plan"].update(choices=[["bank", "cfg-2"]], cost_s=3, tokens=[110, 149], limiting=[0])
    assert not judge["verify"](sample, miss)


@pytest.mark.tier0
def test_pool_limits_apply_per_stage_per_die_and_to_joint_rates():
    judge = runpy.run_path(str(OPTIMIZATION / "search-pools/judge.py"))
    expected = judge["_expected"]
    empty = dict(plan=None, feasible=0, best_count=0)
    assert expected(judge["_memory"]("all-fit"))["feasible"] == 1
    for key in ("sla", "capture", "replay"):
        assert expected(judge["_memory"](key)) == empty
    # Each direction can carry six independently. Twelve together exceed the joint limit of ten.
    assert expected(judge["_wire"]((0, 4, 4, 2), (3, 7, 2, 4))) == empty
    exact = 2**55
    case = judge["_compete"](([exact, 5], 1), ([exact + 1, 2], 2), baseline=(exact, 1))
    assert expected(case)["plan"]["choices"] == [["bank", "cfg-1"]]
