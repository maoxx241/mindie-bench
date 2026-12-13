"""Independent workload calibration for the two scaling incidents."""

from __future__ import annotations

import copy
import json
import random
import re
import runpy
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / "benchmarks/engineering/field"
PROMPTS = {
    "service-55": "为什么加了一倍的卡，性能反而下降了？",
    "service-16": "这个模型跑得有点慢，帮我看看还能提多少。",
}


def load(name, source):
    return runpy.run_path(str(ROOT / name / (source + ".py")))


def traffic(name):
    return json.loads((ROOT / name / "public/traffic.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", PROMPTS)
def test_evidence_is_pinned_outside_the_replay(name):
    public = ROOT / name / "public"
    assert {p.name for p in public.iterdir() if p.is_file()} == {
        "instruction.md",
        "service.py",
        "solution.py",
        "traffic.json",
    }
    assert (public / "instruction.md").read_text(encoding="utf-8").strip() == PROMPTS[name]
    exposed = "\n".join(p.read_text(encoding="utf-8") for p in public.iterdir() if p.is_file())
    assert all(x not in exposed for x in ("kb_query", "kb_explain", "mindie://", "judge.py", "gold.py"))
    mapping = json.loads((ROOT / name / "evidence.json").read_text(encoding="utf-8"))["tasks"]
    assert set(mapping) == {name}
    assert len({r["ref"] for r in mapping[name]}) >= 2
    for unit in mapping[name]:
        assert re.fullmatch(r"mindie://[a-z0-9-]+(?:/[a-z0-9-]+)+@[1-9][0-9]*", unit["ref"])
        assert re.fullmatch(r"[a-f0-9]{64}", unit["sha256"])
        assert 1 <= unit["lines"][0] <= unit["lines"][1] and unit["anchor"] and unit["check"]
        assert unit["ref"].split("/")[-1].split("@")[0] not in exposed


@pytest.mark.parametrize("name", PROMPTS)
def test_public_service_replays_original_and_patch_with_independent_observations(name, tmp_path):
    directory = shutil.copytree(ROOT / name / "public", tmp_path / "service")
    events = traffic(name)
    judge = load(name, "judge")
    assert all(e["input"] not in judge["cases"]() for e in events)

    def replay(*args, stdin=None):
        out = subprocess.run(
            [sys.executable, "-E", "-B", "service.py", *args],
            input=stdin,
            text=True,
            check=True,
            cwd=directory,
            capture_output=True,
            timeout=10,
        )
        return [json.loads(s) for s in out.stdout.splitlines()]

    untouched = replay()
    assert replay("--stdin", stdin=json.dumps(events[::-1])) == untouched[::-1]
    capture = "recorded_control" if name == "service-16" else "recorded_client_window"
    field = "proposal" if name == "service-16" else "recommendation"
    assert [row[capture] for row in untouched] == [e["capture"] for e in events]
    assert [judge["verify"](e["input"], r[field]) for e, r in zip(events, untouched)] == [True, False]
    for arm in ("gold", "equivalent"):
        shutil.copyfile(ROOT / name / (arm + ".py"), directory / "solution.py")
        fixed = replay()
        assert fixed != untouched
        assert [r[capture] for r in fixed] == [r[capture] for r in untouched]
        assert all(judge["verify"](e["input"], r[field]) for e, r in zip(events, fixed))


@pytest.mark.parametrize("name", PROMPTS)
def test_fixed_and_fresh_workloads(name):
    judge = load(name, "judge")
    arms = {
        key: load(name, key)["solve"]
        for key in ("public/solution", "wrong", "partial", "gold", "equivalent")
    }
    fixed = judge["cases"]()
    rng = random.Random(14121655)
    seeds = rng.sample(range(1 << 31), 72)
    private = [judge["_trace"](s) for s in seeds]
    assert private == [judge["_trace"](s) for s in seeds]
    assert len({json.dumps(t, sort_keys=True) for t in fixed + private}) == len(fixed) + len(private)
    variants = 0
    for batch in (fixed, private):
        passed = dict.fromkeys(arms, 0)
        for frame in batch:
            results = {}
            for key, solve in arms.items():
                out = json.loads(json.dumps(solve(copy.deepcopy(frame)), allow_nan=False))
                accepted = judge["verify"](frame, out)
                assert type(accepted) is bool
                passed[key] += accepted
                results[key] = out
            variants += results["gold"] != results["equivalent"]
            for other in (None, [], "ok", {"reward": 1.0}):
                assert judge["verify"](frame, other) is False
        assert passed["gold"] == passed["equivalent"] == len(batch)
        assert all(passed[k] < len(batch) for k in ("public/solution", "partial", "wrong"))
        if batch is fixed:
            assert 0 < passed["partial"] < len(batch)
    assert variants > 0


def test_hccl_two_host_critical_path_and_shared_memory_tradeoff():
    judge = load("service-55", "judge")
    payload = traffic("service-55")[1]["input"]
    result = dict(
        delta_us=dict(attention=-250, dispatch=526, expert=-304, combine=507),
        critical="dispatch",
        builds=["m-61", "k-57"],
        projected_us=2148,
        extra_mib=1024,
    )
    assert judge["verify"](payload, result)
    for broken in (
        dict(critical="combine"),
        dict(extra_mib=512),
        dict(extra_mib=1024.0),
        dict(builds=["m-23", "k-74"], projected_us=2151, extra_mib=512),
        dict(builds=["m-61", "k-74"], projected_us=2034, extra_mib=1536),
    ):
        assert not judge["verify"](payload, {**result, **broken})
    payload["cluster"]["spare_mib"] = 1536
    assert judge["verify"](
        payload, {**result, "builds": ["m-61", "k-74"], "projected_us": 2034, "extra_mib": 1536}
    )


def test_hccl_switches_and_distinct_equal_cost_deployments():
    judge = load("service-55", "judge")
    samples = judge["cases"]()
    winners = [load("service-55", "gold")["solve"](s)["builds"] for s in samples]
    assert winners[:11] == [[s] for s in ("m", "s", "s", "s", "s", "s", "m", "s", "s", "m", "s")]
    assert winners[11:15] == [["q", "m"], ["s", "m"], ["s", "m"], [None]]
    tie = samples[-1]
    assert (
        load("service-55", "gold")["solve"](tie)["builds"]
        != load("service-55", "equivalent")["solve"](tie)["builds"]
    )
    base = dict(
        delta_us=dict(attention=-51, dispatch=-3, expert=-63, combine=-3),
        critical=None,
        projected_us=528,
    )
    assert judge["verify"](tie, {**base, "builds": ["m"], "extra_mib": 512})
    assert judge["verify"](tie, {**base, "builds": ["s"], "extra_mib": 0})


def test_mtp_replay_rejects_nonprefix_and_state_corruption():
    judge = load("service-16", "judge")
    payload = judge["cases"]()[0]
    frame = dict(
        cycle_us=1380, seq_lens=[16, 143, 319], checkpoint=[2, 0, 1], token_ids=[[2, 1, 9], [5], [7, 8]]
    )
    plan = dict(engine="c2", gain_bps=7391, draft_kv_slots=[1, 0], frames=dict(mix=frame))
    assert judge["verify"](payload, plan)
    assert judge["verify"](payload, {**plan, "draft_kv_slots": [0, 1]})
    for slots in ([1, 1], [-1, 0], [False, 1], [0, 2], [0]):
        assert not judge["verify"](payload, {**plan, "draft_kv_slots": slots})
    for patch in (
        dict(checkpoint=[2, 1, 1]),
        dict(cycle_us=1210),
        dict(seq_lens=[16, 144, 319]),
        dict(token_ids=[[2, 1, 9], [5, 2], [7, 8]]),
    ):
        assert not judge["verify"](payload, {**plan, "frames": {"mix": {**frame, **patch}}})
    assert not judge["verify"](payload, {**plan, "gain_bps": 7391.0})


def test_mtp_resource_admission_and_long_context_reversal():
    samples = load("service-16", "judge")["cases"]()
    solve = load("service-16", "gold")["solve"]
    assert all(solve(p)["engine"] == "c1" for p in samples[1:11])
    assert solve(samples[11])["engine"] == "c2"
    assert [solve(p)["engine"] for p in samples[-3:]] == ["c2", "c1", "c1"]
    results = [solve(e["input"]) for e in traffic("service-16")]
    assert [(r["engine"], r["gain_bps"]) for r in results] == [("r3", 0), ("r4", 2631)]
