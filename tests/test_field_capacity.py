"""Field capacity controls, public-replay checks and independent boundary calculations."""

import json
import random
import re
import runpy
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import pytest

from mindie_bench.runner.field import PUBLIC, load_incident

ROOT = Path(__file__).resolve().parents[1]
FIELD = ROOT / "benchmarks/engineering/field"
SYMPTOMS = {
    "service-44": "昨天还能跑，今天调了几个参数就爆显存了。",
}
CONTROLS = ("public/solution", "gold", "equivalent", "wrong", "partial")
MIB = 1 << 20


def _load(name, implementation):
    return runpy.run_path(str(FIELD / name / (implementation + ".py")))


def _traffic(name):
    return json.loads((FIELD / name / "public/traffic.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", SYMPTOMS)
def test_sealed_capacity_calibration_and_private_inputs(name):
    judge = _load(name, "judge")
    fixed = judge["cases"]()
    inputs = [e["input"] for e in _traffic(name)]
    functions = [_load(name, arm)["solve"] for arm in CONTROLS]

    def draw(seed):
        return [judge["_trace"](s) for s in random.Random(seed).sample(range(1 << 31), 24)]

    assert draw(507) == draw(507) != draw(508)
    batches = [fixed, draw(507), draw(18821), draw(1145)]
    all_cases = inputs + [case for batch in batches for case in batch]
    assert len({json.dumps(row, sort_keys=True) for row in all_cases}) == len(all_cases)
    distinct = 0
    for batch in batches:
        passed = [0] * len(CONTROLS)
        for case in batch:
            outputs = [json.loads(json.dumps(fn(deepcopy(case)), allow_nan=False)) for fn in functions]
            distinct += int(outputs[1] != outputs[2])
            for i, output in enumerate(outputs):
                ok = judge["verify"](case, output)
                assert type(ok) is bool
                passed[i] += ok
            for malformed in (True, "yes", [1], {"reward": 1}, {"incident": []}):
                assert judge["verify"](case, malformed) is False
        assert [n == len(batch) for n in passed] == [False, True, True, False, False], passed
        if batch is fixed:
            assert 0 < passed[-1] < len(batch)
    assert distinct


@pytest.mark.parametrize("name", SYMPTOMS)
def test_replay_is_read_only_and_exposes_the_incident(name, tmp_path):
    incident = load_incident(ROOT, name)
    stage = tmp_path / "public"
    incident.prepare(stage)
    assert {f.name for f in stage.iterdir()} == set(PUBLIC)
    assert incident.prompt(stage, 900).split("</environment>\n\n")[1] == SYMPTOMS[name]
    manifest = json.loads((FIELD / name / "evidence.json").read_text(encoding="utf-8"))
    assert manifest["schema"] == "field-evidence/1"
    sources = manifest["tasks"][name]
    assert len(sources) >= 2
    public = "\n".join((stage / f).read_text(encoding="utf-8") for f in PUBLIC)
    assert not any(hint in public for hint in ("kb_query", "mindie://", "judge.py", "gold.py"))
    for src in sources:
        assert re.fullmatch(r"mindie://[a-z0-9-]+(?:/[a-z0-9-]+)*(?:/_common)?/unit-[a-z0-9-]+@[1-9]\d*", src["ref"])
        assert src["ref"].rsplit("/", 1)[1].split("@")[0] not in public
        assert re.fullmatch("[0-9a-f]{64}", src["sha256"])
        assert 0 < src["lines"][0] <= src["lines"][1] and src["anchor"] and src["check"]

    def replay(*args, stdin=None):
        proc = subprocess.run(
            [sys.executable, "-E", "-B", "service.py", *args], cwd=stage,
            capture_output=True, text=True, input=stdin, check=True, timeout=10,
        )
        return [json.loads(line) for line in proc.stdout.splitlines()]

    traces = _traffic(name)
    assert len({item["id"] for item in traces}) == len(traces) >= 3
    judge = _load(name, "judge")["verify"]
    replayed = replay()
    assert replayed[::-1] == replay("--stdin", stdin=json.dumps(traces[::-1]))
    assert [r["recorded_device_trace"] for r in replayed] == [t["capture"] for t in traces]
    for arm in CONTROLS[:3]:
        solve = _load(name, arm)["solve"]
        verdicts = [judge(t["input"], solve(deepcopy(t["input"]))) for t in traces]
        if arm == "public/solution":
            assert any(verdicts) and not all(verdicts)
        else:
            assert all(verdicts)
            (stage / "solution.py").write_bytes((FIELD / name / f"{arm}.py").read_bytes())
            fixed = replay()
            assert fixed != replayed
            for live, repaired in zip(replayed, fixed, strict=True):
                assert dict(live, current_launch=None) == dict(repaired, current_launch=None)


def test_hbm_additional_copy_and_history_are_equal_cost_at_the_boundary():
    oracle = _load("service-44", "judge")
    case = oracle["_boundary"](-128)
    witness = {
        "rank": 0, "phase": "prefill", "tick": 4, "headroom_bytes": -128 * MIB,
        "delta_bytes": {"kv": 128 * MIB, "eplb": 128 * MIB, "hccl": 0, "workspace": 0},
    }
    # Local KV is 34 * 128 MiB. A 512 MiB alias and a 256 MiB projection overlap.
    # The next 512 MiB scratch starts when both are retired.
    undo = "num_redundant_experts"
    proposal = dict(incident=witness, rollback=[undo], headroom_bytes=[0, 64 * MIB])
    verify = oracle["verify"]
    assert verify(case, proposal)
    assert verify(case, dict(proposal, rollback=["num_speculative_tokens"], incident=dict(witness, tick=5)))
    for invalid in (
        dict(tick=6), dict(rank=False), dict(rank=1), dict(phase="profile_run"), dict(headroom_bytes=0),
        dict(delta_bytes=dict(witness["delta_bytes"], hccl=False)),
        dict(delta_bytes=dict(witness["delta_bytes"], eplb=0, kv=256 * MIB)),
    ):
        assert not verify(case, dict(proposal, incident=dict(witness, **invalid)))
    for invalid in (
        dict(rollback=[]), dict(rollback=[undo, undo]), dict(rollback=[{}]), dict(rollback=["HCCL_BUFFSIZE"]),
        dict(rollback=[undo, "num_speculative_tokens"], headroom_bytes=[128 * MIB, 192 * MIB]),
        dict(headroom_bytes=[False, 64 * MIB]), dict(rollback=None, headroom_bytes=None),
    ):
        assert not verify(case, dict(proposal, **invalid))
    blocked = oracle["_boundary"](-257)
    assert verify(blocked, dict(incident=dict(witness, headroom_bytes=-257 * MIB), rollback=None, headroom_bytes=None))


def test_hbm_replay_matches_inventory_and_checks_allocations_after_warmup():
    manifest = json.loads((FIELD / "service-44/evidence.json").read_text(encoding="utf-8"))
    free = [row[-1] - row[-2] for row in manifest["observations"][0]["rows"]]
    events = _traffic("service-44")
    for event in events:
        ranks = event["input"]["ranks"]
        assert [r["free_mib"] for r in ranks] == free[: len(ranks)]
    job = events[1]["input"]
    solve = _load("service-44", "gold")["solve"]
    proposal = solve(job)
    assert proposal["rollback"] == ["num_redundant_experts"]
    assert proposal["headroom_bytes"][1] == 25 * MIB
    incident = proposal["incident"]
    assert (incident["rank"], incident["phase"]) == (1, "prefill")
    assert incident["headroom_bytes"] == -999 * MIB
    assert incident["delta_bytes"] == {
        "kv": 192 * MIB, "eplb": 1024 * MIB, "hccl": 768 * MIB, "workspace": 1792 * MIB,
    }
    # Doubling the number of HCCL metadata bytes stays inside the same aligned slab.
    changed = deepcopy(job)
    changed["ranks"][1]["arenas"][0][2] *= 2
    assert solve(changed) == proposal
    assert _load("service-44", "judge")["verify"](changed, proposal)
    assert set(solve(events[2]["input"])["rollback"]) == {"num_redundant_experts", "max_num_batched_tokens"}
