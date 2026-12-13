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
    "service-62": "手上有两台 A3，这个模型怎么部署最划算？",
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


def test_deployment_price_ties_full_cards_and_joint_slo_boundaries():
    oracle = _load("service-62", "judge")
    verify, job = oracle["verify"], oracle["_limit"]()
    # One missed TTFT leaves exactly 19/20 successes. The acknowledgement has a single token.
    # The other die has exactly enough free space. Both are on board 5.
    pick = dict(id="launch", boards=[["e", 5]], hourly_cents=600, runs={"day": [19, 379, 2000]})
    decision = dict(audit={"launch": "ready"}, choice=pick)
    assert verify(job, decision)
    for invalid in (
        dict(boards=[["e", 5], ["e", 5]]), dict(boards=[["e", True]]),
        dict(hourly_cents=600.0), dict(runs={"day": [19, 379.0, 2000]}),
        dict(runs={"day": [20, 399, 2000]}), dict(id=["launch"]),
    ):
        assert not verify(job, dict(decision, choice=dict(pick, **invalid)))
    assert not verify(job, dict(decision, audit={"launch": []}))

    job["loads"]["day"]["min_tps"] = 190
    assert verify(job, dict(audit={"launch": "rate"}, choice=None))
    job["loads"]["day"]["min_tps"] = 189
    last = job["quotes"][0]["runs"]["day"]["rows"][-1]
    last[4] += 1
    # One ms above 20 intervals * 32 ms fails, even though 641/21 would pass.
    for cause in ("slo", "rate"):
        assert verify(job, dict(audit={"launch": cause}, choice=None))
    assert not verify(job, decision)
    last[4] -= 1
    job["reserve_mib"] += 1
    assert verify(job, dict(audit={"launch": "capacity"}, choice=None))
    job["reserve_mib"] -= 1

    second = deepcopy(job["quotes"][0])
    second["id"] = "mirror"
    second["workers"][0]["stages"][0][0] = "w"
    job["quotes"].append(second)
    other = dict(pick, id="mirror", boards=[["w", 5]])
    both = {"launch": "ready", "mirror": "ready"}
    assert verify(job, dict(audit=both, choice=pick))
    assert verify(job, dict(audit=both, choice=other))
    # Equal rental per token, but the second contract has a higher hourly rate.
    job["nodes"]["w"]["hourly_cents"] = 750
    second["runs"]["day"]["wall_ms"] = 1600
    assert verify(job, dict(audit=both, choice=pick))
    other.update(hourly_cents=750, runs={"day": [19, 379, 1600]})
    assert not verify(job, dict(audit=both, choice=other))


def test_deployment_nodes_are_distinct_billing_domains_and_mix_changes_the_optimum():
    traces = _traffic("service-62")
    manifest = json.loads((FIELD / "service-62/evidence.json").read_text(encoding="utf-8"))
    *inventory, model = manifest["observations"]
    for trace in traces:
        job = trace["input"]
        for sample in inventory:
            devices = [[phy, board, total - used] for board, _, phy, used, total in sample["rows"]]
            assert job["nodes"][sample["node"]]["devices"] == devices
        assert model["fields"].items() <= job["model"].items()
    verify = _load("service-62", "judge")["verify"]
    p = traces[1]["input"]
    audit = {"m19": "connector", "m22": "ready", "m27": "ready", "m30": "capacity"}
    pp = dict(
        id="m27", boards=[["beta", 1], ["alpha", 1]], hourly_cents=1200,
        runs={"support": [34, 3074, 7000], "reports": [20, 6656, 14500]},
    )
    dp = dict(
        id="m22", boards=[["alpha", 0], ["beta", 1]], hourly_cents=1200,
        runs={"support": [34, 3074, 6400], "reports": [20, 6656, 16700]},
    )
    assert verify(p, dict(audit=audit, choice=pp))
    assert not verify(p, dict(audit=audit, choice=dp))
    assert not verify(p, dict(audit=audit, choice=dict(pp, boards=[["alpha", 1]])))
    p["loads"]["support"]["repeats"] = 4
    assert verify(p, dict(audit=audit, choice=dp))
    assert not verify(p, dict(audit=audit, choice=pp))


def test_deployment_rejects_invalid_receipts_even_when_the_gateway_succeeds():
    job = _traffic("service-62")[-1]["input"]
    verify = _load("service-62", "judge")["verify"]
    selected = _load("service-62", "gold")["solve"](job)
    assert selected["choice"]["id"] == "m44"
    assert selected["choice"]["hourly_cents"] == 1790
    assert selected["audit"] == dict(m40="slo", m42="ready", m44="ready", m48="connector", m52="trace")
    assert verify(job, selected)
    assert not verify(job, dict(selected, audit=dict(selected["audit"], m48="ready")))
    q = next(q for q in job["quotes"] if q["id"] == "m44")
    job["quotes"] = [q]
    good = dict(selected, audit={"m44": "ready"})
    bad = dict(choice=None, audit={"m44": "connector"})
    assert verify(job, good)
    q["pulls"] = [[1, 0], [2, 3]]
    assert verify(job, good)
    for invalid in ([[0, 1], [2, 2]], [[0, 1], [2]], [[0, 1], [3, 2, 3]], None):
        q["pulls"] = invalid
        assert verify(job, bad)
        assert not verify(job, good)
    q["pulls"] = [[0, 1], [2, 3]]
    row = q["runs"]["support"]["rows"][0]
    remote, received, _ = row[6]
    for receipt in ([remote - 1, received, 0], [remote, received, 1], [remote, 0, 0], None):
        row[6] = receipt
        assert verify(job, bad)
        assert not verify(job, good)
