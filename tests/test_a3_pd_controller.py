"""Control the four-hour clock explicitly. Only synthetic, host-owned worker files are used."""

from __future__ import annotations

import json
import runpy
import sys
from pathlib import Path

import pytest

pytest.importorskip("fcntl", reason="the A3 service controller requires POSIX advisory locks")

HERE = Path(__file__).resolve().parent
TASK = HERE.parent / "tasks/inference/qwen4_pd_decode"
CTL = runpy.run_path(str(TASK / "a3_controller.py"))
WORKER = runpy.run_path(str(TASK / "a3_worker.py"))
PD = runpy.run_path(str(TASK / "a3_pd.py"))
RAW = runpy.run_path(str(HERE / "test_a3_pd_audit.py"))
NORMALIZE = CTL["normalize"]
PUT = RAW["put"]
BASE = RAW["CONFIG"]
SEEDS = dict(warm=RAW["WARM"], develop=RAW["DEV"], final=RAW["SEED"])
NS = 10**9


class Clock:
    def __init__(self):
        self.now = NS

    def __call__(self):
        return self.now


class Service:
    """This stub can pass screening. Independent audit still requires every raw receipt."""

    def __init__(self, root, clock):
        self.root = root
        self.clock = clock
        self.gen = 0
        self.cfg = BASE
        self.fail = None
        self.rebuilds = []
        self.captures = []
        self.caches = []

    def status(self):
        info = RAW["status"](self.gen, self.cfg)
        if self.caches:
            info["decode_cache_root"] = str(self.caches[-1])
        return info

    def rebuild(self, config, until_ns, *, cache_root):
        assert not any(cache_root.iterdir())
        self.caches.append(cache_root)
        assert self.clock() < until_ns
        self.gen += 1
        self.rebuilds.append(config)
        self.cfg = config
        self.clock.now += 2 * NS
        if self.fail == "activate":
            raise RuntimeError("device unavailable")

    def measure(self, phase, label, seed, until_ns):
        if phase == self.fail:
            raise ValueError("service failed")
        jobs = PD["schedule"](phase, seed)
        folder = self.root / ("measure-" + label)
        folder.mkdir()
        rows = [dict(count=len(items), tokens=len(items) * 128, ns=NS, pd_wall_ns=2 * NS, tps=1., p95_s=1.)
                for _, items in jobs]
        record = dict(phase=phase, label=label, run=self.root.name, generation=self.gen, config=self.cfg, p_pid=101,
                      script_sha256=RAW["SHA"]((TASK / "a3_pd.py").read_bytes()), plan_sha256=PD["sha"](jobs),
                      passed=True, started_ns=self.clock(), blocks=rows, tps=1., pd_wall_tps=.5)
        self.clock.now += 5 * NS
        PUT(folder / "result.json", dict(record, closed_ns=self.clock()))

    def capture(self, label, side, until_ns):
        self.captures.append((label, side))
        PUT(self.root / f"audit-{label}-{side}.json", dict(run=self.root.name, label=label, side=side,
                                                          generation=self.gen))


class Race:
    def __init__(self, tmp_path, order="ABBA"):
        self.root = tmp_path.resolve() / RAW["SESSION"]
        self.root.mkdir()
        self.private = self.root.parent / "private"
        self.clock = Clock()
        self.service = Service(self.root, self.clock)
        PUT(self.root / "host.json", RAW["host"]())
        PUT(self.root / "p-0000.json", RAW["launch"](BASE, True))
        PUT(self.root / "d-0000.json", RAW["launch"](BASE))
        PUT(self.root / "events.jsonl", dict(event="started", role="p", generation=0, pid=101, monotonic=.1))
        self.opening = dict(host="codex", card=3, order=order, seeds=SEEDS)
        self.action = self.step(opening=self.opening)

    def step(self, **kwargs):
        self.action = CTL["dispatch"](self.root, self.private, clock=self.clock, boot="one-boot", **kwargs)
        return self.action

    def work(self):
        assert self.action["action"] == "measure"
        return WORKER["execute"](self.root / self.action["entry"], self.service, clock=self.clock)

    def propose(self, retain="base", trials=(), decision=None):
        path = self.root.parent / "proposal.json"
        PUT(path, {"retain": retain, "try": list(trials), "reason": "explicit decision"})
        return self.step(proposal=path, decision=decision or self.action["decision"])


@pytest.mark.tier0
def test_six_typed_knobs_no_reuse_of_previous_proposal():
    assert NORMALIZE({}) == BASE
    assert NORMALIZE({"max_num_seqs": 35})["capture_sizes"] == [1, 2, 4, 8, 16, 32, 35]
    assert NORMALIZE({"max_num_seqs": 1})["capture_sizes"] == [1]
    assert NORMALIZE({"max_num_seqs": 128})["capture_sizes"][-1] == 128
    for value in (
        {"max_num_seqs": 0}, {"max_num_seqs": True}, {"max_num_seqs": 129}, {"capture_sizes": [1, 2]},
        {"capture_sizes": [1, 32, 32]}, {"capture_sizes": [False, 32]}, {"capture_sizes": [16, 8, 32]},
        {"hccl_buffsize": 1025}, {"max_num_batched_tokens": 511}, {"max_num_batched_tokens": 32769},
        {"multistream_overlap_shared_expert": 1}, {"gpu_memory_utilization": .96},
        {"gpu_memory_utilization": float("nan")}, {"command": "anything"}, {"env": {}}, None,
    ):
        with pytest.raises(ValueError):
            NORMALIZE(value)


@pytest.mark.tier1
@pytest.mark.parametrize("order", ["ABBA", "BAAB"])
def test_resume_screen_explicit_selection_four_fresh_rebuilds_and_no_synthetic_score(tmp_path, order):
    race = Race(tmp_path, order)
    entry = race.root / race.action["entry"]
    issued = entry.read_bytes()
    assert race.step() == {"action": "measure", "entry": "entry-base.json"}
    assert entry.read_bytes() == issued
    assert race.work()["passed"]
    with pytest.raises(FileExistsError):
        race.work()
    history = race.step()["history"]
    assert SEEDS["final"] not in json.dumps(history) and history["measured"][0]["id"] == "base"
    with pytest.raises(ValueError, match="measured ID"):
        race.propose("unmeasured")
    a, b = {"max_num_seqs": 48}, {"hccl_buffsize": 900}
    race.propose(trials=[a, b, a])
    assert race.work()["passed"]
    assert race.step()["entry"] == "entry-cfg02.json"
    assert race.work()["passed"]
    history = race.step()["history"]
    assert history["current_retained"] == "base" and history["controller_messages"] == ["already tried"]
    assert history["measured"][2]["config"] == NORMALIZE(b)
    with pytest.raises(ValueError, match="stale"):
        race.propose("cfg01", decision=1)
    race.propose("cfg01")
    assert json.loads((race.private / "selection.json").read_bytes())["sealed"]["id"] == "cfg01"
    for i, arm in enumerate(order, start=1):
        assert race.action["entry"] == f"entry-final-{i}.json"
        report = race.work()
        assert report["passed"] and report["config"] == (BASE if arm == "A" else NORMALIZE(a))
        assert report["generation"] == i + 2
        race.step()
    assert len(set(race.service.caches)) == 6
    assert race.action["action"] == "audit" and len(race.service.captures) == 8
    plan = json.loads((race.private / "plan.json").read_bytes())
    assert len(plan["capture_sha256"]) == 8 and plan["selected_label"] == "cfg01-d3"
    with pytest.raises((ValueError, FileNotFoundError)):
        race.step(audit=True)
    assert not (race.private / "score.json").exists()


@pytest.mark.tier1
def test_no_time_reset_overdue_candidate_or_implicit_best(tmp_path):
    race = Race(tmp_path)
    opened = race.clock()
    race.work()
    race.step()
    with pytest.raises(ValueError, match="opened"):
        race.step(opening=race.opening)
    with pytest.raises(ValueError, match="changed clock"):
        CTL["dispatch"](race.root, race.private, clock=race.clock, boot="different-boot")
    race.propose("base", [{"max_num_seqs": 48}])
    race.work()
    race.clock.now = opened + CTL["WINDOW"] - 900 * NS
    assert race.step()["history"]["final_selection"]
    race.clock.now = opened + CTL["WINDOW"] + 1
    with pytest.raises(ValueError, match="outside budget"):
        race.propose("cfg01")
    assert race.step()["entry"] == "entry-final-1.json"
    decision = json.loads((race.private / "selection.json").read_bytes())
    assert decision["sealed"]["id"] == "base"
    assert decision["sealed_ns"] - decision["opened_ns"] == 14_400 * NS


@pytest.mark.tier1
def test_claimed_or_tampered_entry_cannot_be_replayed(tmp_path):
    race = Race(tmp_path)
    (race.root / "race-base").mkdir()
    assert race.step() == dict(action="await", id="base")
    entry = race.root / "entry-base.json"
    PUT(entry, dict(json.loads(entry.read_bytes()), p_pid=505))
    with pytest.raises(ValueError, match="conflicting"):
        race.step()


@pytest.mark.tier1
def test_cannot_retain_an_incomplete_or_altered_screen(tmp_path):
    race = Race(tmp_path)
    race.work()
    result = race.root / "measure-base-d2/result.json"
    result.write_bytes(result.read_bytes() + b" ")
    with pytest.raises(ValueError, match="digest mismatch"):
        race.step()
    assert not (race.private / "selection.json").exists()


@pytest.mark.tier1
def test_interrupted_baseline_does_not_turn_into_a_candidate(tmp_path):
    race = Race(tmp_path)
    (race.root / "race-base").mkdir()
    with pytest.raises(ValueError, match="no complete"):
        race.step(audit=True)
    race.clock.now += CTL["WINDOW"]
    assert race.step()["action"] == "blocked"
    assert not list(race.root.glob("entry-final-*"))


@pytest.mark.tier1
def test_unselected_deadline_has_no_default_winner(tmp_path):
    race = Race(tmp_path)
    race.work()
    race.clock.now += CTL["WINDOW"]
    assert race.step()["reason"] == "no selection in budget"
    assert not (race.private / "selection.json").exists()


@pytest.mark.tier1
def test_cli_step_only_exposes_development_history(tmp_path, monkeypatch, capsys):
    race = Race(tmp_path)
    race.work()
    # Supply the simulated boot identity to the same CLI used by the host on Linux.
    cli = CTL["main"]
    dispatch = CTL["dispatch"]
    monkeypatch.setitem(cli.__globals__, "dispatch",
                        lambda *args, **kw: dispatch(*args, boot="one-boot", clock=race.clock, **kw))
    monkeypatch.setattr(sys, "argv", ["a3_controller", "--root", str(race.root),
                                      "--private", str(race.private), "step"])
    monkeypatch.setattr(cli.__globals__["os"], "umask", lambda mask: None)
    assert cli() == 0
    raw = capsys.readouterr().out
    assert json.loads(raw)["action"] == "propose"
    assert not any(secret in raw for secret in (*SEEDS.values(), RAW["SESSION"]))


@pytest.mark.tier1
def test_failed_trials_preserved_and_final_failure_has_both_captures(tmp_path):
    race = Race(tmp_path)
    race.work()
    race.step()
    race.propose(trials=[{"max_num_seqs": 40}])
    race.service.fail = "activate"
    assert not race.work()["passed"]
    assert race.step()["history"]["measured"][-1]["passed"] is False
    with pytest.raises(ValueError, match="measured ID"):
        race.propose("cfg01")
    race.propose()
    race.service.fail = "final"
    assert not race.work()["passed"]
    assert race.step()["action"] == "blocked"
    assert race.service.captures == [("final-1", "before"), ("final-1", "after")]
    assert not (race.private / "plan.json").exists()


@pytest.mark.tier1
def test_proposal_rejects_links_duplicate_keys_nonfinite_and_oversize(tmp_path):
    path = tmp_path / "proposal.json"
    target = tmp_path / "elsewhere"
    target.write_text("{}")
    path.symlink_to(target)
    with pytest.raises(OSError):
        CTL["load_proposal"](path)
    path.unlink()
    path.hardlink_to(target)
    with pytest.raises(ValueError):
        CTL["load_proposal"](path)
    path.unlink()
    for payload in ('{"retain":"base","retain":"cfg01"}', '{"gpu_memory_utilization":NaN}', " " * 20_001):
        path.write_text(payload)
        with pytest.raises(ValueError):
            CTL["load_proposal"](path)


@pytest.mark.tier1
def test_worker_and_plan_roundtrip_against_original_independent_auditor(tmp_path):
    root = tmp_path.resolve() / RAW["SESSION"]
    plan = RAW["make_record"](root, "BAAB")
    clock = Clock()

    class Replayer(Service):
        def rebuild(self, config, until_ns, *, cache_root):
            self.caches.append(cache_root)
            self.gen += 1
            self.cfg = config
            clock.now = original["ready_ns"]

        def measure(self, phase, label, seed, until_ns):
            # The synthetic P/D records already exist. The service returns only after completion.
            clock.now = json.loads((root / f"measure-{label}/result.json").read_bytes())["closed_ns"]
            if label == "dev-d3":
                clock.now = original["closed_ns"]

        def capture(self, label, side, until_ns):
            if side == "after":
                clock.now = original["closed_ns"]

    service = Replayer(root, clock)
    reports = []
    for key in ("dev", *plan["labels"]):
        folder = root / ("race-" + key)
        original = json.loads((folder / "result.json").read_bytes())
        folder.rename(tmp_path / key)
        clock.now = original["started_ns"]
        receipt = WORKER["execute"](root / f"entry-{key}.json", service, clock=clock)
        assert receipt["passed"] and receipt["attempts"] == original["attempts"]
        reports.append(receipt)
    selection = {k: plan[k] for k in ("opened_ns", "selected_ns", "sealed_ns")}
    frozen = {k: v for k, v in plan.items() if k not in selection and k not in
              {"selected_label", "selected_generation", "candidate_config", "labels", "capture_sha256"}}
    selection["sealed"] = reports[0]
    built = CTL["audit_plan"](frozen, selection, reports[1:])
    assert plan == built
    result = CTL["AUDIT"]["audit"](root, built, SEEDS["final"])
    assert result["candidate"]["tokens"] == 61_440 and result["quality_requests"] == 60


@pytest.mark.tier1
def test_reject_shared_decode_cache_before_warmup(tmp_path, monkeypatch):
    race = Race(tmp_path, "ABBA")
    assert race.work()["passed"]
    race.step()
    race.propose(trials=[{"max_num_seqs": 48}])
    status = race.service.status
    monkeypatch.setattr(race.service, "status", lambda: {**status(), "decode_cache_root": "/shared"})
    result = race.work()
    assert not result["passed"] and result["failure"].startswith("activate:")
    assert not result["attempts"]
