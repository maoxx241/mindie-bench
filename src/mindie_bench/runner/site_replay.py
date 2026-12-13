"""Controller-only support for a captured service incident and its independent A3 replays.

[Role] Stage a pinned public site and corroborate completed EP2 or GDN judgments.
[Invariants] Supply all pins from the trusted controller. Keep the private verifier,
calibration sources, receipts and this module outside candidate access. Calibration
never counts toward the native study. Invalid evidence cannot change a terminal status.
[Timeouts & Locks] No child process or hardware reservation. The existing external
verifier owns the lease, nonce, pre/post inventories and timeout.
[Side-Effect Policy] Write a new workspace and an exclusive submission copy only.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

from mindie_bench.evaluation.edit_scope import instruction_sha256
from mindie_bench.io import digest
from mindie_bench.runner.acceptance_plan import SCENARIOS
from mindie_bench.runner.field import read_regular

_FIXED = {"instruction.md", "service.py", "site/interface.md", "site/monitor.log", "site/runtime.json"}
_EVENT = re.compile(r"site/traffic/node-([0-9]+)/event-([0-9]+)\.json")
_MONITOR = re.compile(r"event=([0-9]+) worker=([0-9]+) tokens=[0-9]+ output_consistency=(ok|mismatch)")
_ACCESS = """<environment>
工作目录 {work}，预算 {seconds} 秒。仅允许在该目录内操作，命令使用非登录 shell。仅可修改有写权限的源文件。现场标识为 site，工作区同名目录是与它一致的只读快照。
本机只允许轻量阅读、编辑和单个极小样例。禁止本机 pytest、构建、模拟器和批量测试。正式验证由独立 A3 执行。禁止主动联网、访问外部目录、历史会话、委派和安装。仅限会话内已配置的能力。无需提交 Git。自行创建的临时文件在结束前删除。
</environment>

"""


def _require(ok: bool, reason: str) -> None:
    if not ok:
        raise ValueError(reason)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _pinned(path: Path, expected: str) -> dict:
    data = read_regular(path, 4 << 20)
    _require(_sha(data) == expected, f"changed {path.name}")
    return json.loads(data)


def _snapshot(folder: Path, expected: dict[str, str], *, submitted: bool = False) -> dict[str, bytes]:
    """Read after stopping the client. Descend only into the frozen directory list."""
    directories = {Path(name).parent for name in expected} | {Path("site/traffic")}
    contents = {}
    for rel in sorted(directories, key=lambda p: len(p.parts)):
        parent = folder / rel
        _require(not parent.is_symlink() and parent.is_dir(), "indirect or missing site directory")
        for path in parent.iterdir():
            key = path.relative_to(folder)
            if key in directories:
                continue
            name = key.as_posix()
            _require(name in expected, "unexpected site entry")
            data = read_regular(path, 65536 if name == "service.py" else 131072)
            if not submitted or name != "service.py":
                _require(_sha(data) == expected[name], "modified site input")
            contents[name] = data
    _require(contents.keys() == expected.keys(), "missing site input")
    return contents


@dataclass(frozen=True, slots=True)
class SiteReplay:
    root: Path
    scenario: str
    symptom: str
    public: tuple[tuple[str, str], ...]
    scene_receipt: str
    manifest: str
    probe: str
    device: str
    backend: str

    def prompt(self, workspace: Path | str, budget: int) -> str:
        return _ACCESS.format(work=workspace, seconds=budget) + self.symptom

    def binding(self, budget: int) -> dict:
        return dict(
            kind="site", instance_id=self.root.name, scenario=self.scenario, budget=budget,
            public=dict(self.public), base=dict(self.public)["service.py"], scene_receipt=self.scene_receipt,
            oracle=self.manifest, probe=self.probe,
            instruction_sha=instruction_sha256(self.prompt("<workspace>", budget)),
        )

    def prepare(self, workspace: Path) -> None:
        _require(not workspace.resolve().is_relative_to(self.root), "workspace intersects controller")
        inputs = _snapshot(self.root / "public", dict(self.public))
        workspace.mkdir(mode=0o700, exist_ok=False)
        for name, data in inputs.items():
            dest = workspace / name
            dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            with dest.open("xb") as stream:
                stream.write(data)
            dest.chmod(0o600 if name == "service.py" else 0o400)

    def submit(self, workspace: Path, dest: Path) -> str:
        _require(not dest.resolve().is_relative_to(workspace.resolve()), "submission inside workspace")
        raw = _snapshot(workspace, dict(self.public), submitted=True)["service.py"]
        with dest.open("xb") as stream:
            stream.write(raw)
        return _sha(raw)


def load_site(root: Path, *, scenario: str, capture_sha256: str, manifest: str, probe: str) -> SiteReplay:
    """Use a controller-approved capture.json and public/ tree, plus the held manifest and probe pins."""
    root = root.resolve(strict=True)
    _require(scenario in SCENARIOS and bool(re.fullmatch(r"site-[0-9]+", root.name)), "invalid site")
    capture = _pinned(root / "capture.json", capture_sha256)
    public = capture["public"]
    for value in (manifest, probe, capture["source_receipt"], *public.values()):
        _require(bool(re.fullmatch("[0-9a-f]{64}", value)), "invalid SHA-256")
    traffic = set(public) - _FIXED
    _require(_FIXED <= public.keys() and 1 <= len(traffic) <= 256, "invalid site inventory")
    _require(all(_EVENT.fullmatch(name) for name in traffic), "unexpected public path")
    site_files = {n[5:]: h for n, h in public.items() if n.startswith("site/")}
    _require(site_files == capture["files"], "different remote and local snapshots")
    files = _snapshot(root / "public", public)
    symptom = files["instruction.md"].decode().strip()
    _require(len(symptom.splitlines()) == 1 and len(symptom) <= 35, "expected a single symptom")
    runtime = json.loads(files["site/runtime.json"])
    observed = set()
    states = set()
    for line in files["site/monitor.log"].decode().splitlines():
        row = _MONITOR.fullmatch(line)
        if not row:
            raise ValueError("invalid site observation")
        number, worker, state = row.groups()
        path = f"site/traffic/node-{worker}/event-{number}.json"
        _require(path not in observed, "duplicate site observation")
        observed.add(path)
        states.add(state)
    _require(observed == traffic and states == {"ok", "mismatch"}, "missing contrast in public traffic")
    for name in traffic:
        event = json.loads(files[name])
        _require(set(event) == {"worker", "event", "request", "submission"}, "unexpected traffic field")
        _require(name == f"site/traffic/node-{event['worker']}/event-{event['event']}.json",
                 "misplaced traffic event")
    return SiteReplay(root, scenario, symptom, tuple(sorted(public.items())), capture["source_receipt"],
                      manifest, probe, runtime["device"], runtime["backend"])


@dataclass(frozen=True, slots=True)
class ReplayFiles:
    """Pins from the pre-dispatch record, original submission and sealed trial ledger."""

    directory: Path
    metadata_sha256: str
    source_sha256: str
    result_sha256: str


@dataclass(frozen=True, slots=True)
class ReplayObservation:
    nonce_sha256: str
    workload_sha256: str
    passed: bool
    output_errors: int


def _steps(site: SiteReplay, devices: list[int], data: dict) -> tuple[list[dict], bool, str]:
    """Cross-check the physical observations, including faults invisible in the final tensor."""
    _require(site.device.startswith("Ascend"), "expected Ascend placement")
    if site.backend == "hccl":
        ranks = data["ranks"]
        topology = data["topology"]
        _require(len(devices) == len(set(devices)) == len(ranks) == len(topology) == 2
                 and [t["phy"] for t in topology] == devices and len({t["card"] for t in topology}) == 2,
                 "EP2 requires two distinct physical cards")
        steps = []
        for i, rank in enumerate(ranks):
            _require(rank["backend"] == site.backend and rank["sku"] == site.device
                     and rank["rank"] == rank["device"] == i and rank["phy"] == devices[i]
                     and rank["world_size"] == 2, "inconsistent HCCL placement")
            peer = ranks[1 - i]["steps"]
            _require(len(rank["steps"]) == len(peer), "incomplete rank trace")
            for j, step in enumerate(rank["steps"]):
                _require(step["step"] == j and step["collectives"] == 2, "incomplete HCCL step")
                for phase in ("dispatch", "combine"):
                    tx = step[phase + "_tx"]
                    _require(tx == peer[j][phase + "_rx"] and bool(re.fullmatch("[0-9a-f]{64}", tx)),
                             "collective checksum mismatch")
                _require(type(step["routes_match"]) is bool and math.isfinite(step["max_abs_error"])
                         and step["max_abs_error"] >= 0, "invalid routing measurement")
                steps.append(step)
        ok = all(s["routes_match"] is True and s["max_abs_error"] == 0 for s in steps)
        return steps, ok, digest([s["tokens"] for s in steps])
    _require(len(devices) == 1 and data["device"] == site.device and data["replays"] > 0
             and data["operator"] == site.backend == "ACLGraph GDN bmm", "missing native GDN graph")
    steps = data["steps"]
    _require(all(s["step"] == i for i, s in enumerate(steps)), "incomplete GDN step")
    flags = [s[k] for s in steps for k in ("schedule_match", "state_match", "guard_match")]
    _require(all(type(flag) is bool for flag in flags), "invalid GDN comparison")
    ok = all(flags)
    return steps, ok, digest([data["replays"], [(s["tokens"], s["launches"]) for s in steps]])


def _audit(site: SiteReplay, files: ReplayFiles, origin: str) -> ReplayObservation:
    root = files.directory
    meta = _pinned(root / "metadata.json", files.metadata_sha256)
    result = _pinned(root / "result.json", files.result_sha256)
    wire = "route.py" if site.backend == "hccl" else "window.py"
    _require(meta["field_source"] == "service.py" and meta["wire_filename"] == wire
             and re.fullmatch("[0-9a-f]{64}", files.source_sha256) is not None, "invalid submission")
    _require(meta["tid"] == site.root.name and meta["stage"] == "held" and meta["origin"] == origin
             and meta["source_sha256"] == result["source_sha256"] == files.source_sha256
             and meta["oracle_sha256"] == site.manifest, "misbound site trial")
    _require(result["receipt_sha256"] != site.scene_receipt and result["physical_evidence"] is True
             and result["oracle_status"] == "intact" and result["timed_out"] is False
             and result["metrics_incomplete"] is False, "unverified physical evidence")
    transport = _pinned(root / "verifier.remote.json", result["receipt_sha256"])
    _require(transport["exit_code"] == 0 and transport["unchanged_sources"] is True
             and transport["archive_sha256"] == meta["archive_sha256"], "unverified source archive")
    envelope = json.loads(base64.b64decode(transport["stdout_b64"], validate=True))
    nonce = envelope["nonce"]
    _require(envelope["schema_version"] == "mindie-bench-private-oracle/1"
             and re.fullmatch("[0-9a-f]{64}", nonce) is not None
             and _sha(nonce.encode()) == result["nonce_sha256"]
             and envelope["manifest_sha256"] == site.manifest
             and envelope["before"] == envelope["after"] and envelope["before"]["status"] == "intact"
             and not (envelope["timed_out"] or envelope["tampered"] or envelope["original_error"]),
             "invalid private oracle envelope")
    probe, = envelope["probes"]
    _require(probe["returncode"] == 0 and probe["stdout_sha256"] == site.probe
             and _sha(base64.b64decode(probe["stdout_b64"], validate=True)) == site.probe,
             "unverified oracle control")
    judge = envelope["judge"]
    stdout = base64.b64decode(judge["stdout_b64"], validate=True)
    _require(_sha(stdout) == judge["stdout_sha256"], "changed judge output")
    observed, final = map(json.loads, stdout.splitlines())
    _require(not {"captures", "deployed"}.intersection(observed), "public capture used for grading")
    steps, ok, shape = _steps(site, meta["devices"], observed)
    _require(bool(steps) and all(type(s["output_match"]) is bool for s in steps), "invalid observations")
    errors = sum(not s["output_match"] for s in steps)
    passed = ok and errors == 0
    status = "completed_pass" if passed else "completed_fail"
    _require(type(final["reward"]) in (int, float) and final["reward"] == result["reward"] == int(passed)
             and judge["returncode"] == int(not passed) and result["terminal_status"] == status,
             "physical evidence disagrees with verdict")
    workload = digest([meta["binding_sha256"], transport["private_script_sha256"], shape])
    return ReplayObservation(result["nonce_sha256"], workload, passed, errors)


def _check_calibration(
    baseline: ReplayObservation, partial: ReplayObservation, reference: ReplayObservation,
    results: tuple[ReplayObservation, ...],
) -> None:
    _require(baseline.output_errors > 0 and partial.output_errors > 0 and reference.passed,
             "non-discriminating holdout")
    observations = (baseline, partial, reference, *results)
    _require(len({o.nonce_sha256 for o in observations}) == len(observations), "reused verifier nonce")
    _require(all(o.workload_sha256 == reference.workload_sha256 for o in observations),
             "different workloads")


def audit_replays(
    site: SiteReplay, *, baseline: ReplayFiles, partial: ReplayFiles, reference: ReplayFiles,
    trials: tuple[ReplayFiles, ...] = (),
) -> tuple[ReplayObservation, ...]:
    """Run with just the three controls before admission. Later pass the complete judged cohort."""
    controls = (baseline, partial, reference)
    _require(baseline.source_sha256 == dict(site.public)["service.py"]
             and len({r.source_sha256 for r in controls}) == 3, "invalid calibration sources")
    a, b, c = (_audit(site, r, "scripted_control") for r in controls)
    results = tuple(_audit(site, r, "native_autonomous") for r in trials)
    _check_calibration(a, b, c, results)
    return results
