"""Exercise the public staging boundary and calibration policy. No simulated NPU verdicts."""

import hashlib
import json
import runpy
from dataclasses import replace
from pathlib import Path

import pytest

from mindie_bench.io import sha256_file
from mindie_bench.runner.site_replay import (
    ReplayFiles,
    ReplayObservation,
    _check_calibration,
    audit_replays,
    load_site,
)

GDN = Path(__file__).resolve().parents[1] / "tasks/native/a3_gdn_window"


def _capture(root):
    """Only exercise public I/O here. Use the existing scheduler and its independent CPU control."""
    public = root / "public"
    site = public / "site"
    traffic = site / "traffic/node-0"
    traffic.mkdir(parents=True)
    source = GDN / "source/window.py"
    (public / "service.py").write_bytes(source.read_bytes())
    (public / "instruction.md").write_text("部分请求返回的结果不对。\n", encoding="utf-8")
    (site / "interface.md").write_bytes((GDN / "instruction.md").read_bytes())
    (site / "runtime.json").write_text('{"device":"cpu","backend":"schedule"}', encoding="utf-8")
    scheduler = runpy.run_path(str(source))["schedule"]
    judge = runpy.run_path(str(GDN / "verifier/judge.py"))
    rows = []
    for i, request in enumerate(judge["batches"]()[:2]):
        submission = scheduler(request)
        state = "ok" if submission == judge["expected"](request) else "mismatch"
        rows.append(f"event={i} worker=0 tokens={request['query_offsets'][-1]} output_consistency={state}")
        data = dict(event=i, worker=0, request=request, submission=submission)
        (traffic / f"event-{i}.json").write_text(json.dumps(data), encoding="utf-8")
    (site / "monitor.log").write_text("\n".join(rows) + "\n", encoding="utf-8")
    (root / "private").mkdir()
    (root / "private/answer").write_bytes(b"never publish")
    return _bind(root)


def _bind(root):
    def inventory(base):
        return {p.relative_to(base).as_posix(): sha256_file(p) for p in base.rglob("*") if p.is_file()}

    public = root / "public"
    capture = root / "capture.json"
    capture.write_text(json.dumps(dict(
        source_receipt=sha256_file(public / "site/monitor.log"),
        public=inventory(public), files=inventory(public / "site"),
    )), encoding="utf-8")
    return dict(scenario="accuracy", capture_sha256=sha256_file(capture),
                manifest=sha256_file(GDN / "challenge.toml"), probe=sha256_file(GDN / "verifier/judge.py"))


def test_site_exposes_one_symptom_and_submits_only_the_changed_service(tmp_path):
    root = tmp_path / "site-10"
    site = load_site(root, **_capture(root))
    work = tmp_path / "trial"
    site.prepare(work)
    assert {p.relative_to(work).as_posix() for p in work.rglob("*") if p.is_file()} == set(dict(site.public))
    assert not (work / "private").exists() and not (work / "capture.json").exists()
    assert site.prompt(work, 900).split("</environment>")[1].strip() == site.symptom
    assert site.binding(900)["base"] == sha256_file(work / "service.py")
    assert site.binding(900)["scenario"] == "accuracy"
    changed = (work / "service.py").read_bytes() + b"\n"
    (work / "service.py").write_bytes(changed)
    dest = tmp_path / "answer.py"
    assert site.submit(work, dest) == hashlib.sha256(changed).hexdigest()
    assert dest.read_bytes() == changed
    with pytest.raises(FileExistsError):
        site.submit(work, dest)


@pytest.mark.parametrize("change", ["extra", "tamper", "alias", "missing"])
def test_site_rejects_changed_observation_or_scope(tmp_path, change):
    root = tmp_path / "site-10"
    site = load_site(root, **_capture(root))
    work = tmp_path / "trial"
    site.prepare(work)
    target = work / "site/monitor.log"
    target.chmod(0o600)
    if change == "tamper":
        target.write_bytes(b"changed")
    elif change == "extra":
        (work / "site/cache").mkdir()
    elif change == "alias":
        (tmp_path / "alias").hardlink_to(work / "service.py")
    else:
        target.unlink()
    with pytest.raises(ValueError):
        site.submit(work, tmp_path / "answer.py")
    assert not (tmp_path / "answer.py").exists()


def test_site_rejects_resigned_private_files_and_uninformative_public_traffic(tmp_path):
    root = tmp_path / "site-10"
    pins = _capture(root)
    monitor = root / "public/site/monitor.log"
    monitor.write_bytes(monitor.read_bytes().replace(b"mismatch", b"ok"))
    with pytest.raises(ValueError, match="modified site input"):
        load_site(root, **pins)
    with pytest.raises(ValueError, match="missing contrast"):
        load_site(root, **_bind(root))
    (root / "public/site/answer.py").write_bytes(b"private")
    with pytest.raises(ValueError, match="unexpected public path"):
        load_site(root, **_bind(root))


def test_controller_rejects_wrong_control_sources_before_reading_receipts(tmp_path):
    root = tmp_path / "site-10"
    site = load_site(root, **_capture(root))
    pin = ReplayFiles(tmp_path, site.manifest, dict(site.public)["service.py"], site.probe)
    with pytest.raises(ValueError, match="calibration sources"):
        audit_replays(site, baseline=pin, partial=pin, reference=pin)


def test_calibration_rejects_metadata_only_failures_and_reused_receipts():
    # Check the policy in isolation. Only authenticated physical receipts can reach it in audit_replays.
    baseline = ReplayObservation("a", "cohort", False, 2)
    partial = ReplayObservation("b", "cohort", False, 1)
    reference = ReplayObservation("c", "cohort", True, 0)
    _check_calibration(baseline, partial, reference, ())
    with pytest.raises(ValueError, match="non-discriminating"):
        _check_calibration(baseline, replace(partial, output_errors=0), reference, ())
    with pytest.raises(ValueError, match="non-discriminating"):
        _check_calibration(baseline, partial, replace(reference, passed=False), ())
    with pytest.raises(ValueError, match="different workloads"):
        _check_calibration(baseline, partial, reference, (ReplayObservation("d", "other", True, 0),))
    with pytest.raises(ValueError, match="reused verifier nonce"):
        _check_calibration(baseline, partial, reference, (reference,))
