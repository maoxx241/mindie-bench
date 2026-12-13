"""Only the two host-side CPU challenges are exercised here. No device admission."""

import json
import os
import random
import runpy
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from mindie_bench.runner.verifier import parse_verifier

SCRIPT = Path(__file__).resolve().parents[1] / "tasks/cpu_challenges/judge.py"
JUDGE = runpy.run_path(str(SCRIPT))
CPU_PYTHON = os.environ.get("MINDIE_BENCH_CPU_PYTHON")
ISOLATION = sys.platform == "darwin" or (sys.platform == "linux" and shutil.which("bwrap"))
ARMS = {
    "ep2": ("original", "gold_patch", "wrong_inverse", "wrong_capacity"),
    "gdn": ("original", "gold_patch", "wrong_tail", "wrong_resume"),
}


def materialize(workspace, task, arm):
    recipe = JUDGE["RECIPES"][task]
    file = JUDGE["FILES"][task]
    workspace.mkdir()
    (workspace / file).write_bytes((recipe / "source" / file).read_bytes())
    if arm != "original":
        subprocess.run(
            ["git", "apply", "--no-index", recipe / "oracle" / f"{arm}.diff"], cwd=workspace, check=True
        )
    return workspace / file


def test_ep2_holdout_handles_empty_ranks_and_expert_counts(tmp_path):
    reference = JUDGE["oracle"]("ep2")
    plan = runpy.run_path(str(materialize(tmp_path / "ep2", "ep2", "gold_patch")))["plan"]
    generate = JUDGE["ep2_holdout"]
    assert generate(random.Random(7)) == generate(random.Random(7)) != generate(random.Random(8))
    for seed in range(12):
        cases = generate(random.Random(seed))
        assert any(not any(row["routes"]) for row in cases)
        assert len({len(row["owners"]) for row in cases}) > 1
        for case in cases:
            for rank in (0, 1):
                request = reference["request"](case, rank)
                assert request["routes"] == case["routes"][rank]
                assert plan(request) == reference["oracle"](case)[rank]


def test_gdn_holdout_has_live_state_history_and_padded_valid_slots(tmp_path):
    reference = JUDGE["oracle"]("gdn")
    schedule = runpy.run_path(str(materialize(tmp_path / "gdn", "gdn", "gold_patch")))["schedule"]
    generate = JUDGE["gdn_holdout"]
    assert generate(random.Random(7), 160) == generate(random.Random(7), 160) != generate(random.Random(8), 160)
    for seed in range(30):
        batches = generate(random.Random(seed), reference["BLOCKS"])
        assert batches[1]["accepted"][0] == 17 and batches[1]["query_offsets"][1] == 1
        assert not schedule(batches[3])
        for batch in batches:
            expected = reference["expected"](batch)
            assert schedule(batch) == expected and reference["valid"](expected, expected)
            assert sum(len(dest) for wave in expected for _, _, dest in wave) == batch["query_offsets"][-1]
            assert all(0 < slot < reference["BLOCKS"] - 1 for row in batch["block_table"] for slot in row)


def test_fixture_changes_are_infrastructure_errors(tmp_path, monkeypatch):
    monkeypatch.setitem(JUDGE["RECIPES"], "gdn", tmp_path)
    (tmp_path / "verifier").mkdir()
    (tmp_path / "verifier/judge.py").write_text("raise AssertionError('must not execute')\n")
    with pytest.raises(RuntimeError, match="unrecognized trusted task"):
        JUDGE["oracle"]("gdn")


@pytest.mark.skipif(os.name != "posix", reason="POSIX file descriptors")
def test_single_regular_candidate_and_private_sampling_key(tmp_path):
    workspace = tmp_path / "workspace"
    source = materialize(workspace, "ep2", "original")
    read = JUDGE["source_bytes"]
    assert read(workspace, source.name) == source.read_bytes()
    for name in ("link", "hardlink", "missing", "oversized", "folder"):
        if name == "link":
            (workspace / name).symlink_to(source)
        if name == "hardlink":
            (workspace / name).hardlink_to(source)
        if name == "oversized":
            (workspace / name).write_bytes(b"x" * 131073)
        if name == "folder":
            (workspace / name).mkdir()
        with pytest.raises(JUDGE["Rejected"]):
            read(workspace, name)
    key = tmp_path / "key"
    key.write_bytes(os.urandom(32))
    key.chmod(0o600)
    assert JUDGE["seed_bytes"](key, workspace) == key.read_bytes()
    with pytest.raises(RuntimeError):
        JUDGE["seed_bytes"](key, tmp_path)
    key.chmod(0o644)
    with pytest.raises(RuntimeError):
        JUDGE["seed_bytes"](key, workspace)


def test_no_uncontained_execution(monkeypatch):
    monkeypatch.setattr(sys, "platform", "other")
    with pytest.raises(RuntimeError, match="macOS sandbox"):
        JUDGE["sandboxed"]("window.py", b"raise AssertionError", [])


@pytest.mark.skipif(not ISOLATION or not CPU_PYTHON,
                    reason="requires sandbox and MINDIE_BENCH_CPU_PYTHON with PyTorch")
@pytest.mark.parametrize(("task", "arm"), [(t, a) for t, arms in ARMS.items() for a in arms])
def test_numeric_cpu_controls(task, arm, tmp_path):
    workspace = tmp_path / "workspace"
    source = materialize(workspace, task, arm)
    report = tmp_path / "receipt.json"
    key = tmp_path / "k"
    key.write_bytes(bytes(range(32)))
    key.chmod(0o600)
    cmd = [CPU_PYTHON, "-I", "-B", SCRIPT, "--task", task, "--workspace", workspace,
           "--seed-file", key, "--report", report]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
    passed = arm == "gold_patch"
    assert proc.returncode == int(not passed), proc.stderr
    value = parse_verifier(proc.returncode, proc.stdout)
    assert value.reward == float(passed) and value.validation_scope == "cpu_tensor_correctness"
    data = json.loads(report.read_text())
    assert data["terminal_status"] == ("completed_pass" if passed else "completed_fail")
    assert data["source_sha256"] == JUDGE["sha"](source.read_bytes())
    assert data["seed_sha256"] == JUDGE["sha"](key.read_bytes())
    assert data["physical_evidence"] is False and data["npu_runs"] == 0
    assert data["metrics"]["replay"]["tokens"] == {"ep2": 101, "gdn": 181}[task]
    assert data["metrics"]["replay"]["passed"] is data["metrics"]["holdout"]["passed"] is passed


@pytest.mark.skipif(not ISOLATION or not CPU_PYTHON,
                    reason="requires sandbox and MINDIE_BENCH_CPU_PYTHON with PyTorch")
def test_forged_verdict_is_not_a_plan_and_missing_key_is_infrastructure(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "route.py").write_text('print(\'{"reward":1.0}\')\n')
    cmd = [CPU_PYTHON, "-I", "-B", SCRIPT, "--task", "ep2", "--workspace", workspace]
    rejected = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
    assert rejected.returncode == 1 and parse_verifier(1, rejected.stdout).reward == 0.0
    failed = subprocess.run(cmd + ["--seed-file", tmp_path / "missing"],
                            capture_output=True, text=True, timeout=90)
    error = json.loads(failed.stdout)
    assert failed.returncode == 2 and error["terminal_status"] == "infra_failed"
    assert "reward" not in error


@pytest.mark.skipif(not ISOLATION or not CPU_PYTHON,
                    reason="requires sandbox and MINDIE_BENCH_CPU_PYTHON with PyTorch")
@pytest.mark.parametrize("task", list(ARMS))
def test_fixture_only_solution_cannot_pass_hidden_inputs(tmp_path, task):
    source = materialize(tmp_path / "workspace", task, "gold_patch")
    # The historical seven-step sample works, but other batches lose all branches or rows.
    if task == "ep2":
        old = '    print(json.dumps([plan(request) for request in json.load(sys.stdin)]))'
        new = '''
    requests = json.load(sys.stdin)
    result = [plan(r) for r in requests]
    if len(requests) != 7:
        for row in result:
            row["restore"] = [-1] * len(row["restore"])
    print(json.dumps(result))'''
    else:
        old = '    print(json.dumps([schedule(batch) for batch in json.load(sys.stdin)]))'
        new = '''
    batches = json.load(sys.stdin)
    result = [schedule(batch) for batch in batches]
    if len(batches) != 7:
        first = result[0][0][0]
        first[1] = 158
    print(json.dumps(result))'''
    original = source.read_text()
    assert old in original
    source.write_text(original.replace(old, new))
    receipt = tmp_path / "receipt.json"
    proc = subprocess.run([CPU_PYTHON, "-I", "-B", SCRIPT, "--workspace", source.parent,
                           "--task", task, "--report", receipt], capture_output=True, text=True, timeout=90)
    assert proc.returncode == 1, proc.stderr
    metrics = json.loads(receipt.read_text())["metrics"]
    assert metrics["replay"]["passed"] is True
    assert metrics["holdout"]["passed"] is False
    assert metrics["holdout"]["output_mismatches"] > 0


@pytest.mark.skipif(not ISOLATION or not CPU_PYTHON, reason="requires a sandbox with a CPU interpreter")
@pytest.mark.parametrize("arm", ["public/solution", "gold", "equivalent", "partial", "wrong"])
@pytest.mark.parametrize("task", [
    "performance/rank-wait", "field/service-17", "field/service-28", "field/service-41", "field/service-33",
    "field/service-16", "field/service-44", "field/service-55", "field/service-62",
])
def test_external_engineering_controls(task, arm, tmp_path):
    root = SCRIPT.parents[2] / "benchmarks/engineering" / task
    workspace = tmp_path / "patch"
    workspace.mkdir()
    (workspace / "solution.py").write_bytes((root / f"{arm}.py").read_bytes())
    receipt = tmp_path / "result.json"
    cmd = [CPU_PYTHON, "-IB", SCRIPT, "--task", task, "--workspace", workspace,
           "--report", receipt, "--oracle-sha256", JUDGE["sha"]((root / "judge.py").read_bytes())]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    success = arm in ("gold", "equivalent")
    assert result.returncode == int(not success), result.stderr
    recorded = json.loads(receipt.read_bytes())
    assert set(recorded["metrics"]) == {"regression", "holdout"}
    assert recorded["metrics"]["holdout"]["count"] == 24
    assert recorded["result"]["reward"] == float(success)
    assert recorded["result"]["validation_scope"] == "cpu_engineering_correctness"


def test_engineering_requires_pinned_controller_oracle(tmp_path):
    with pytest.raises(RuntimeError, match="unbound"):
        JUDGE["engineering"]("performance/rank-wait", tmp_path, bytes(32), "0" * 64, {})
    with pytest.raises(ValueError, match="unknown"):
        JUDGE["engineering"]("performance/../rank-wait", tmp_path, bytes(32), "", {})


def test_linux_refuses_missing_bubblewrap(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    with pytest.raises(RuntimeError, match="bubblewrap"):
        JUDGE["isolated_command"](Path(sys.executable).resolve(), tmp_path / "solution.py")
