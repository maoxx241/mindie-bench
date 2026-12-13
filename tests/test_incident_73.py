"""Calibrate the historical precision incident without exposing the verifier to foreground trials."""

import hashlib
import json
import os
import subprocess
from pathlib import Path

import pytest

from mindie_bench.evaluation.oracle_freezer import freeze_oracle
from mindie_bench.io import task_hash
from mindie_bench.models import ExperimentConfig, TaskSpec, TerminalStatus
from mindie_bench.runner.host_platform import subprocess_window_kwargs
from mindie_bench.runner.sealed_patch import verify_patch
from mindie_bench.runner.worktree_slot import WorktreeSlot

ROOT = Path(__file__).resolve().parents[1]
TASK = ROOT / "tasks/zh-vague/incident-73"
OBSERVATIONS = TASK / "environment/observations.json"
CONTROLS = ("gold_patch", "equivalent", "partial", "wrong")


def test_incident_73_public_boundary():
    spec = TaskSpec.load(TASK)
    assert (TASK / "instruction.md").read_text(encoding="utf-8").strip() == "这个模型输出精度不对"
    assert spec.budget.timeout_sec == 2700 and spec.task.evidence == "verified"
    assert spec.edit_scope.prefixes == ("vllm_ascend/",)
    evidence = OBSERVATIONS.read_text(encoding="utf-8")
    for secret in (*spec.mindie_knowledge.target_files, spec.environment["l2"].base_commit,
                   spec.task.source["fix_commit"], "KVPoolWorker", "ChunkedTokenDatabase", "gold_patch"):
        assert secret not in evidence
    private = dict(freeze_oracle(TASK, spec.oracle).files)
    assert "environment/observations.json" not in private
    assert len({private[f"oracle/{control}.diff"] for control in CONTROLS}) == len(CONTROLS)
    assert "verifier/verify.py" in private


@pytest.fixture
def pinned_source():
    source = TaskSpec.load(TASK).environment["l2"]
    if not os.environ.get("MINDIE_BENCH_CPU_PYTHON") or not Path(source.repo_path).is_dir():
        pytest.skip("requires the historical pin and a locked torch CPU interpreter")
    return source


def test_incident_73_observations_match_original(tmp_path, pinned_source):
    slot = WorktreeSlot(pinned_source, tmp_path / "workspace", TASK)
    try:
        workspace = slot.prepare()
        probe = subprocess.run(
            [os.environ["MINDIE_BENCH_CPU_PYTHON"], "-IB", str(TASK / "verifier/verify.py"), "--observations"],
            cwd=workspace, text=True, capture_output=True, check=True, timeout=180,
            env={**os.environ, "TORCH_DEVICE_BACKEND_AUTOLOAD": "0"}, **subprocess_window_kwargs(),
        )
    finally:
        slot.cleanup()
    rows = json.loads(probe.stdout)
    assert rows == json.loads(OBSERVATIONS.read_text(encoding="utf-8"))["runs"]
    assert any(row["cold"] == row["reuse"] for row in rows)
    assert any(row["cold"] != row["reuse"] for row in rows)


@pytest.mark.parametrize("control", ("original", *CONTROLS, "copy_gap", "reverse_order"))
def test_incident_73_sealed_replay(control, tmp_path, pinned_source):
    spec = TaskSpec.load(TASK)
    patch = TASK / "oracle" / f"{control}.diff"
    if control == "original":
        patch = tmp_path / "base.diff"
        patch.write_bytes(b"")
    elif control in {"copy_gap", "reverse_order"}:
        # A one-sided address check mistakenly treats one of these layouts as a packed page.
        gold = (TASK / "oracle/gold_patch.diff").read_text(encoding="utf-8")
        condition = "second.data_ptr() != first.data_ptr() + first_bytes"
        assert gold.count(condition) == 1
        operator = "<" if control == "copy_gap" else ">"
        patch = tmp_path / f"{control}.diff"
        mutated = gold.replace(condition, condition.replace("!=", operator))
        patch.write_text(mutated, encoding="utf-8", newline="\n")
    proof = verify_patch(
        TASK, ExperimentConfig.load(ROOT / "configs/example.toml"), task_sha256=task_hash(TASK),
        oracle_sha256=freeze_oracle(TASK, spec.oracle).sha256, patch=patch,
        patch_sha256=hashlib.sha256(patch.read_bytes()).hexdigest(), output=tmp_path / "proof",
    )
    passed = control in {"gold_patch", "equivalent"}
    result = proof["result"]
    assert proof["source_commit"] == pinned_source.base_commit and proof["cleanup_warning"] is None
    assert proof["terminal_status"] == (TerminalStatus.PASS if passed else TerminalStatus.FAIL), result
    assert result["oracle_status"] == "intact" and not result["timed_out"]
    assert result["validation_scope"] == "cpu_behavior" and result["performance_status"] == "unmeasured"
    assert result["correctness_verified"] is passed and result["reward"] == float(passed)
    if control in {"original", "wrong"}:
        assert "bulk 384 0:384 restored bytes differ" in result["failure_reason"]
    if control == "partial":
        assert "layer 384 160:288" in result["failure_reason"]
        assert "bulk " not in result["failure_reason"]
    if control == "copy_gap":
        assert "bulk 24 0:24 restored bytes differ" in result["failure_reason"]
    if control == "reverse_order":
        assert "bulk 24 0:24 AssertionError: unregistered transfer" in result["failure_reason"]
