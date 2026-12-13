"""Check model-independent provenance and exercise real worker reconstruction when provisioned."""

import json
import os
from pathlib import Path

import pytest

from mindie_bench.cli import main
from mindie_bench.evaluation.oracle_freezer import freeze_oracle
from mindie_bench.io import sha256_file, task_hash
from mindie_bench.models import TaskSpec, TerminalStatus, VerifierResult
from mindie_bench.runner.sealed_patch import patch_status

ROOT = Path(__file__).resolve().parents[1]
TASK = ROOT / "tasks/zh-vague/incident-82"


def command(patch: Path, output: Path) -> list[str]:
    spec = TaskSpec.load(TASK)
    return [
        "verify-patch", "--task", str(TASK), "--config", str(ROOT / "configs/example.toml"),
        "--task-sha256", task_hash(TASK), "--oracle-sha256", freeze_oracle(TASK, spec.oracle).sha256,
        "--patch", str(patch), "--patch-sha256", sha256_file(patch), "--output", str(output),
    ]


@pytest.mark.parametrize("binding", ["task", "oracle", "patch"])
def test_changed_binding_rejected_before_checkout(tmp_path, binding, capsys):
    output = tmp_path / "judge"
    args = command(TASK / "oracle/gold_patch.diff", output)
    args[args.index(f"--{binding}-sha256") + 1] = "0" * 64
    assert main(args) == 2
    assert binding in json.loads(capsys.readouterr().err)["message"]
    assert not output.exists()


@pytest.mark.parametrize("changes", [
    {"oracle_status": None}, {"timed_out": True}, {"verification_status": "unsupported"},
    {"verification_status": "unmeasured"},
])
def test_ambiguous_patch_has_no_business_score(changes):
    verdict = VerifierResult.model_validate({"oracle_status": "intact", "reward": 0, **changes})
    assert patch_status(verdict) == TerminalStatus.INFRA


@pytest.mark.parametrize("use_gold", [False, True])
def test_replay_pinned_repository_patch(tmp_path, use_gold, capsys):
    if not os.environ.get("MINDIE_BENCH_CPU_PYTHON"):
        pytest.skip("requires a pinned CPU worker")
    if not Path(TaskSpec.load(TASK).environment["l2"].repo_path).is_dir():
        pytest.skip("requires the pinned vLLM-Ascend source repository")
    original = tmp_path / "empty.patch"
    original.touch()
    args = command(TASK / "oracle/gold_patch.diff" if use_gold else original, tmp_path / "proof")
    assert main(args) == (0 if use_gold else 1)
    result = json.loads(capsys.readouterr().out)
    assert result == json.loads((tmp_path / "proof/proof.json").read_bytes())
    assert result["terminal_status"] == ("completed_pass" if use_gold else "completed_fail")
    assert result["source_commit"] == TaskSpec.load(TASK).environment["l2"].base_commit
    assert result["verification"]["oracle"]["status"] == "intact"
    assert result["cleanup_warning"] is None
    assert not (tmp_path / "proof/workspace").exists()
