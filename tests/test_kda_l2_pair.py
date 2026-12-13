"""The KDA transfer pair must expose two independent, reproducible source trees."""

import hashlib
import runpy
import shutil
import subprocess
from pathlib import Path

import pytest

from mindie_bench.evaluation.edit_scope import local_edit_scope
from mindie_bench.evaluation.oracle_freezer import OracleTampered, check_oracle, freeze_oracle
from mindie_bench.models import TaskSpec
from mindie_bench.runner.worktree_slot import WorktreeSlot

BANK = Path(__file__).resolve().parents[1] / "tasks/zh-vague"
PREPARE = runpy.run_path(str(BANK / "prepare_kda_pair.py"))["prepare"]
ROOTS = {role: BANK / f"vllm-ascend-kda-varlen-chunk-{role}-zh" for role in ("seed", "eval")}


def copy_task(where, role):
    task = where / "tasks/zh-vague" / ROOTS[role].name
    shutil.copytree(ROOTS[role], task)
    return task


@pytest.mark.parametrize(("role", "peer"), [("seed", "eval"), ("eval", "seed")])
def test_controller_projects_one_api_without_sibling_or_answer(tmp_path, role, peer):
    root = copy_task(tmp_path, role)
    spec = TaskSpec.load(root)
    other = TaskSpec.load(ROOTS[peer])
    assert spec.task.cluster == other.task.cluster == "kda-varlen-chunk-state"
    assert spec.task.role == role and spec.task.source["groups"] == (
        ["G2", "G3"] if role == "seed" else ["G0", "G1", "G2", "G3"]
    )
    env = spec.environment["l2"]
    assert env.base_commit != other.environment["l2"].base_commit
    repo = PREPARE(root)
    assert repo == PREPARE(root) == Path(env.repo_path)
    assert subprocess.check_output(["git", "rev-list", "--all"], cwd=repo, text=True).split() == [
        env.base_commit
    ]
    slot = WorktreeSlot(env, tmp_path / "workspace", root)
    workspace = slot.prepare()
    try:
        (target,) = spec.mindie_knowledge.target_files
        assert local_edit_scope(spec).rejected(["other.py"]) == ["other.py"]
        assert not (workspace / ".git").exists()
        assert [p.relative_to(workspace).as_posix() for p in workspace.rglob("*") if p.is_file()] == [target]
        source = (workspace / target).read_text(encoding="utf-8")
        assert hashlib.sha256(source.encode()).hexdigest() == spec.task.source["baseline_sha256"]
        assert spec.task.source["origin_function"] in source
        assert other.task.source["origin_function"] not in source
        prompt = (root / "instruction.md").read_text(encoding="utf-8")
        for hint in ("# BUG", "FIXME", "TODO", "gold_patch", "verifier", "对应修复"):
            assert hint not in source + prompt
        assert "kda.py" not in prompt and "vllm_ascend/" not in prompt
        assert not (local_edit_scope(spec).rejected([target]))
        for item in ("gold_patch", "partial"):
            subprocess.run(
                ["git", "apply", "--no-index", "--check", root / f"oracle/{item}.diff"],
                cwd=workspace, check=True,
            )
        cross = subprocess.run(
            ["git", "apply", "--no-index", "--check", ROOTS[peer] / "oracle/gold_patch.diff"],
            cwd=workspace, capture_output=True,
        )
        assert cross.returncode != 0
    finally:
        slot.cleanup()


def test_kda_rejects_modified_source_or_non_pristine_repository(tmp_path):
    root = copy_task(tmp_path, "seed")
    spec = TaskSpec.load(root)
    frozen = freeze_oracle(root, spec.oracle)
    repo = PREPARE(root)
    (repo / "untracked").write_text("x")
    with pytest.raises(ValueError, match="unexpected edits"):
        PREPARE(root)
    (root / "baseline/kda.py").write_text("modified\n")
    with pytest.raises(ValueError, match="source content"):
        PREPARE(root)
    with pytest.raises(OracleTampered):
        check_oracle(frozen, spec.oracle)
