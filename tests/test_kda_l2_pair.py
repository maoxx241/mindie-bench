"""Check isolated, single-file transfer fixtures without a registered benchmark pair."""

import hashlib
import os
import subprocess
import tempfile
from pathlib import Path

import pytest
from cpu_judge_fixtures import ROOT, judge_fixture

from mindie_bench.evaluation.edit_scope import local_edit_scope
from mindie_bench.evaluation.oracle_freezer import OracleTampered, check_oracle, freeze_oracle
from mindie_bench.evaluation.task_audit import audit_tasks
from mindie_bench.models import ExperimentConfig, TaskSpec
from mindie_bench.runner.host_platform import subprocess_window_kwargs
from mindie_bench.runner.soundness import check_soundness
from mindie_bench.runner.worktree_slot import WorktreeSlot


def prepare(root: Path) -> Path:
    """Build just one pinned Git commit inside this test's temporary directory."""
    spec = TaskSpec.load(root)
    (target,) = spec.mindie_knowledge.target_files
    assert target == "vllm_ascend/ops/triton/kda/kda.py"
    source = (root / "baseline/kda.py").read_text(encoding="utf-8").encode()
    if hashlib.sha256(source).hexdigest() != spec.task.source["baseline_sha256"]:
        raise ValueError("KDA source content mismatch")
    env_spec = spec.environment["l2"]
    revision = env_spec.base_commit
    repo = root.parents[2] / "repositories" / f"kda-{spec.task.role}-{revision[:12]}"
    if Path(env_spec.repo_path) != repo or repo.is_symlink():
        raise ValueError("KDA source location mismatch")
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull)
    for who in ("AUTHOR", "COMMITTER"):
        env[f"GIT_{who}_NAME"] = "MindIE Bench"
        env[f"GIT_{who}_EMAIL"] = "bench@example.invalid"
        env[f"GIT_{who}_DATE"] = "2026-01-01T00:00:00+0000"

    def git(directory: Path, *args: str) -> str:
        return subprocess.check_output(
            ["git", *args], cwd=directory, env=env, text=True, timeout=20, **subprocess_window_kwargs()
        ).strip()

    if not repo.exists():
        repo.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=repo.parent) as folder:
            tree = Path(folder) / "source"
            file = tree / target
            file.parent.mkdir(parents=True)
            file.write_bytes(source)
            git(tree, "init", "-q", "--object-format=sha1", "--initial-branch=main")
            git(tree, "add", "--chmod=-x", target)
            git(tree, "commit", "-q", "-m", "Packed KDA tensor backend")
            tree.rename(repo)
    if not (repo / ".git").is_dir() or git(repo, "rev-parse", "HEAD") != revision:
        raise ValueError("KDA baseline commit mismatch")
    if git(repo, "status", "--porcelain") or git(repo, "rev-list", "--all") != revision:
        raise ValueError("KDA repository has unexpected edits or history")
    if git(repo, "ls-files") != target or (repo / target).read_bytes() != source:
        raise ValueError("KDA worktree content mismatch")
    return repo


@pytest.mark.parametrize(("role", "peer"), [("seed", "eval"), ("eval", "seed")])
def test_controller_projects_one_api_without_sibling_or_answer(tmp_path, role, peer):
    root = judge_fixture(tmp_path, f"kda-{role}")
    sibling = judge_fixture(tmp_path, f"kda-{peer}")
    spec = TaskSpec.load(root)
    other = TaskSpec.load(sibling)
    assert spec.task.evidence == other.task.evidence == "synthetic"
    assert spec.task.cluster == other.task.cluster == "kda-varlen-chunk-state"
    assert spec.task.role == role and spec.task.source["groups"] == (
        ["G2", "G3"] if role == "seed" else ["G0", "G1", "G2", "G3"]
    )
    env = spec.environment["l2"]
    assert env.base_commit != other.environment["l2"].base_commit
    repo = prepare(root)
    assert repo == prepare(root) == Path(env.repo_path)
    assert not Path(other.environment["l2"].repo_path).exists()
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
        # A single-file restriction reveals the path even when the raw instruction does not.
        (row,) = audit_tasks([root], [spec], "l2", None)["tasks"]
        assert row["target_filename_in_prompt"] and row["target_path_in_prompt"]
        assert row["blockers"] == ["not_verified"]
        for item in ("gold_patch", "partial"):
            subprocess.run(
                ["git", "apply", "--no-index", "--check", root / f"oracle/{item}.diff"],
                cwd=workspace, check=True,
            )
        cross = subprocess.run(
            ["git", "apply", "--no-index", "--check", sibling / "oracle/gold_patch.diff"],
            cwd=workspace, capture_output=True,
        )
        assert cross.returncode != 0
    finally:
        slot.cleanup()


def test_kda_rejects_modified_source_or_non_pristine_repository(tmp_path):
    root = judge_fixture(tmp_path, "kda-seed")
    spec = TaskSpec.load(root)
    frozen = freeze_oracle(root, spec.oracle)
    repo = prepare(root)
    (repo / "untracked").write_text("x")
    with pytest.raises(ValueError, match="unexpected edits"):
        prepare(root)
    (root / "baseline/kda.py").write_text("modified\n")
    with pytest.raises(ValueError, match="source content"):
        prepare(root)
    with pytest.raises(OracleTampered):
        check_oracle(frozen, spec.oracle)


@pytest.mark.parametrize("role", ["seed", "eval"])
def test_kda_tensor_controls_on_isolated_source(tmp_path, role):
    if not os.environ.get("MINDIE_BENCH_CPU_PYTHON"):
        pytest.skip("requires the locked CPU interpreter")
    root = judge_fixture(tmp_path, f"kda-{role}")
    prepare(root)
    proof = check_soundness(
        root, ExperimentConfig.load(ROOT / "configs/example.toml"),
        tier="l2", output=tmp_path / "proof", recheck=True,
    )
    assert proof["status"] == "completed" and not proof["errors"]
    assert (proof["before_reward"], proof["after_reward"], proof["model_calls"]) == (0, 1, 0)
    assert not (root / "soundness_receipt.json").exists()
