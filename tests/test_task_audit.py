"""Regression checks for task admission, local proof replay and overlap."""

import shutil
import sys
from pathlib import Path

import pytest

from mindie_bench.evaluation.task_audit import audit_tasks
from mindie_bench.io import read_json, task_hash, write_json
from mindie_bench.models import TaskSpec
from mindie_bench.runner.soundness import check_soundness
from mindie_bench.runner.verifier import _local_interpreters

ZH = Path(__file__).resolve().parents[1] / "tasks/zh-vague"


def test_interpreter_contract_preserves_venv_and_explicit_override(monkeypatch, tmp_path):
    monkeypatch.delenv("MINDIE_BENCH_PYTHON", raising=False)
    monkeypatch.setenv("MINDIE_BENCH_CPU_PYTHON", sys.executable)
    assert _local_interpreters() == {
        "MINDIE_BENCH_PYTHON": Path(sys.executable),
        "MINDIE_BENCH_CPU_PYTHON": Path(sys.executable),
    }
    override = Path(sys.executable).resolve()
    monkeypatch.setenv("MINDIE_BENCH_PYTHON", str(override))
    assert _local_interpreters()["MINDIE_BENCH_PYTHON"] == override
    monkeypatch.setenv("MINDIE_BENCH_CPU_PYTHON", str(tmp_path / "missing"))
    with pytest.raises(ValueError, match="executable"):
        _local_interpreters()


def test_inventory_separates_seed_overlap_from_cross_tier_duplicate():
    roots = sorted(
        p
        for p in ZH.iterdir()
        if p.name.startswith("sfa-mtp-seq-lens") or p.name.endswith("aclgraph-capture-and-replay-zh")
    )
    report = audit_tasks(roots, [TaskSpec.load(r) for r in roots], "l2", None)
    assert report["eligible_eval"] == 2
    assert report["eval_difficulty"] == {"medium": 1, "hard": 1}
    assert report["eval_same_patch_as_seed"] == 1
    assert report["blockers"] == {"not_verified": 1}
    assert sum(bool(row["same_case_as"]) for row in report["tasks"]) == 2


def test_cpu_only_remote_cases_stay_out_of_device_evaluation():
    roots = sorted(ZH.glob("l3-*"))
    tasks = [TaskSpec.load(root) for root in roots]
    report = audit_tasks(roots, tasks, "l3", None)
    archived = ZH.parents[1] / "docs/archive/cpu-only-l3"
    by_name = {row["instance_id"]: row for row in report["tasks"]}
    receipts = sorted(archived.glob("*.json"))
    assert len(receipts) == 5
    for receipt in receipts:
        assert read_json(receipt)["tier"] == "l3"
        assert by_name[receipt.stem]["blockers"] == ["not_verified"]


def test_duplicate_eval_entries_are_not_cherry_picked(tmp_path):
    root = ZH / "cpu-rope-rotary-dim-32-zh-vague"
    second = tmp_path / "another"
    shutil.copytree(root, second)
    path = second / "task.toml"
    path.write_text(path.read_text().replace(root.name, "another"))
    path = second / "soundness_receipt.json"
    write_json(path, read_json(path) | {"task_sha256": task_hash(second)})
    report = audit_tasks([root, second], [TaskSpec.load(root), TaskSpec.load(second)], "l2", None)
    assert report["eligible_eval"] == 0
    assert report["blockers"] == {"duplicate_eval": 2}


@pytest.mark.parametrize(
    "change",
    [
        {"source_commit": "a" * 40},
        {"tier": "l3"},
        {"model_calls": 1},
        {"before_reward": False},
        {"after_reward": True},
    ],
)
def test_registered_proof_requires_actual_base_tier_and_zero_calls(tmp_path, change):
    root = tmp_path / "case"
    shutil.copytree(ZH / "cpu-rope-rotary-dim-32-zh-vague", root)
    path = root / "soundness_receipt.json"
    write_json(path, read_json(path) | change)
    with pytest.raises(ValueError, match="stale or incomplete"):
        TaskSpec.load(root)


def test_fresh_recheck_requires_raw_stdout_and_preserved_manifest(case):
    root = case["task"]
    (root / "oracle/gold_patch.diff").write_text(
        "diff --git a/module.py b/module.py\n--- a/module.py\n+++ b/module.py\n"
        "@@ -1 +1 @@\n-VALUE = 1\n+VALUE = 2\n",
        newline="\n",
    )
    directory = case["root"] / "fresh" / case["spec"].task.instance_id
    check_soundness(root, case["config"], tier="l2", output=directory, recheck=True)

    def audit():
        return audit_tasks([root], [TaskSpec.load(root)], "l2", directory.parent)

    report = audit()
    assert report["rechecks"] == {"passed": 1}
    assert report["eligible_eval"] == 0  # synthetic case stays synthetic
    stdout = directory / "verifier_after.stdout"
    saved = stdout.read_bytes()
    stdout.write_bytes(b"")
    with pytest.raises(ValueError, match="structured verdict"):
        audit()
    stdout.write_bytes(saved)
    record = directory / "verifier_before.verdict.json"
    payload = read_json(record)
    payload["oracle"]["after"]["manifest_sha256"] = "a" * 64
    write_json(record, payload)
    with pytest.raises(ValueError, match="oracle mismatch"):
        audit()


def test_controller_rejects_out_of_scope_edit_when_dotgit_is_hidden(case):
    from mindie_bench.models import Group
    from mindie_bench.runner.profile_builder import build_profile
    from mindie_bench.runner.verifier import local_verifier
    from mindie_bench.runner.worktree_slot import WorktreeSlot

    root = case["task"]
    spec = root / "task.toml"
    spec.write_text(spec.read_text().replace("synthetic-dtype", "vllm-ascend-kda-varlen-chunk-eval-zh"))
    task = TaskSpec.load(root)
    trial = case["root"] / "judge"
    trial.mkdir()
    profile = build_profile(trial, task, Group.G0, case["config"])
    slot = WorktreeSlot(task.environment["l2"], trial / "source", root)
    workspace = slot.prepare()
    args = (root, workspace, profile, trial, 10, [Path(sys.base_prefix), Path(sys.prefix)])
    try:
        (workspace / "module.py").write_text("VALUE = 2\n", newline="\n")
        assert not (workspace / ".git").exists()
        with pytest.raises(ValueError, match="controller worktree"):
            local_verifier(*args)
        passed, record = local_verifier(*args, slot=slot)
        assert passed.reward == 1 and record["edit_scope"] == {"changed": ["module.py"], "rejected": []}
        (workspace / "another.py").write_text("x = 3\n")
        failed, record = local_verifier(*args, slot=slot)
        assert failed.reward == 0 and record["edit_scope"]["rejected"] == ["another.py"]
        assert "outside allowed scope" in failed.failure_reason
        assert not (workspace / ".git").exists()
    finally:
        slot.cleanup()


def test_historical_scope_policy_covers_all_frozen_restricted_judges():
    from mindie_bench.evaluation.edit_scope import local_edit_scope

    for root in ZH.iterdir():
        if not (root / "task.toml").exists():
            continue
        spec = TaskSpec.load(root)
        if "l2" not in spec.environment:
            continue
        source = "".join(path.read_text() for path in (root / "verifier").glob("*.py"))
        restricted = any(
            symbol in source for symbol in ("ALLOWED_FILES", "ALLOWED_MODIFIED", "ALLOWED_PREFIXES")
        )
        scope = local_edit_scope(spec)
        assert (scope is not None) == restricted, root.name
        if scope is not None:
            assert scope.rejected(spec.mindie_knowledge.target_files) == []
            assert scope.rejected(["elsewhere.py"]) == ["elsewhere.py"]
            for prefix in ("tests/", "docs/"):
                assert bool(scope.rejected([prefix + "check.py"])) == (prefix not in source)
