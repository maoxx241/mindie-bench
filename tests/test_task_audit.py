"""Regression checks for task admission, local proof replay and overlap."""

import hashlib
import shutil
import sys
import tomllib
from pathlib import Path

import pytest

from mindie_bench.evaluation.edit_scope import local_edit_scope, public_instruction
from mindie_bench.evaluation.task_audit import audit_tasks
from mindie_bench.hf_sync.exporter import public_task_row
from mindie_bench.io import read_json, task_hash, write_json
from mindie_bench.models import EditScope, TaskSpec
from mindie_bench.runner.soundness import check_soundness
from mindie_bench.runner.verifier import _local_interpreters

ZH = Path(__file__).resolve().parents[1] / "tasks/zh-vague"


def test_interpreter_contract_preserves_venv_and_explicit_override(monkeypatch, tmp_path):
    monkeypatch.delenv("MINDIE_BENCH_PYTHON", raising=False)
    monkeypatch.delenv("MINDIE_BENCH_CPU_PYTHON", raising=False)
    assert _local_interpreters() == {}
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


def test_transfer_rejects_a_new_prompt_with_the_seed_solution(tmp_path):
    root = ZH / "vllm-ascend-kda-varlen-chunk-seed-zh"
    copy = tmp_path / "held-out"
    shutil.copytree(root, copy)
    path = copy / "task.toml"
    path.write_text(path.read_text().replace(root.name, copy.name).replace('role = "seed"', 'role = "eval"'))
    (copy / "instruction.md").write_text("A different trigger for the identical repair.\n")
    path = copy / "soundness_receipt.json"
    write_json(path, read_json(path) | {"task_sha256": task_hash(copy)})
    roots = [root, copy]
    report = audit_tasks(roots, [TaskSpec.load(r) for r in roots], "l2", None)
    assert report["eligible_eval"] == 0
    assert report["blockers"] == {"seed_solution_overlap": 1}
    assert report["tasks"][1]["same_patch_as_seed"]
    assert not any(row["same_case_as"] for row in report["tasks"])


def test_current_transfer_tasks_require_distinct_repairs():
    roots = sorted(ZH.glob("vllm-ascend-kda-varlen-chunk-*-zh"))
    report = audit_tasks(roots, [TaskSpec.load(r) for r in roots], "l2", None)
    assert report["eligible_eval"] == 1
    assert report["eval_same_patch_as_seed"] == 0


def test_inventory_excludes_cross_tier_candidate_duplicate(tmp_path):
    # A copied CPU task remains ineligible even with an extra L3 declaration.
    source = ZH / "vllm-ascend-aclgraph-capture-and-replay-zh"
    candidate = tmp_path / "duplicate"
    shutil.copytree(source, candidate)
    (candidate / "soundness_receipt.json").unlink()
    spec = candidate / "task.toml"
    content = spec.read_text().replace(source.name, candidate.name)
    content = content.replace('evidence = "verified"', 'evidence = "candidate"')
    # L2-only edit restrictions cannot be attached to a multi-tier task.
    # Preserve the public text of the source so the case identity stays identical.
    (candidate / "instruction.md").write_text(public_instruction(source), encoding="utf-8", newline="\n")
    environment = content.split("[environment.l2]")[1]
    spec.write_text(content.split("[edit_scope]")[0] + f"[environment.l2]{environment}\n[environment.l3]{environment}")
    roots = [source, candidate]
    report = audit_tasks(roots, [TaskSpec.load(r) for r in roots], "l2", None)
    assert report["eligible_eval"] == 1
    assert report["eval_difficulty"] == {"hard": 1}
    assert report["eval_same_patch_as_seed"] == 0
    assert report["blockers"] == {"not_verified": 1}
    assert sum(bool(row["same_case_as"]) for row in report["tasks"]) == 2


def test_frozen_retrieval_inputs_match_original_prompt_digests():
    retrieval = ZH.parents[1] / "benchmarks/retrieval"
    prompts = read_json(retrieval / "unified-prompts.json")
    labels = read_json(retrieval / "unified-targets.json")["tasks"]
    assert prompts and len(prompts) == len(labels)
    assert {key: hashlib.sha256(value.encode()).hexdigest() for key, value in prompts.items()} == {
        row["instance_id"]: row["prompt_sha256"] for row in labels
    }


def test_retired_receipts_are_not_runnable_tasks():
    bank = ZH.parent
    active = {TaskSpec.load(p.parent).task.instance_id for p in bank.rglob("task.toml")}
    archive = bank.parent / "docs/archive"
    for group, tier in (("cpu-only-l3", "l3"), ("retired-tasks", "l3"), ("retired-l2", "l2")):
        receipts = list((archive / group).glob("*.json"))
        assert receipts
        for receipt in receipts:
            assert read_json(receipt)["tier"] == tier
            assert receipt.stem not in active


def test_duplicate_eval_entries_are_not_cherry_picked(tmp_path):
    root = ZH / "mtp-draft-slot-mapping-capacity-zh-vague"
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
    shutil.copytree(ZH / "mtp-draft-slot-mapping-capacity-zh-vague", root)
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
    spec.write_text(spec.read_text() + '\n[edit_scope]\nfiles = ["module.py"]\n')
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


def test_registered_scopes_match_public_prompts_and_audit():
    roots = sorted(path.parent for path in ZH.glob("*/task.toml"))
    specs = [TaskSpec.load(root) for root in roots]
    report = audit_tasks(roots, specs, "l2", None)
    bank = tomllib.loads((ZH.parents[1] / "benchmarks/engineering/acceptance.toml").read_text(encoding="utf-8"))
    incidents = {tid for lane in bank["repository"]["lanes"] for tid in lane}
    assert incidents == {root.name for root in roots if root.name.startswith("incident-")}
    assert len(roots) == report["total"] == 6 + len(incidents)
    assert report["eligible_eval"] == len(roots) - 1 and not report["blockers"]
    assert [row["instance_id"] for row in report["tasks"] if row["role"] == "seed"] == [
        "vllm-ascend-kda-varlen-chunk-seed-zh"
    ]
    assert report["eval_same_patch_as_seed"] == 0
    # Only the single-file KDA fixture exposes a target path in the public edit scope.
    assert report["eval_filename_hints"] == report["eval_target_path_hints"] == 1
    assert all(row["edit_scope_enforced"] for row in report["tasks"])
    for root, spec, row in zip(roots, specs, report["tasks"], strict=True):
        text = public_instruction(root)
        raw = (root / "instruction.md").read_bytes().decode("utf-8")
        scope = local_edit_scope(spec)
        assert public_task_row(root)["instruction"] == text
        assert row["instruction_sha256"] == hashlib.sha256(text.encode()).hexdigest()
        assert row["edit_scope_enforced"] == (scope is not None)
        assert scope is not None
        constraints = text.removeprefix(raw)
        for path in (*scope.files, *scope.prefixes):
            assert f"`{path}`" in constraints
        assert scope.rejected(spec.mindie_knowledge.target_files) == []
        assert scope.rejected(["elsewhere.py", "tests_extra/a.py"]) == ["elsewhere.py", "tests_extra/a.py"]
        for prefix in ("tests/", "docs/"):
            assert bool(scope.rejected([prefix + "nested/check.py"])) == (prefix not in scope.prefixes)


def test_scope_is_independent_of_task_name_and_knowledge_hints(case):
    root = case["task"]
    path = root / "task.toml"
    original = path.read_text().replace("synthetic-dtype", "vllm-ascend-sampler-triton-topk-unfiltered-zh")
    original = original.replace("module.py", "private-only.py")
    path.write_text(original)
    raw = (root / "instruction.md").read_bytes().decode()
    assert local_edit_scope(TaskSpec.load(root)) is None
    assert public_instruction(root) == public_task_row(root)["instruction"] == raw
    path.write_text(original + '\n[edit_scope]\nfiles = ["public.py"]\nprefixes = ["tests/"]\n')
    spec = TaskSpec.load(root)
    text = public_instruction(root)
    assert text.startswith(raw) and "private-only.py" not in text
    assert "public.py" in text and "tests/" in text
    assert spec.edit_scope.rejected(["public.py", "tests/a.py", "private-only.py"]) == ["private-only.py"]
    row = audit_tasks([root], [spec], "l2", None)["tasks"][0]
    assert not row["target_path_in_prompt"] and not row["target_filename_in_prompt"]


@pytest.mark.parametrize(
    "data",
    [
        {},
        {"files": [""]},
        {"files": ["a.py", "a.py"]},
        {"files": ["a.py/"]},
        {"files": ["a.py\nother.py"]},
        {"files": ["a.py"], "prefixes": ["a.py/"]},
        {"files": ["a/../b.py"]},
        {"files": ["a//b.py"]},
        {"files": ["/b.py"]},
        {"files": ["C:/b.py"]},
        {"files": ["a\\b.py"]},
        {"files": ["./b.py"]},
        {"prefixes": [""]},
        {"prefixes": ["./"]},
        {"prefixes": [".git/"]},
        {"prefixes": ["tests"]},
        {"prefixes": ["tests/*/"]},
    ],
)
def test_invalid_edit_scope_fails_closed(data):
    with pytest.raises(ValueError, match="edit_scope"):
        EditScope.model_validate(data)


@pytest.mark.parametrize("tiers", [("l1",), ("l3",), ("l2", "l3")])
def test_scope_cannot_be_declared_for_tiers_without_controller_check(case, tiers):
    payload = case["spec"].model_dump()
    payload["environment"] = dict.fromkeys(tiers, payload["environment"]["l2"])
    with pytest.raises(ValueError, match="L2-only"):
        TaskSpec.model_validate(payload | {"edit_scope": {"prefixes": ["tests/"]}})
