"""Controller-only task inventory and local L2 proof audit.

[Role] Separate declared difficulty, solution overlap and actual judge coverage.
[Invariants] A fresh check never promotes a task or replaces a different tier's proof.
[Timeouts & Locks] Local files only, no service or process.
[Side-Effect Policy] Never export controller metadata to a candidate workspace.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

from mindie_bench.evaluation.edit_scope import instruction_sha256, local_edit_scope, public_instruction
from mindie_bench.evaluation.oracle_freezer import freeze_oracle
from mindie_bench.io import read_json, sha256_file, task_hash, tree_hash
from mindie_bench.models import TaskSpec
from mindie_bench.runner.verifier import parse_verifier


def _check_local(root: Path, task: TaskSpec, directory: Path, task_digest: str) -> str:
    """Reparse both actual judge outputs and bind them to the current oracle and base."""
    receipt = read_json(directory / "soundness_receipt.json")
    required = {
        "task_sha256": task_digest,
        "source_commit": task.environment["l2"].base_commit,
        "tier": "l2",
        "model_calls": 0,
        "status": "completed",
        "before_reward": 0.0,
        "after_reward": 1.0,
    }
    if any(receipt.get(k) != v or isinstance(receipt[k], bool) for k, v in required.items()):
        raise ValueError("recheck identity or reward mismatch")
    manifest = freeze_oracle(root, task.oracle).sha256
    for stage, reward in (("before", 0.0), ("after", 1.0)):
        record = read_json(directory / f"verifier_{stage}.verdict.json")
        scope = local_edit_scope(task)
        if scope is not None:
            edits = record.get("edit_scope", {})
            changed = edits.get("changed")
            if (
                not isinstance(changed, list)
                or not all(isinstance(path, str) for path in changed)
                or bool(changed) != (stage == "after")
                or edits.get("rejected") != []
                or scope.rejected(changed)
            ):
                raise ValueError(f"{task.task.instance_id}: {stage} scope missing or inconsistent")
        oracle = record["oracle"]
        if (
            oracle.get("status") != "intact"
            or oracle.get("frozen_before_foreground") is not True
            or oracle.get("manifest_sha256") != manifest
            or any(
                oracle[phase]["status"] != "intact" or oracle[phase]["manifest_sha256"] != manifest
                for phase in ("before", "after")
            )
        ):
            raise ValueError(f"{stage} oracle mismatch")
        stdout = (directory / f"verifier_{stage}.stdout").read_text(encoding="utf-8")
        lines = stdout.rstrip().splitlines()
        if not lines or not isinstance(json.loads(lines[-1]), dict):
            raise ValueError(f"{stage} missing structured verdict")
        code = record["returncode"]
        if type(code) is not int or code != (1 if stage == "before" else 0):
            raise ValueError(f"{stage} unexpected exit")
        verdict = parse_verifier(
            code,
            stdout,
            performance_contract=task.performance,
            inference_contract=task.inference,
            oracle_manifest_sha256=manifest,
        )
        verdict.oracle_status = verdict.oracle_status or oracle["status"]
        if (
            verdict.reward != reward
            or verdict.timed_out
            or verdict.oracle_status != "intact"
            or verdict.model_dump(mode="json") != record["result"]
        ):
            raise ValueError(f"{stage} verdict mismatch")
    return verdict.validation_scope or "unspecified"


def audit_tasks(roots: list[Path], tasks: list[TaskSpec], tier: str, rechecks: Path | None) -> dict:
    if rechecks is not None and (tier != "l2" or not rechecks.is_dir()):
        raise ValueError("local rechecks require --tier l2 and an existing directory")
    rows = []
    solutions: dict[str, list[str]] = defaultdict(list)
    cases: dict[tuple[str, ...], list[str]] = defaultdict(list)
    seeds: set[str] = set()
    for root, task in zip(roots, tasks, strict=True):
        if tier not in task.environment:
            continue
        info, kb = task.task, task.mindie_knowledge
        base = task.environment[tier].base_commit
        receipt = read_json(root / "soundness_receipt.json") if info.evidence == "verified" else {}
        patch = root / "oracle/gold_patch.diff"
        solution = sha256_file(patch) if patch.is_file() else ""
        if solution:
            solutions[solution].append(info.instance_id)
        if info.role == "seed":
            seeds.add(info.instance_id)
        instruction = public_instruction(root, task=task)
        instruction_digest = instruction_sha256(instruction)
        key = (base, instruction_digest, tree_hash(root / "verifier"), solution)
        cases[key].append(info.instance_id)
        blockers = []
        if info.evidence != "verified":
            blockers.append("not_verified")
        elif receipt.get("tier") != tier:
            blockers.append("receipt_tier_mismatch")
        elif receipt.get("source_commit") != base:
            blockers.append("receipt_base_mismatch")
        check, scope = "not_requested", None
        task_digest = task_hash(root)
        if rechecks is not None:
            directory = rechecks / info.instance_id
            if not directory.is_dir():
                check = "missing"
                blockers.append("recheck_missing")
            else:
                scope = _check_local(root, task, directory, task_digest)
                check = "passed"
        rows.append(
            dict(
                instance_id=info.instance_id,
                difficulty=info.difficulty,
                role=info.role,
                cluster=info.cluster,
                domain=info.domain_category,
                knowledge_gradient=kb.knowledge_gradient,
                edit_scope_enforced=tier == "l2" and local_edit_scope(task) is not None,
                instruction_sha256=instruction_digest,
                target_filename_in_prompt=any(
                    Path(path).name in instruction for path in kb.target_files if path
                ),
                target_path_in_prompt=any(path and path in instruction for path in kb.target_files),
                performance_contract=task.performance is not None,
                inference_contract=task.inference is not None,
                task_sha256=task_digest,
                receipt_tier=receipt.get("tier"),
                recheck=check,
                scope=scope,
                blockers=blockers,
                solution=solution,
                case_key=key,
            )
        )
    if not rows:
        raise ValueError(f"no tasks for {tier}")
    for row in rows:
        name = row["instance_id"]
        others = sorted(set(solutions.get(row.pop("solution"), [])) - {name})
        row["same_patch_as"] = others
        row["same_patch_as_seed"] = bool(seeds.intersection(others))
        row["same_case_as"] = sorted(set(cases[row.pop("case_key")]) - {name})
    eligible = [r for r in rows if not r["blockers"] and r["role"] == "eval"]
    # Never silently pick between duplicate eligible entries.
    eligible_ids = {r["instance_id"] for r in eligible}
    for row in eligible:
        if row["same_patch_as_seed"]:
            row["blockers"].append("seed_solution_overlap")
        if eligible_ids.intersection(row["same_case_as"]):
            row["blockers"].append("duplicate_eval")
    eligible = [r for r in eligible if not r["blockers"]]
    return dict(
        schema="mindie-bench-task-audit/1",
        tier=tier,
        model_calls=0,
        total=len(rows),
        declared_difficulty=dict(Counter(r["difficulty"] for r in rows)),
        rechecks=dict(Counter(r["recheck"] for r in rows)),
        blockers=dict(Counter(reason for r in rows for reason in r["blockers"])),
        eligible_eval=len(eligible),
        eval_difficulty=dict(Counter(r["difficulty"] for r in eligible)),
        eval_gradient=dict(Counter(r["knowledge_gradient"] for r in eligible)),
        eval_filename_hints=sum(r["target_filename_in_prompt"] for r in eligible),
        eval_target_path_hints=sum(r["target_path_in_prompt"] for r in eligible),
        eval_same_patch_as_seed=sum(r["same_patch_as_seed"] for r in eligible),
        tasks=rows,
    )
