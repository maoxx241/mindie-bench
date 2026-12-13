"""Run trusted private diagnostic variants through the same sealed L2 judge."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from mindie_bench.evaluation.oracle_freezer import freeze_oracle
from mindie_bench.io import task_hash, write_json
from mindie_bench.models import ExperimentConfig, Group, TaskSpec
from mindie_bench.runner.profile_builder import build_profile
from mindie_bench.runner.soundness import check_soundness
from mindie_bench.runner.trial_preflight import runtime_paths
from mindie_bench.runner.verifier import local_verifier
from mindie_bench.runner.worktree_slot import WorktreeSlot


def variant(root: Path, config: ExperimentConfig, output: Path, patch: bytes, expected: bool):
    task = TaskSpec.load(root)
    manifest = freeze_oracle(root, task.oracle)
    output.mkdir()
    profile = build_profile(output, task, Group.G0, config)
    slot = WorktreeSlot(task.environment["l2"], output / "workspace", root)
    try:
        work = slot.prepare()
        subprocess.run(
            [slot.git_exe, "-c", "core.autocrlf=false", "apply", "--no-index", "-"],
            cwd=work, input=patch, check=True, timeout=20, capture_output=True,
            env=dict(profile.env, GIT_CEILING_DIRECTORIES=str(work.parent)),
        )
        verdict, record = local_verifier(
            root, work, profile, output, task.budget.verifier_timeout_sec, runtime_paths(config, profile),
            slot=slot, oracle_manifest=manifest, oracle_contract=task.oracle,
        )
        write_json(output / "verdict.json", record)
        return dict(
            matched=(
                verdict.reward == float(expected) and record["oracle"]["status"] == "intact"
                and verdict.verification_status == ("completed" if expected else "failed")
                and record.get("returncode") == (0 if expected else 1)
            ),
            expected=expected, reward=verdict.reward, reason=verdict.failure_reason,
            patch_sha256=hashlib.sha256(patch).hexdigest(),
        )
    finally:
        slot.cleanup()


def run(root: Path, output: Path, config: ExperimentConfig, variants: Path | None = None):
    root = root.resolve(strict=True)
    output = output.resolve()
    if output.is_relative_to(root):
        raise ValueError("Use separate evidence and task directories")
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    (output / ".gitignore").write_text("*\n", encoding="utf-8")
    task = TaskSpec.load(root)
    env = task.environment["l2"]
    omitted = {
        "diagnostic-checkpoint": "mindie_agent/core/io.py",
        "diagnostic-experiment": "mindie_agent/exp/ledger.py",
    }[task.task.instance_id]
    include = [p for p in task.mindie_knowledge.target_files if p != omitted]

    def diff(files):
        return subprocess.run(
            ["git", "-C", env.repo_path, "diff", "--no-ext-diff", "--no-textconv", "--no-color",
             env.base_commit, task.task.source["fix_commit"], "--", *files],
            check=True, capture_output=True, timeout=20,
        ).stdout

    partial = diff(include)
    gold = (root / "oracle/gold_patch.diff").read_bytes()
    if gold != diff(task.mindie_knowledge.target_files):
        raise ValueError("Reference differs from the selected Git revisions")
    if not partial or partial == gold:
        raise ValueError("Reference must exercise both sides of the selected boundary")
    proof = check_soundness(root, config, tier="l2", output=output / "reference", recheck=True)
    checks = {"partial": variant(root, config, output / "partial", partial, False)}
    if variants is not None:
        seen = {gold, partial}
        for name, expected in (("equivalent", True), ("incorrect", False)):
            patch = (variants / (name + ".diff")).read_bytes()
            if not patch or patch in seen:
                raise ValueError("Provide distinct control implementations")
            seen.add(patch)
            checks[name] = variant(root, config, output / name, patch, expected)
    if task_hash(root) != proof["task_sha256"]:
        raise ValueError("Task changed during calibration")
    summary = dict(
        task=task.task.instance_id, task_sha256=proof["task_sha256"],
        model_calls=0, reference=[proof["before_reward"], proof["after_reward"]], controls=checks,
    )
    write_json(output / "summary.json", summary)
    print(json.dumps(summary))
    return all(item["matched"] for item in checks.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--variants", type=Path)
    args = parser.parse_args()
    os.environ["MINDIE_BENCH_PYTHON"] = sys.executable
    raise SystemExit(int(not run(args.task, args.output, ExperimentConfig.load(args.config), args.variants)))
