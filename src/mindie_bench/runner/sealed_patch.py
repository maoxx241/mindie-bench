"""Replay an isolated foreground submission on a worker with the pinned CPU environment.

[Role] Reconstruct the L2 snapshot from controller input and run the normal sealed verifier.
[Invariants] The worker checks task, oracle and submitted bytes before executing a verifier.
[Timeouts & Locks] Git apply is bounded. WorktreeSlot and local_verifier own their deadlines.
[Side-Effect Policy] Write only a fresh proof directory and the slot's owned Git metadata.
"""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

from mindie_bench.evaluation.oracle_freezer import freeze_oracle
from mindie_bench.io import task_hash, write_json
from mindie_bench.models import ExperimentConfig, Group, TaskSpec, TerminalStatus, VerifierResult
from mindie_bench.runner.host_platform import subprocess_window_kwargs, which_native
from mindie_bench.runner.profile_builder import build_profile
from mindie_bench.runner.trial_preflight import runtime_paths
from mindie_bench.runner.verifier import local_verifier
from mindie_bench.runner.worktree_slot import WorktreeSlot


def patch_status(verdict: VerifierResult) -> TerminalStatus:
    if verdict.oracle_status != "intact" or verdict.timed_out:
        return TerminalStatus.INFRA
    if verdict.verification_status in {"unsupported", "unmeasured"}:
        return TerminalStatus.INFRA
    return TerminalStatus.PASS if verdict.reward == 1 else TerminalStatus.FAIL


def verify_patch(
    task_root: Path,
    config: ExperimentConfig,
    *,
    task_sha256: str,
    oracle_sha256: str,
    patch: Path,
    patch_sha256: str,
    output: Path,
) -> dict:
    """Admit one repair. An empty patch deliberately verifies the original implementation."""
    root = task_root.resolve(strict=True)
    task = TaskSpec.load(root)
    if task.task.evidence != "verified" or "l2" not in task.environment or task.edit_scope is None:
        raise ValueError("requires a verified L2 repair with an explicit edit scope")
    if task.performance or task.inference:
        raise ValueError("patch verification cannot establish performance or inference scores")
    if task_hash(root) != task_sha256:
        raise ValueError("task changed since foreground admission")
    frozen = freeze_oracle(root, task.oracle)
    if frozen.sha256 != oracle_sha256:
        raise ValueError("oracle changed since foreground admission")
    if patch.is_symlink() or not patch.is_file() or patch.stat().st_size > 8 * 1024 * 1024:
        raise ValueError("expected a regular patch no larger than 8 MiB")
    payload = patch.read_bytes()
    if hashlib.sha256(payload).hexdigest() != patch_sha256:
        raise ValueError("patch digest mismatch")
    output = output.resolve()
    if output.is_relative_to(root):
        raise ValueError("worker proof directory must be outside the task")
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    profile = build_profile(output, task, Group.G0, config)
    source = task.environment["l2"]
    slot = WorktreeSlot(source, output / "workspace", root)
    warning = None
    try:
        work = slot.prepare()
        if payload:
            # Consume the bound bytes, never a model-provided command, ref or checkout.
            subprocess.run(
                [which_native("git") or "git", "-c", "core.autocrlf=false", "apply",
                 "--no-index", "--binary", "--whitespace=nowarn", "-"],
                cwd=work, input=payload, check=True, capture_output=True, timeout=30,
                **subprocess_window_kwargs(),
            )
        verdict, record = local_verifier(
            root, work, profile, output, task.budget.verifier_timeout_sec,
            runtime_paths(config, profile), slot=slot, oracle_manifest=frozen,
            oracle_contract=task.oracle,
        )
        status = patch_status(verdict)
    finally:
        try:
            slot.cleanup()
        except Exception as error:
            warning = f"worktree cleanup failed ({type(error).__name__})"
    proof = dict(
        instance_id=task.task.instance_id, task_sha256=task_sha256, oracle_sha256=oracle_sha256,
        patch_sha256=patch_sha256, source_commit=source.base_commit,
        terminal_status=status, result=verdict.model_dump(mode="json", exclude_none=True),
        verification=record, cleanup_warning=warning,
    )
    write_json(output / "proof.json", proof, exclusive=True)
    return proof
