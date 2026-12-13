# [Role] Runs zero-model fail-before/pass-after soundness proofs for candidate tasks.
# [Invariants] Fail closed: missing or uncertain evidence is never reported as success.
# [Timeouts & Locks] Callers bound external waits; no unbounded process or lock wait is owned here.
# [Side-Effect Policy] Writes only explicitly owned artifacts; no network or host user-directory mutation.

"""Zero-model fail-before / pass-after validation against the external judge."""

from __future__ import annotations

import base64
import re
import subprocess
import uuid
from pathlib import Path

from mindie_bench.evaluation.oracle_freezer import freeze_oracle
from mindie_bench.io import task_hash, write_json
from mindie_bench.models import Group, TaskSpec
from mindie_bench.runner.host_platform import subprocess_window_kwargs, which_native
from mindie_bench.runner.profile_builder import build_profile
from mindie_bench.runner.remote_slot import RemoteSlot
from mindie_bench.runner.trial_preflight import runtime_paths
from mindie_bench.runner.verifier import local_verifier, remote_verifier
from mindie_bench.runner.worktree_slot import WorktreeSlot


def check_soundness(
    task_root: Path, config, *, tier: str, output: Path, promote: bool = False, recheck: bool = False
):
    task_root = task_root.resolve(strict=True)
    output = output.resolve()
    if recheck and (promote or output.is_relative_to(task_root)):
        raise ValueError("recheck requires a separate output directory and cannot promote a task")
    task = TaskSpec.load(task_root, require_soundness_receipt=False)
    environment = task.environment[tier]
    patch = task_root / "oracle/gold_patch.diff"
    if not patch.is_file():
        raise ValueError("soundness requires an external gold_patch.diff")
    if promote and task.task.evidence != "candidate":
        raise ValueError("only candidate tasks can be promoted; synthetic fixtures remain synthetic")
    output.mkdir(parents=True, exist_ok=not recheck)
    profile = build_profile(output, task, Group.G0, config)
    slot = WorktreeSlot(environment, output / "workspace", task_root)
    remote = None
    errors = []
    proof = dict(
        schema_version="1.0",
        tier=tier,
        status="failed",
        model_calls=0,
        before_reward=None,
        after_reward=None,
        source_commit=environment.base_commit,
    )
    try:
        oracle_manifest = freeze_oracle(task_root, task.oracle)
        workspace = slot.prepare()
        if tier == "l3":
            if not config.remote or environment.npu_count < 1:
                raise ValueError("L3 soundness requires a configured NPU worker")
            remote = RemoteSlot(
                config.remote,
                environment,
                "soundness-" + uuid.uuid4().hex,
                config.remote.devices[: environment.npu_count],
                task.budget.verifier_timeout_sec,
                artifact_dir=output,
            )
            remote.prepare()
            remote.upload_public(task_root / "environment")
        paths = runtime_paths(config, profile)

        def verify(stage: str):
            try:
                if remote:
                    value, record = remote_verifier(
                        task_root,
                        remote,
                        output,
                        task.budget.verifier_timeout_sec,
                        oracle_manifest=oracle_manifest,
                        oracle_contract=task.oracle,
                        performance_contract=task.performance,
                        inference_contract=task.inference,
                    )
                else:
                    value, record = local_verifier(
                        task_root,
                        workspace,
                        profile,
                        output,
                        task.budget.verifier_timeout_sec,
                        paths,
                        slot=slot,
                        oracle_manifest=oracle_manifest,
                        oracle_contract=task.oracle,
                        performance_contract=task.performance,
                        inference_contract=task.inference,
                    )
                write_json(output / f"verifier_{stage}.verdict.json", record)
                if record.get("edit_scope", {}).get("rejected"):
                    raise ValueError(f"{stage} violates the task edit scope")
                return value
            finally:
                for suffix in ["stdout", "stderr", "remote.json"]:
                    path = output / f"verifier.{suffix}"
                    if path.exists():
                        path.replace(output / f"verifier_{stage}.{suffix}")

        before = verify("before")
        proof["before_reward"] = before.reward
        if before.oracle_status == "oracle_tampered":
            raise ValueError("oracle_tampered cannot establish a valid failing source")
        if before.timed_out or before.verification_status == "unsupported":
            raise ValueError("a timeout or unsupported environment cannot establish a failing source")
        if before.reward != 0.0:
            raise ValueError("base source already passes; this is not a valid fail-to-pass task")
        if remote:
            applied = remote.execute(
                "git apply --no-index -", base64.b64encode(patch.read_bytes()).decode()
            )
            if applied["exit_code"] != 0:
                raise RuntimeError("gold patch did not apply in the remote slot")
        else:
            git_exe = which_native("git") or "git"
            subprocess.run(
                [git_exe, "-c", "core.autocrlf=false", "apply", "--no-index", str(patch.resolve())],
                cwd=workspace,
                env=dict(profile.env, GIT_CEILING_DIRECTORIES=str(workspace.parent)),
                check=True,
                capture_output=True,
                timeout=20,
                **subprocess_window_kwargs(),
            )
        after = verify("after")
        proof["after_reward"] = after.reward
        if after.reward != 1.0:
            raise ValueError("gold source did not pass the external verifier")
        proof["status"] = "completed"
        if remote:
            proof["remote_preflight"] = remote.preflight
    except Exception as exc:
        errors.append(dict(stage="soundness", type=type(exc).__name__, message=str(exc)))
    finally:
        cleanup_errors = []
        if remote:
            try:
                remote.close()
                proof["remote_postflight"] = remote.postflight
                if getattr(remote, "cleanup_warning", None):
                    proof["remote_cleanup_warning"] = remote.cleanup_warning
            except Exception as exc:
                cleanup_errors.append(
                    dict(stage="remote_cleanup", type=type(exc).__name__, message=str(exc))
                )
        try:
            slot.cleanup()
        except Exception as exc:
            cleanup_errors.append(
                dict(stage="worktree_cleanup", type=type(exc).__name__, message=str(exc))
            )
        errors.extend(cleanup_errors)
        proof["errors"] = errors
        if cleanup_errors:
            proof["cleanup_errors"] = cleanup_errors
            proof["cleanup_warning"] = (
                "soundness cleanup failed after the primary proof was recorded"
            )
        if errors and proof["status"] != "completed":
            proof["status"] = "failed"
        write_json(output / "soundness_attempt.json", proof)
    if proof["status"] != "completed":
        raise RuntimeError("soundness failed; inspect its preserved soundness_attempt.json")
    if promote:
        manifest = task_root / "task.toml"
        text, count = re.subn(
            r'(?m)^evidence\s*=\s*"candidate"\s*$',
            'evidence = "verified"',
            manifest.read_text(encoding="utf-8"),
        )
        if count != 1:
            raise ValueError(
                "promotion requires an explicit, unique task.evidence=candidate declaration"
            )
        manifest.write_text(text, encoding="utf-8", newline="\n")
    proof["task_sha256"] = task_hash(task_root)
    write_json((output if recheck else task_root) / "soundness_receipt.json", proof)
    return proof
