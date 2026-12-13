"""Trial preflight helpers shared by the runner orchestrator.

[Role]
Resolves runtime read grants, probes helper imports and capture Git, classifies
terminal failures, and builds native capture payloads before a trial starts.

[Invariants]
- A runtime helper or capture-Git identity mismatch fails closed before model
  admission; protected and private read grants must never overlap.
- Failure classification preserves the truthful stage: only agent uncertainty or
  unknown external effects become `UNKNOWN`.
- Native capture requires observed host completion independently of the oracle
  verdict; a budget-stopped repair may pass without becoming a C6 input.

[Timeouts & Locks]
- Runtime import probe: `20s`; capture Git probe: `30s`; no locks are held.

[Side-Effect Policy]
- Writes runtime/capture preflight diagnostics under the private trial directory
  and installs only owned shim scripts under the profile root.
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import uuid
from pathlib import Path

from mindie_bench import __version__
from mindie_bench.evaluation.corpus_linter import CorpusLintRejected
from mindie_bench.evaluation.oracle_freezer import freeze_oracle
from mindie_bench.io import digest, read_json, sha256_file, task_hash, write_json
from mindie_bench.models import (
    ExperimentConfig,
    TaskSpec,
    TerminalStatus,
    Trajectory,
    UnknownExternalEffects,
)
from mindie_bench.runner.drivers import driver_for
from mindie_bench.runner.host_platform import subprocess_window_kwargs, write_executable_shim
from mindie_bench.runner.sandbox import native_command
from mindie_bench.runner.source_projection import HARNESS_CONFIG_PATHS
from mindie_bench.runner.verifier import validate_remote_oracle_contract


class ProductDeadlineExhausted(RuntimeError):
    """Preparation consumed the shared product deadline before any model call."""


def product_execution_window(
    experiment_context: dict, task, elapsed_sec: float
) -> tuple[float, dict]:
    """Use the predeclared total; never recompute a reserve for the actual arm.

    The experiment context already persists the cohort's total delivery budget.
    Its difference from the shared execution allowance is the reserve every arm
    consumes, including cleanup owned by services a particular arm does not start.
    """
    declared = float(experiment_context["max_wall_clock_sec"])
    execution = float(task.budget.timeout_sec)
    reserve = declared - execution
    if reserve < 0:
        raise ValueError("predeclared product budget is smaller than the execution allowance")
    window = min(execution, declared - elapsed_sec - reserve)
    if window <= 0:
        raise ProductDeadlineExhausted(
            "product preparation exhausted the shared execution deadline"
        )
    return window, {
        "contract": "phase-budget/2",
        "source": "experiment_context.max_wall_clock_sec",
        "execution_allowance_sec": execution,
        "post_agent_reserve_sec": reserve,
        "total_delivery_sec": declared,
    }


def failure_status(exc: BaseException, phase: str) -> TerminalStatus:
    """Classify a failure by its truthful stage; only agent uncertainty is UNKNOWN."""
    if isinstance(exc, CorpusLintRejected):
        return TerminalStatus.FAIL
    if isinstance(exc, ProductDeadlineExhausted):
        return TerminalStatus.INFRA
    if phase == "agent" or isinstance(exc, UnknownExternalEffects):
        return TerminalStatus.UNKNOWN
    return TerminalStatus.INFRA


def runtime_paths(config: ExperimentConfig, profile) -> list[Path]:
    return [
        Path(__file__).resolve().parents[2],
        Path(sys.prefix).resolve(),
        Path(sys.base_prefix).resolve(),
        Path(config.harness.executable).resolve(strict=True),
        *profile.runtime_paths,
        *[Path(p).resolve(strict=True) for p in config.runtime_read_paths],
    ]


@functools.lru_cache(maxsize=4)
def _implementation_digest_for_root(root_str: str) -> str:
    root = Path(root_str)
    return digest(
        {
            p.relative_to(root).as_posix(): sha256_file(p)
            for p in sorted(root.rglob("*.py"))
        }
    )


def implementation_digest() -> str:
    return _implementation_digest_for_root(str(Path(__file__).resolve().parents[1]))


RUNTIME_HELPER_MODULES = (
    "mindie_bench.runner.ssh_shim",
    "mindie_bench.runner.knowledge_stdio",
    "mindie_bench.integrations.codex_stop",
    "mindie_bench.integrations.claude_stop",
    "mindie_bench.integrations.unified_capture",
)


def native_capture_payload(harness, trajectory, profile, workspace, *, native_descriptor=None):
    if not trajectory.native_completed:
        raise ValueError(f"{harness} capture requires an observed completed native turn")
    identity = trajectory.native_session_id
    if not identity:
        raise ValueError("G3 capture requires the actual native session identity")
    stop_path = profile.root / "native-stop.json"
    if harness == "dsh":
        from mindie_bench.integrations.dsh_capture import bind_dsh_capture

        if native_descriptor is None or native_descriptor.get("session_id") != identity:
            raise ValueError(
                "DSH capture requires this foreground driver's completed session descriptor"
            )
        return bind_dsh_capture(
            profile_root=profile.root,
            dsh_home=Path(profile.env["DSH_HOME"]),
            workspace=workspace,
            observed=native_descriptor,
        )
    if harness == "codex":
        transcripts = list((Path(profile.env["CODEX_HOME"]) / "sessions").rglob(f"*-{identity}.jsonl"))
        if len(transcripts) != 1:
            raise ValueError("G3 cannot identify exactly one native task transcript")
        transcript = transcripts[0].resolve(strict=True)
    elif harness == "claude-code":
        from mindie_bench.integrations.claude_stop import read_stop

        event = read_stop(stop_path)
        if event["session_id"] != identity:
            raise ValueError("G3 Claude Stop differs from the foreground session identity")
        if Path(event["cwd"]).resolve(strict=True) != workspace.resolve(strict=True):
            raise ValueError("G3 Claude Stop differs from the foreground workspace")
        transcript = Path(event["transcript_path"]).resolve(strict=True)
        projects = (Path(profile.env["CLAUDE_CONFIG_DIR"]) / "projects").resolve(strict=True)
        if not transcript.is_relative_to(projects) or not transcript.is_file():
            raise ValueError("G3 Claude transcript is outside the owned native profile")
    elif harness == "kimi":
        if Path(identity).name != identity or identity in {".", ".."}:
            raise ValueError("G3 Kimi session identity is invalid")
        kimi_home = Path(profile.env["KIMI_CODE_HOME"]).resolve(strict=True)
        if kimi_home != (profile.root / "kimi").resolve(strict=True):
            raise ValueError("G3 Kimi home is outside the owned native profile")
        sessions = (kimi_home / "sessions").resolve(strict=True)
        matches = [
            p.resolve(strict=True)
            for p in sessions.glob(f"*/{identity}/agents/main/wire.jsonl")
            if p.is_file() and not p.is_symlink()
        ]
        if stop_path.exists():
            if stop_path.is_symlink():
                raise ValueError("G3 Kimi stop receipt must not be a symlink")
            stop = read_json(stop_path)
            if not isinstance(stop, dict) or stop.get("session_id") != identity:
                raise ValueError("G3 Kimi Stop differs from the foreground session identity")
            if Path(str(stop.get("cwd", ""))).resolve(strict=True) != workspace.resolve(strict=True):
                raise ValueError("G3 Kimi Stop differs from the foreground workspace")
            if Path(str(stop.get("transcript_path", ""))).resolve(strict=True) not in matches:
                raise ValueError("G3 Kimi Stop transcript is outside the owned native session")
        if len(matches) != 1:
            raise ValueError("G3 cannot identify exactly one native Kimi task transcript")
        transcript = matches[0]
        if not transcript.is_relative_to(sessions):
            raise ValueError("G3 Kimi transcript is outside the owned native profile")
        state_path = transcript.parents[2] / "state.json"
        if not state_path.is_file() or state_path.is_symlink():
            raise ValueError("G3 Kimi session state.json is missing or invalid")
        state = read_json(state_path)
        if not isinstance(state, dict):
            raise ValueError("G3 Kimi session state.json must be a JSON object")
        if state.get("cwd") is not None and (
            Path(str(state["cwd"])).resolve(strict=True) != workspace.resolve(strict=True)
        ):
            raise ValueError("G3 Kimi session state.json differs from the foreground workspace")
        return {
            "harness": harness,
            "session_id": identity,
            "turn_id": getattr(trajectory, "native_turn_id", None) or identity,
            "transcript_path": str(transcript),
            "cwd": str(workspace),
            "stop_event_path": str(stop_path),
        }
    else:
        raise ValueError(f"G3 capture is unsupported for harness {harness!r}")
    return {
        "harness": harness,
        "session_id": identity,
        "transcript_path": str(transcript),
        "cwd": str(workspace),
        "stop_event_path": str(stop_path),
    }


def require_corpus_lint(capture_receipt):
    if capture_receipt.get("corpus_lint", {}).get("status") != "passed":
        raise ValueError("G3 corpus quality gate did not pass; dependent evaluation is blocked")


def probe_runtime_import(profile, read_paths: list[Path], trial_dir: Path, expected_digest: str):
    code = (
        "import importlib,json,sys\n"
        "from pathlib import Path\n"
        "import mindie_bench\n"
        "from mindie_bench.runner.orchestrator import implementation_digest\n"
        f"names={RUNTIME_HELPER_MODULES!r}\n"
        "modules={name:str(Path(importlib.import_module(name).__file__).resolve()) for name in names}\n"
        "print(json.dumps(dict(benchmark_source_sha256=implementation_digest(),"
        "executable=sys.executable,package_root=str(Path(mindie_bench.__file__).resolve().parent),"
        "modules=modules)))\n"
    )
    command = native_command(
        [sys.executable, "-I", "-X", "utf8", "-c", code],
        read=read_paths,
        write=[profile.root],
        cwd=profile.root,
        policy_path=trial_dir / "runtime-preflight.sb",
    )
    diagnostic = dict(status="failed", expected_source_sha256=expected_digest)
    try:
        try:
            result = subprocess.run(
                command,
                env=profile.env,
                cwd=profile.root,
                timeout=20,
                capture_output=True,
                text=True,
                encoding="utf-8",
                **subprocess_window_kwargs(),
            )
        except subprocess.TimeoutExpired as exc:
            for name, value in [("stdout", exc.stdout), ("stderr", exc.stderr)]:
                raw = value.encode() if isinstance(value, str) else value or b""
                (trial_dir / f"runtime-preflight.{name}").write_bytes(raw)
            raise RuntimeError(
                "runtime helper import timed out; inspect runtime-preflight.stderr"
            ) from exc
        (trial_dir / "runtime-preflight.stdout").write_text(result.stdout, encoding="utf-8")
        (trial_dir / "runtime-preflight.stderr").write_text(result.stderr, encoding="utf-8")
        diagnostic["returncode"] = result.returncode
        if result.returncode:
            raise RuntimeError(
                f"runtime helper import failed (exit={result.returncode}); "
                "inspect runtime-preflight.stderr"
            )
        observed = json.loads(result.stdout)
        diagnostic["observed"] = observed
        if not isinstance(observed, dict) or not all(
            isinstance(observed.get(name), str)
            for name in ["benchmark_source_sha256", "executable", "package_root"]
        ):
            raise ValueError("runtime helper identity is malformed")
        modules = observed.get("modules")
        if not isinstance(modules, dict) or set(modules) != set(RUNTIME_HELPER_MODULES):
            raise ValueError("runtime module identity is malformed")
        root = Path(observed["package_root"]).resolve()
        for name, path in modules.items():
            if not isinstance(path, str) or Path(path).resolve() != root.joinpath(
                *name.split(".")[1:]
            ).with_suffix(".py").resolve():
                raise ValueError(f"runtime module identity mismatch: {name}")
        if os.path.normcase(str(Path(observed["executable"]).absolute())) != os.path.normcase(
            str(Path(sys.executable).absolute())
        ):
            raise ValueError("runtime interpreter identity mismatch")
        if observed["benchmark_source_sha256"] != expected_digest:
            raise ValueError(
                "runtime implementation digest mismatch: "
                f"expected {expected_digest}, got {observed['benchmark_source_sha256']}"
            )
        diagnostic["status"] = "completed"
    except Exception as exc:
        diagnostic["error"] = dict(type=type(exc).__name__, message=str(exc))
        write_json(trial_dir / "runtime-preflight.json", diagnostic)
        raise
    write_json(trial_dir / "runtime-preflight.json", diagnostic)
    return observed


def check_read_boundaries(paths: list[Path], protected: list[Path]):
    for allowed in paths:
        for private in protected:
            if private.resolve().is_relative_to(allowed.resolve()) or allowed.resolve().is_relative_to(
                private.resolve()
            ):
                raise ValueError(
                    f"runtime read grant exposes protected benchmark/personal input: {allowed}"
                )


def _install_shims(profile, commands: list[str], *, remote: bool):
    directory = profile.root / "bin"
    directory.mkdir(exist_ok=True)
    for command in commands + (["ssh"] if remote else []):
        module = (
            "mindie_bench.runner.ssh_shim" if command == "ssh" else "mindie_bench.shim.npu_replay_shim"
        )
        # Absolute interpreter and package path are explicit read capabilities.
        write_executable_shim(
            directory,
            command,
            f"import sys\nsys.argv[0] = {command!r}\nfrom {module} import main\nraise SystemExit(main())\n",
        )
    prefix = str(directory) + os.pathsep
    if not profile.env["PATH"].startswith(prefix):
        profile.env["PATH"] = prefix + profile.env["PATH"]



def prepare_trial(
    task_root,
    config,
    *,
    tier,
    group,
    repetition,
    run_root,
    experiment_context,
    expected_task_digest,
):
    """Create the trial directory, base fingerprint, and mutable run state."""
    task_root = task_root.resolve(strict=True)
    run_root = run_root.resolve(strict=True)
    trial_started = time.monotonic()
    task = TaskSpec.load(task_root)
    task_digest = task_hash(task_root)
    if expected_task_digest is not None and task_digest != expected_task_digest:
        raise ValueError("selected task changed after product preparation")
    trial_id = f"{task.task.instance_id}_{group.value}_{repetition}_{uuid.uuid4().hex[:12]}"
    trial_dir = run_root / trial_id
    trial_dir.mkdir(mode=0o700)
    fingerprint = dict(
        host_os=platform.platform(),
        host_arch=platform.machine(),
        harness_name=config.harness.name,
        harness_version=config.harness.expected_version,
        harness_binary_sha256=None,
        base_model=config.harness.model,
        reasoning_effort=config.harness.reasoning_effort,
        provider_url=config.harness.provider_url,
        backend=config.backend,
        budget=task.budget.model_dump(),
        benchmark_version=__version__,
        benchmark_source_sha256=implementation_digest(),
        component_revisions=config.component_revisions,
        evidence=task.task.evidence,
        source_projection=list(HARNESS_CONFIG_PATHS),
    )
    if task.inference is not None:
        fingerprint["inference_contract"] = task.inference.model_dump(mode="json")
        if task.performance is not None:
            fingerprint["performance_contract"] = task.performance.model_dump(mode="json")
    environment = task.environment.get(tier)
    fingerprint.update(
        base_commit=environment.base_commit if environment else None,
        npu_model=environment.npu_model if environment else None,
        npu_count=environment.npu_count if environment else None,
        remote_environment=None,
    )
    # A product experiment is bound before execution. The internal component
    # mode remains G0..G3; historical receipts never acquire product labels.
    if experiment_context is not None:
        fingerprint["experiment_context"] = json.loads(json.dumps(experiment_context))
    write_json(
        trial_dir / "attempt_started.json",
        dict(
            trial_id=trial_id,
            task_digest=task_digest,
            warning="A missing terminal receipt is UNKNOWN. Never automatically resume this attempt.",
            **(
                {"experiment_context": fingerprint["experiment_context"]}
                if experiment_context is not None
                else {}
            ),
        ),
        exclusive=True,
    )
    driver = driver_for(config.harness.name)
    trajectory = Trajectory()
    status, reason = TerminalStatus.INFRA, "trial did not start"
    errors, auxiliary, primary = [], {}, {}
    profile = slot = workspace = remote = result = gateway = None
    agent_phase_budget = None
    phase = "preflight"
    wall_clock = 0.0
    verifier_record = None
    verifier_seconds = None
    capture_started = None
    # A completed primary verdict is immutable. Later capture, scoring, and
    # cleanup work is secondary evidence: its failures are recorded without
    # replacing the verified business outcome.
    primary_verdict = None
    return dict(
        task_root=task_root,
        run_root=run_root,
        trial_started=trial_started,
        task=task,
        task_digest=task_digest,
        trial_id=trial_id,
        trial_dir=trial_dir,
        fingerprint=fingerprint,
        environment=environment,
        driver=driver,
        trajectory=trajectory,
        status=status,
        reason=reason,
        errors=errors,
        auxiliary=auxiliary,
        primary=primary,
        profile=profile,
        slot=slot,
        workspace=workspace,
        remote=remote,
        result=result,
        gateway=gateway,
        agent_phase_budget=agent_phase_budget,
        phase=phase,
        wall_clock=wall_clock,
        verifier_record=verifier_record,
        verifier_seconds=verifier_seconds,
        capture_started=capture_started,
        primary_verdict=primary_verdict,
    )


def preflight_trial_admission(
    *,
    task_root,
    task,
    config,
    tier,
    group,
    environment,
    auxiliary,
    expected_oracle_sha256,
):
    """Validate admission and freeze the oracle before any model request."""
    oracle_manifest = freeze_oracle(task_root, task.oracle)
    if (
        expected_oracle_sha256 is not None
        and oracle_manifest.sha256 != expected_oracle_sha256
    ):
        raise ValueError("selected oracle changed after product preparation")
    auxiliary["oracle_manifest"] = oracle_manifest.to_dict()
    if environment is None:
        raise ValueError(f"task has no {tier} environment")
    if task.task.evidence == "candidate":
        raise ValueError("candidate tasks require soundness validation before evaluation")
    if (
        task.task.evidence == "verified"
        and read_json(task_root / "soundness_receipt.json")["tier"] != tier
    ):
        raise ValueError("soundness proof does not cover the requested execution tier")
    if config.harness.name == "fixture" and (
        config.backend != "fixture" or task.task.evidence != "synthetic"
    ):
        raise ValueError("fixture harness is restricted to synthetic tasks")
    if config.harness.name != "fixture" and config.backend != "native":
        raise ValueError("native harnesses require the OS-enforced native backend")
    if (
        tier == "l3"
        and config.backend == "native"
        and (config.remote is None or not config.remote.component_runtime)
    ):
        raise ValueError("L3 native evaluation requires a pinned unified MindIE-Agent lease runtime")
    if tier == "l3":
        validate_remote_oracle_contract(task.oracle)
    return oracle_manifest


def probe_harness_version(config, profile, paths, trial_dir):
    """Resolve the exact harness binary and enforce its declared version."""
    binary = Path(config.harness.executable).resolve(strict=True)
    with binary.open("rb") as stream:
        binary_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    version_cmd = native_command(
        [str(Path(config.harness.executable).absolute()), "--version"],
        read=paths,
        write=[profile.root],
        cwd=profile.root,
        policy_path=trial_dir / "version.sb",
    )
    version_result = subprocess.run(
        version_cmd,
        env=profile.env,
        cwd=profile.root,
        timeout=20,
        capture_output=True,
        text=True,
        encoding="utf-8",
        **subprocess_window_kwargs(),
    )
    (trial_dir / "version.stdout").write_text(version_result.stdout, encoding="utf-8")
    (trial_dir / "version.stderr").write_text(version_result.stderr, encoding="utf-8")
    version_result.check_returncode()
    version = version_result.stdout.strip()
    if version != config.harness.expected_version:
        raise ValueError(
            "harness version mismatch: "
            f"expected {config.harness.expected_version!r}, got {version!r}"
        )
    return dict(binary_sha256=binary_sha256, version=version)


def build_agent_prompt(profile, task_root, *, remote, devices):
    """Build the one initial prompt; remote and local workspace scopes differ."""
    from mindie_bench.evaluation.edit_scope import public_instruction
    from mindie_bench.runner.profile_builder import knowledge_prompt

    prompt = knowledge_prompt(profile) + public_instruction(task_root)
    if remote:
        prompt += (
            f"\n\nWork on the isolated SSH endpoint bench-slot. "
            f"Remote workspace: {remote.path}. "
            f"Assigned NPU devices: {','.join(map(str, devices))}. "
            "The local directory is an empty client scratchpad; the source snapshot lives in the "
            "remote workspace on bench-slot without Git history. Apply the repair in the remote "
            "workspace that the NPU verifier will inspect. Choose validation proportional to the "
            "change and observed failures.\n"
        )
    else:
        prompt += (
            "\n\nThe workspace is a plain source snapshot without Git history. "
            "Apply the repair here and use the public reproducer or relevant available "
            "tests for validation. Git history, stash and checkout are unavailable. "
            "Choose validation proportional to the change and observed failures; "
            "finish and return your final answer as soon as your targeted repair is verified, "
            "and report any unavailable dependencies in your final answer.\n"
        )
    return prompt
