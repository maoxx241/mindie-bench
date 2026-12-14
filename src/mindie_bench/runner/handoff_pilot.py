"""Native CLI pilot on public, synthetic cold-handoff inputs.

[Role] Compare ordinary files, the product CLI, and explicit Skill guidance per host.
[Invariants] No sealed inputs or release claims. CLI requests do not attest backend builds.
[Timeouts & Locks] One bounded session per host at a time, no replay of unsettled cells.
[Side-Effect Policy] Explicit execute only. Use existing CLI logins and fresh local workspaces.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean

from mindie_bench.host_acceptance.source import source_acceptance
from mindie_bench.io import digest, sha256_file, tree_hash, write_json
from mindie_bench.models import TerminalStatus
from mindie_bench.runner.drivers import driver_for
from mindie_bench.runner.drivers.dsh import is_resource_warning
from mindie_bench.runner.dsh_catalog import single_turn_patch
from mindie_bench.runner.handoff_task import Arm, Trial, check_ledger, evidence, prompt
from mindie_bench.runner.termination import spawn_owned_popen, terminate_process_group


@dataclass(frozen=True)
class Route:
    host: str
    model: str
    effort: str


ROUTES = (
    Route("codex", "gpt-6.3-astra", "xhigh"),
    Route("agy", "gemini-4-neon-xhigh", "xhigh"),
    Route("dsh", "deepseek-v4-pro", "max"),
)


def command(route: Route, text: str, directory: Path, timeout: int, trial: Trial) -> list[str]:
    if route.host == "codex":
        return [
            "codex",
            "exec",
            "--skip-git-repo-check",
            "--sandbox",
            "workspace-write",
            "--ephemeral",
            "--disable",
            "multi_agent",
            "--json",
            "--model",
            route.model,
            "-c",
            f'model_reasoning_effort="{route.effort}"',
            text,
        ]
    if route.host == "agy":
        return [
            "agy",
            "--model",
            route.model,
            "--mode",
            "auto",
            "--sandbox",
            # agy 1.5.30 can start the shell in the source root, regardless of init.cwd.
            *(
                []
                if trial.arm == Arm.FILES
                else ["--add-dir", str(trial.root / "mindie_agent"), "--add-dir", str(trial.work)]
            ),
            "--print-timeout",
            f"{timeout}s",
            "--output-format",
            "stream-json",
            "--print",
            text,
        ]
    if route.host == "dsh":
        patch = directory / "route.patch.yml"
        patch.write_text(
            "- id: agent-default-model\n  name: '@deepseek-ai/dsh-agent-default-model'\n"
            "  config:\n    provider: deepseek-official\n"
            f"    model: {route.model}\n    reasoningEffort: {route.effort}\n"
            + single_turn_patch()
        )
        return ["dsh", "headless", "--patch", str(patch), "--json", text]
    raise ValueError(f"unrecognized host {route.host}")


@dataclass(frozen=True)
class Native:
    completed: bool
    session: str
    output_tokens: int | None
    delegated: bool
    agy_permission_denials: int | None
    reported_model: str | None
    permission_mode: str | None
    reported_input_tokens: int | None
    reported_cache_read_tokens: int | None
    resource_warnings: int = 0
    usage_incomplete: bool = False


def observe(host: str, path: Path) -> Native:
    driver = None if host == "agy" else driver_for(host)
    session = ""
    complete = delegated = False
    usage_incomplete = False
    denials = 0
    tokens = inputs = cached = reported_model = permission_mode = None
    opens = finishes = resource_warnings = 0
    with path.open("rb") as stream:
        for line in stream:
            if host == "dsh" and is_resource_warning(line.decode("utf-8")):
                resource_warnings += 1
                continue
            event = json.loads(line)
            if not isinstance(event, dict):
                raise ValueError("native JSONL event is not an object")
            if driver is not None:
                driver.consume(event, 0.0, 1)
                opens += int(event.get("type") in {"thread.started", "session"})
                finishes += int(
                    event.get("type") == "turn.completed"
                    or (event.get("type") == "status" and event.get("phase") == "turn_end")
                )
                delegated |= event.get("item", {}).get("type") == "collab_tool_call" or (
                    event.get("type") == "tool_call"
                    and event.get("tool") in {"subagent", "subagent_fork"}
                )
            elif event["event"] == "init":
                if session:
                    raise ValueError("multiple agy sessions in one trial")
                session = event["conversation_id"]
                if not isinstance(session, str):
                    raise ValueError("invalid agy session")
                opens += 1
                reported_model = event.get("init", {}).get("model")
                permission_mode = event.get("init", {}).get("permission_mode")
            elif event["event"] == "result":
                result = event["result"]
                complete = result["status"] == "SUCCESS" and result["conversation_id"] == session
                finishes += 1
                usage = result.get("usage") or {}
                tokens, inputs, cached = (
                    usage.get(k) for k in ("output_tokens", "input_tokens", "cache_read_tokens")
                )
                denials = max(denials, len(result.get("denied_actions") or []))
            elif event["event"] == "step_update":
                step = event["step_update"]
                if step.get("conversation_id", session) != session:
                    raise ValueError("agy step from another conversation")
                delegated |= step.get("tool_name") in {"invoke_subagent", "swarm"}
                if step.get("state") == "ERROR" and step.get("tool_name") == "run_command":
                    message = step.get("tool_info", {}).get("error", {}).get("message", "")
                    denials += int("denied permission to run command" in message)
    if driver is not None:
        trace = driver.trajectory()
        session = trace.native_session_id or ""
        complete = trace.native_completed and not trace.native_error
        usage_incomplete = not trace.tokens.complete
        # DSH can finish a turn with an empty step_end between metered steps.
        # Preserve the driver's deduplicated subtotal without inferring the gap.
        if trace.tokens.complete or (
            host == "dsh" and (trace.tokens.input_uncached or trace.tokens.input_cached or trace.tokens.output)
        ):
            tokens = trace.tokens.output
            inputs = trace.tokens.input_uncached + trace.tokens.input_cached
            cached = trace.tokens.input_cached
    if type(tokens) is not int or tokens < 0:
        tokens = None
    return Native(
        bool(complete and session and opens == finishes == 1),
        digest(session) if session else "",
        tokens,
        delegated,
        denials if host == "agy" else None,
        reported_model,
        permission_mode,
        inputs if type(inputs) is int and inputs >= 0 else None,
        cached if type(cached) is int and cached >= 0 else None,
        resource_warnings,
        usage_incomplete,
    )


@dataclass(frozen=True)
class Cell:
    host: str
    arm: Arm
    repetition: int
    order: int

    @property
    def directory_name(self) -> str:
        return f"{self.host}-{self.repetition}-{self.arm}"


def schedule(index: int, repeats: int) -> list[Cell]:
    arms = tuple(Arm)
    return [
        Cell(ROUTES[index].host, arms[(index + r + i) % len(arms)], r + 1, i + 1)
        for r in range(repeats)
        for i in range(len(arms))
    ]


@dataclass(frozen=True)
class Outcome:
    cell: Cell
    status: TerminalStatus
    reasons: tuple[str, ...] = ()
    seconds: float | None = None
    native: Native | None = None
    exit_code: int | None = None


def _cell_prompt(cell: Cell, skill: str, work: Path) -> str:
    text = prompt(cell.arm, skill)
    if cell.host != "agy":
        return text
    return (
        f"Trial directory: {work}\n"
        "For all tools use that exact absolute directory. A command tool can initially open "
        "in another workspace root. Start each shell command with cd into the trial directory. "
        "Never inspect or edit another root.\n" + text
    )


def _execute(
    cell: Cell, route: Route, trial: Trial, directory: Path, skill: str, timeout: int, sessions: set[str]
) -> Outcome:
    text = _cell_prompt(cell, skill, trial.work)
    (directory / "prompt.txt").write_text(text)
    cmd = command(route, text, directory, timeout, trial)
    events = directory / "events.jsonl"
    with events.open("xb") as out, (directory / "stderr.log").open("xb") as err:
        start = time.monotonic()
        proc, close = spawn_owned_popen(
            cmd,
            cwd=trial.work,
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=err,
        )
        try:
            code = proc.wait(timeout)
        except subprocess.TimeoutExpired:
            terminate_process_group(proc)
            return Outcome(cell, TerminalStatus.UNKNOWN, ("deadline",), time.monotonic() - start)
        finally:
            close()
        seconds = round(time.monotonic() - start, 3)
    try:
        native = observe(route.host, events)
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        return Outcome(cell, TerminalStatus.UNKNOWN, (type(exc).__name__,), seconds, exit_code=code)
    if native.reported_model is not None and native.reported_model != route.model:
        return Outcome(cell, TerminalStatus.INFRA, ("model_mismatch",), seconds, native, code)
    if code or not native.completed or native.delegated:
        status = TerminalStatus.INFRA if code else TerminalStatus.UNKNOWN
        return Outcome(cell, status, ("native_session",), seconds, native, code)
    if native.session in sessions:
        return Outcome(cell, TerminalStatus.UNKNOWN, ("session_reused",), seconds, native, code)
    sessions.add(native.session)
    failures = trial.verify()
    if failures and native.agy_permission_denials:
        failures.append("permission_denied")
    return Outcome(
        cell,
        TerminalStatus.FAIL if failures else TerminalStatus.PASS,
        tuple(failures),
        seconds,
        native,
        code,
    )


def _lane(route: Route, cells: list[Cell], root: Path, output: Path, skill: str, timeout: int):
    results: list[Outcome] = []
    sessions: set[str] = set()
    for cell in cells:
        directory = output / cell.directory_name
        directory.mkdir(mode=0o700)
        try:
            trial = Trial.prepare(root, directory / "work", cell.arm, cell.repetition)
            result = _execute(cell, route, trial, directory, skill, timeout, sessions)
        except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
            result = Outcome(cell, TerminalStatus.INFRA, (type(exc).__name__, str(exc)[:512]))
        write_json(directory / "outcome.json", asdict(result), exclusive=True)
        results.append(result)
        if result.status in (TerminalStatus.INFRA, TerminalStatus.UNKNOWN):
            break
    return results


def summarize(plan: list[Cell], results: list[Outcome]) -> list[dict]:
    observed = {r.cell for r in results}
    if len(observed) != len(results) or not observed.issubset(plan) or len(set(plan)) != len(plan):
        raise ValueError("duplicate or unplanned handoff cell")
    rows = []
    for host, arm in dict.fromkeys((c.host, c.arm) for c in plan):
        planned = sum(c.host == host and c.arm == arm for c in plan)
        subset = [r for r in results if r.cell.host == host and r.cell.arm == arm]
        counts = Counter(r.status for r in subset)
        valid = counts[TerminalStatus.PASS] + counts[TerminalStatus.FAIL]
        times = [
            r.seconds
            for r in subset
            if r.status in {TerminalStatus.PASS, TerminalStatus.FAIL} and r.seconds is not None
        ]
        rows.append(
            dict(
                host=host,
                arm=arm,
                planned=planned,
                valid=valid,
                blocked=planned - len(subset),
                **{s.value: counts[s] for s in TerminalStatus},
                permission_affected=sum(
                    bool(r.native and r.native.agy_permission_denials) for r in subset
                )
                if host == "agy"
                else None,
                observed_pass_rate=counts[TerminalStatus.PASS] / valid if valid else None,
                mean_session_sec=mean(times) if times else None,
            )
        )
    return rows


def _identity(path: Path) -> dict:
    rev = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], timeout=10).decode()
    return {
        "git_head": rev.strip(),
        "exp_tasks_in_head": subprocess.run(
            ["git", "-C", str(path), "cat-file", "-e", "HEAD:mindie_agent/exp/tasks.py"],
            timeout=10,
            capture_output=True,
        ).returncode
        == 0,
        "package_sha256": tree_hash(path / "mindie_agent"),
        "plugins_sha256": tree_hash(path / "plugins/generated"),
        "skill_sha256": sha256_file(path / "skills/mindie-optimize/SKILL.md"),
    }


def run(root: Path, output: Path, *, execute: bool, repetitions: int, timeout: int, hosts: list[str]):
    if os.name != "posix" or not 1 <= repetitions <= 20 or not 1 <= timeout <= 1800:
        raise ValueError("POSIX required, repetitions 1..20, session timeout 1..1800 seconds")
    if not hosts or len(set(hosts)) != len(hosts) or set(hosts) - {r.host for r in ROUTES}:
        raise ValueError("select distinct native hosts")
    root, output = root.resolve(), output.resolve()
    if output.exists() or output.is_relative_to(root):
        raise ValueError("use a fresh handoff directory outside the candidate checkout")
    if not (root / "mindie_agent/exp/tasks.py").is_file():
        raise ValueError("agent checkout lacks exp task")
    routes = [r for r in ROUTES if r.host in hosts]
    candidate = _identity(root)
    skill = (root / "skills/mindie-optimize/SKILL.md").read_text()
    plan = [c for i, r in enumerate(ROUTES) if r in routes for c in schedule(i, repetitions)]
    manifest = dict(
        schema="mindie-bench-handoff/2.1",
        synthetic=True,
        execute=execute,
        session_timeout_sec=timeout,
        candidate=candidate,
        cells=[asdict(c) for c in plan],
        runner_sha256=tree_hash(Path(__file__).resolve().parents[1]),
        evidence_sha256=[hashlib.sha256(evidence(r)).hexdigest() for r in range(1, repetitions + 1)],
        cell_prompt_sha256={
            cell.directory_name: hashlib.sha256(
                _cell_prompt(cell, skill, output / cell.directory_name / "work").encode()
            ).hexdigest()
            for cell in plan
        },
        routes=[],
    )
    for route in routes:
        binary = shutil.which(route.host)
        if not binary:
            raise FileNotFoundError(route.host)
        version = subprocess.check_output([binary, "--version"], timeout=15, text=True).strip()
        manifest["routes"].append(
            dict(
                **asdict(route),
                version=version,
                source_mcp=source_acceptance(root, route.host),
            )
        )
    manifest["ledger_control"] = check_ledger(root)
    if candidate != _identity(root):
        raise ValueError("candidate changed during preflight")
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    write_json(output / "plan.json", manifest, exclusive=True)
    if not execute:
        return manifest
    plan_hash = sha256_file(output / "plan.json")
    with ThreadPoolExecutor(max_workers=len(routes)) as pool:
        jobs = [
            pool.submit(
                _lane, route, [c for c in plan if c.host == route.host], root, output, skill, timeout
            )
            for route in routes
        ]
        results = [r for job in jobs for r in job.result()]
    final_identity = _identity(root)
    runner_unchanged = manifest["runner_sha256"] == tree_hash(Path(__file__).resolve().parents[1])
    report = dict(
        synthetic=True,
        plan_sha256=plan_hash,
        plan_unchanged=plan_hash == sha256_file(output / "plan.json"),
        candidate_after=final_identity,
        runner_unchanged=runner_unchanged,
        candidate_unchanged=candidate == final_identity,
        summary=summarize(plan, results),
        outcomes=[asdict(r) for r in results],
    )
    write_json(output / "report.json", report, exclusive=True)
    return report
