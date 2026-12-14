"""Compare matched native sessions on one or more independent repetitions.

[Role] Derive task, cost and tool metrics from the frozen schedule and private receipts.
[Invariants] No rerolls, group pooling or success credit for tool use. A partial
usage record is a lower bound. Missing auxiliary data never changes a verdict.
[Timeouts & Locks] No service calls, subprocesses or locks.
[Side-Effect Policy] Read controller receipts only, without loading candidate code.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean, median

from mindie_bench.evaluation.unified_knowledge import UNIFIED_TOOLS
from mindie_bench.host_acceptance.source import CATALOGS
from mindie_bench.io import digest, read_json
from mindie_bench.models import Group, TerminalStatus
from mindie_bench.runner.native_mount import READ_ONLY_TOOLS

VALID = {TerminalStatus.PASS, TerminalStatus.FAIL}
STATUSES = (*TerminalStatus, "blocked")
SCHEMAS = {"kb_query": "mindie-kb-query-result/3", "kb_explain": "mindie-kb-explain-result/3"}


@dataclass(frozen=True)
class Usage:
    inputs: int
    outputs: int
    cached: int | None
    complete: bool


@dataclass(frozen=True)
class Calls:
    total: int
    successful: int
    knowledge: int
    knowledge_successful: int
    explain_calls: int
    explain_successful: int
    inline_bodies: int
    prerequisite_only: int
    spills: int
    metadata_only: int


@dataclass(frozen=True)
class Deployment:
    reported_model: str | None
    reported_effort: str | None
    policy_model: str | None
    model_config_sha256: str | None


@dataclass(frozen=True)
class Cell:
    repetition: int
    host: str
    tid: str
    group: str
    status: str
    started: bool
    timeout: bool = False
    seconds: float | None = None
    usage: Usage | None = None
    tools: Calls | None = None
    initial_verdict: str | None = None
    warnings: tuple[str, ...] = ()
    quota_retry_seconds: int | None = None
    deployment: Deployment | None = None

    @property
    def comparison_status(self) -> str:
        # Preserve the verifier's judgment of the files. A provider interruption
        # *before submission* means that the scheduled model turn did not finish.
        return TerminalStatus.INFRA if self.quota_retry_seconds is not None else self.status


def _count(value: object) -> bool:
    return type(value) is int and value >= 0


def _quota_interruption(folder: Path, record: dict) -> int | None:
    """Read only the terminal ACP response, never logs, tool output or model rationale."""
    if record["host"] != "agy":
        return None
    native = record.get("native")
    if isinstance(native, dict) and native.get("host_error") == "quota_exhausted":
        delay = native.get("retry_after_seconds")
        if _count(delay) and 0 < delay <= 86400:
            return delay
    if not (folder / "agy.json").is_file():
        return None
    from mindie_bench.runner.drivers.agy_acp import quota_reset_seconds

    result = read_json(folder / "agy.json")
    answer = result.get("answer")
    if result.get("stop_reason") == "end_turn" and isinstance(answer, str):
        return quota_reset_seconds(answer)
    return None


def _usage(folder: Path, record: dict) -> Usage | None:
    native = record.get("native") or {}
    inputs, outputs = native.get("reported_input_tokens"), native.get("output_tokens")
    cached = native.get("reported_cache_read_tokens")
    if _count(inputs) and _count(outputs):
        complete = native.get("usage_incomplete", False) is False
        return Usage(inputs, outputs, cached if _count(cached) and cached <= inputs else None, complete)
    if record["host"] != "agy" or not (folder / "agy.json").is_file():
        return None
    # ACP publishes cumulative updates. Summing them would multiply token cost.
    for msg in reversed(read_json(folder / "agy.json").get("usage_updates", [])):
        u = msg.get("_meta", {}).get("antigravity", {}).get("turnUsage", {})
        total, out, read = u.get("totalTokens"), u.get("outputTokens"), u.get("cachedReadTokens")
        if _count(total) and _count(out) and out <= total:
            return Usage(total - out, out, read if _count(read) and read <= total - out else None, False)
    return None


def tool_counts(host: str, group: str, events: list[dict], *, read_only: bool = False) -> Calls:
    """Match each call to at most one subsequent receipt on the same RPC stream."""
    allowed = CATALOGS[host] if group != Group.G0 else set()
    if group == Group.G1:
        allowed = allowed - UNIFIED_TOOLS
    if read_only:
        allowed = allowed & READ_ONLY_TOOLS
    pending: dict[tuple[int, int | str], str] = {}
    completed: set[str] = set()
    total = successful = knowledge = kb_ok = 0
    explains = explain_ok = inline = prerequisite = spills = metadata = 0
    for event in events:
        kind = event["kind"]
        if kind not in ("call", "receipt"):
            continue
        name, peer, rpc = event.get("tool"), event.get("peer"), event.get("rpc")
        # Python compares True, 1 and 1.0 as equal. None of those cross-type
        # matches is evidence of a reply to the recorded request.
        if (not isinstance(name, str) or not name.strip() or not _count(peer)
                or not (type(rpc) is int or isinstance(rpc, str) and rpc.strip())):
            if kind == "call":
                raise ValueError("invalid tool call identity")
            continue
        key = peer, rpc
        if kind == "call":
            total += 1
            knowledge += int(name in UNIFIED_TOOLS)
            explains += int(name == "kb_explain")
            if key in pending:
                raise ValueError("ambiguous in-flight RPC")
            pending[key] = name
            continue
        if pending.get(key) != name:
            continue
        del pending[key]
        op = event.get("op_id")
        if (name in allowed and event.get("valid_rpc") is True and event.get("error") is False
                and event.get("effect_state") == "completed" and isinstance(op, str) and op.strip()
                and op not in completed and (name not in SCHEMAS or event.get("schema") == SCHEMAS[name])):
            successful += 1
            kb_ok += int(name in UNIFIED_TOOLS)
            completed.add(op)
            if name == "kb_explain":
                explain_ok += 1
                if event.get("spill") is True:
                    spills += 1
                elif event.get("spill") is False:
                    if event.get("has_body") is True:
                        inline += 1
                    elif event.get("has_body") is False:
                        if event.get("requires_body") is True:
                            prerequisite += 1
                        else:
                            metadata += 1
    return Calls(total, successful, knowledge, kb_ok, explains, explain_ok, inline, prerequisite, spills, metadata)


def _auxiliary(folder: Path, rec: dict, *, read_only: bool) -> tuple[Usage | None, Calls | None, tuple[str, ...]]:
    warnings = list(rec.get("warnings") or [])
    usage = calls = None
    try:
        usage = _usage(folder, rec)
    except (OSError, ValueError, KeyError, AttributeError, TypeError):
        warnings.append("invalid_usage")
    try:
        events = json.loads((folder / "tools.json").read_bytes())
        if not isinstance(events, list):
            raise ValueError("invalid event stream")
        observed = tool_counts(rec["host"], rec["group"], events, read_only=read_only)
        expected = rec.get("tools") or {}
        if any(not _count(expected.get(field)) or expected[field] != count
               for field, count in (("calls", observed.total), ("successful", observed.successful))):
            warnings.append("tool_summary_mismatch")
        calls = observed
    except (OSError, ValueError, KeyError, AttributeError, TypeError):
        warnings.append("invalid_tool_events")
    return usage, calls, tuple(warnings)


def _verify(rec: dict, binding: dict, verdict: dict, seed: str | None) -> None:
    if binding["kind"] == "l2":
        proof = verdict["proof"]
        expected = dict(patch_sha256=rec["patch_sha256"], task_sha256=binding["oracle"],
                        oracle_sha256=binding["oracle_sha256"], source_commit=binding["base"])
        if proof["result"]["oracle_status"] != "intact":
            raise ValueError("incomplete oracle")
    else:
        proof = verdict
        expected = dict(judge_sha256=binding["judge"], oracle_sha256=binding["oracle"],
                        source_sha256=rec["solution"])
        if seed:
            expected["seed_sha256"] = seed
    expected.update(terminal_status=rec["status"], result=rec["verifier"])
    if (any(proof.get(key) != value for key, value in expected.items())
            or proof["result"]["reward"] != float(rec["status"] == TerminalStatus.PASS)):
        raise ValueError("verdict differs from the frozen submission")


def _deployment(rec: dict, expected: dict) -> Deployment:
    """Keep host echoes and the effective CLI policy distinct from the planned route."""
    native = rec.get("native")
    native = native if isinstance(native, dict) else {}
    model, effort = native.get("reported_model"), native.get("thought_level")
    policy, config = rec.get("policy_model"), rec.get("model_config_sha256")
    if (policy is not None or config is not None) and (
        rec["host"] != "dsh" or policy != expected["model"]
        or not isinstance(config, str) or not re.fullmatch("[0-9a-f]{64}", config)
    ):
        raise ValueError("effective model policy differs from schedule or lacks its configuration digest")
    if rec["status"] in VALID and (
        (model is not None and model != expected["model"])
        or (effort is not None and effort != expected["effort"])
    ):
        raise ValueError("host reported a different model or reasoning effort")
    return Deployment(model, effort, policy, config)


def read_cell(root: Path, plan: dict, rep: int, host: str, tid: str, group: str, recheck: Path | None) -> Cell:
    if (host not in CATALOGS or tid not in plan["bindings"] or group not in tuple(Group)
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", tid)):
        raise ValueError("invalid cell in frozen schedule")
    folder = root / f"{host}-{tid}-{group}"
    where = rep, host, tid, group
    if folder.is_symlink():
        raise ValueError("indirect result folder")
    if not (folder / "result.json").is_file():
        started = (folder / "started.json").is_file()
        return Cell(*where, TerminalStatus.UNKNOWN if started else "blocked", started,
                    warnings=("missing_terminal_receipt",))
    rec = read_json(folder / "result.json")
    if ((rec["host"], rec["tid"], rec["group"], rec["agent"]) != (host, tid, group, plan["agent"])
            or rec["status"] not in STATUSES or type(rec["model_started"]) is not bool):
        raise ValueError("receipt identity differs from schedule")
    status, started = rec["status"], rec["model_started"]
    original = None
    if not started:
        if status in VALID:
            raise ValueError("valid verdict without a model attempt")
        return Cell(*where, status, False)
    binding = plan["bindings"][tid]
    budget = binding.get("timeout", binding.get("budget", plan.get("budget")))
    if (rec["admission"] != binding or rec["version"][host] != plan["version"][host]
            or (budget is not None and rec["budget"] != budget)):
        raise ValueError("model, budget or source changed after admission")
    deployment = _deployment(rec, plan["version"][host])
    if "skills" in plan:
        mount = {Group.G0: "none", Group.G1: "remote", Group.G2: "all", Group.G3: "all"}[group]
        skill = plan["skills"][host] if mount == "all" else None
        if rec.get("mount") != mount or rec.get("skill_sha256") != skill:
            raise ValueError("tool exposure differs from the scheduled group")
    if status in VALID:
        if status == TerminalStatus.FAIL and rec.get("reasons") == ["scope"]:
            pass
        else:
            _verify(rec, binding, read_json(folder / "verdict.json"), plan.get("seed_sha256"))
            if recheck is not None:
                # All valid submissions for that task must be rejudged, including former passes.
                stamp = read_json(recheck / "binding.json")
                new = read_json(recheck / (folder.name + ".json"))
                original, status = status, new["terminal_status"]
                if stamp["previous"] != binding or status not in VALID:
                    raise ValueError("incompatible recheck")
                _verify(dict(rec, status=status, verifier=new["result"]),
                        dict(binding, oracle=stamp["sha256"], oracle_sha256=stamp["oracle_sha256"]),
                        {"proof": new}, None)
    usage, tools, warnings = _auxiliary(folder, rec, read_only=plan.get("exposure") == "readonly-catalog-1")
    try:
        retry = _quota_interruption(folder, rec)
    except (OSError, ValueError, AttributeError, TypeError):
        retry = None
        warnings += ("invalid_acp_receipt",)
    seconds = rec.get("seconds")
    if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds < 0:
        seconds = None
        warnings += ("invalid_time",)
    return Cell(*where, status, started, "wall_deadline" in rec["reasons"], seconds, usage, tools, original,
                warnings, retry, deployment)


def _ratio(n: int, d: int) -> float | None:
    return n / d if d else None


def _time(cells: list[Cell]) -> dict:
    times = sorted(c.seconds for c in cells if c.seconds is not None)
    return dict(observed=len(times), mean=mean(times) if times else None, median=median(times) if times else None,
                p90=times[math.ceil(.9 * len(times)) - 1] if times else None)


def summarize(cells: list[Cell]) -> dict:
    counts = Counter(c.comparison_status for c in cells)
    interrupted = Counter(c.status for c in cells if c.quota_retry_seconds is not None)
    valid = [c for c in cells if c.comparison_status in VALID]
    successes = [c for c in valid if c.status == TerminalStatus.PASS]
    n = len(successes)
    started = sum(c.started for c in cells)
    usage = [c.usage for c in cells if c.usage is not None]
    complete = sum(u.complete for u in usage)
    inputs, outputs = sum(u.inputs for u in usage), sum(u.outputs for u in usage)
    costs = dict(observed=len(usage), complete=complete, lower_bound=started != complete,
                 input_including_cache=inputs if usage else None, output=outputs if usage else None,
                 cache_read=sum(u.cached for u in usage) if usage and all(u.cached is not None for u in usage) else None,
                 tokens_per_success=_ratio(inputs + outputs, n) if complete == started else None)
    tools = [c.tools for c in cells if c.tools is not None]
    calls, ok = sum(r.total for r in tools), sum(r.successful for r in tools)
    kb, kb_ok = sum(r.knowledge for r in tools), sum(r.knowledge_successful for r in tools)
    sessions = sum(r.total > 0 for r in tools)
    explains = sum(r.explain_calls for r in tools)
    explain_ok = sum(r.explain_successful for r in tools)
    bodies = sum(r.inline_bodies for r in tools)
    prerequisite = sum(r.prerequisite_only for r in tools)
    spills = sum(r.spills for r in tools)
    metadata = sum(r.metadata_only for r in tools)
    missing = explain_ok - bodies - prerequisite - spills - metadata
    delivery = dict(calls=explains, successful=explain_ok, inline=bodies, prerequisite_only=prerequisite,
                    spills=spills, metadata_only=metadata,
                    missing=missing, inline_rate=_ratio(bodies, explains) if not missing else None)
    tasks = {c.tid for c in cells}
    missed = {c.tid for c in cells if c.comparison_status != TerminalStatus.PASS}
    deployments = [c.deployment for c in cells if c.deployment]
    return dict(planned=len(cells), distinct_tasks=len(tasks), all_repetitions_passed=len(tasks - missed),
                deployment=dict(reported_model=sum(d.reported_model is not None for d in deployments),
                                reported_effort=sum(d.reported_effort is not None for d in deployments),
                                policy_bound=sum(d.policy_model is not None for d in deployments)),
                started=started, valid=len(valid), **{s.value: counts[s] for s in TerminalStatus},
                provider_quota=sum(interrupted.values()), interrupted_statuses=dict(interrupted),
                blocked=counts["blocked"], timeouts=sum(c.timeout for c in cells), success_rate=_ratio(n, len(valid)),
                valid_seconds=_time(valid), success_seconds=_time(successes), usage=costs,
                tools=dict(observed=len(tools), missing=started - len(tools), sessions=sessions,
                           session_rate=_ratio(sessions, len(tools)),
                           calls=calls, successful=ok, success_rate=_ratio(ok, calls),
                           knowledge=kb, knowledge_successful=kb_ok, knowledge_success_rate=_ratio(kb_ok, kb),
                           non_knowledge=calls - kb, non_knowledge_successful=ok - kb_ok,
                           non_knowledge_success_rate=_ratio(ok - kb_ok, calls - kb), explain=delivery))


def _paired_tokens(pairs: list[tuple[Cell, Cell]]) -> dict:
    """Meter identical populations on both arms, including unsuccessful attempts."""
    metered = [(a.usage, b.usage) for a, b in pairs
               if a.usage and b.usage and a.usage.complete and b.usage.complete]
    return dict(observed=len(metered),
                baseline=sum(a.inputs + a.outputs for a, _ in metered) if metered else None,
                treatment=sum(b.inputs + b.outputs for _, b in metered) if metered else None)


def _paired(cells: list[Cell], group: str) -> dict:
    ref = {(c.repetition, c.tid): c for c in cells if c.group == Group.G0}
    pairs = [(ref[c.repetition, c.tid], c) for c in cells
             if c.group == group and (c.repetition, c.tid) in ref]
    valid = [(a, b) for a, b in pairs if a.comparison_status in VALID and b.comparison_status in VALID]
    wins = sum(a.status != b.status and b.status == TerminalStatus.PASS for a, b in valid)
    losses = sum(a.status != b.status and a.status == TerminalStatus.PASS for a, b in valid)
    both = [(a, b) for a, b in valid if a.status == b.status == TerminalStatus.PASS]
    timed = [(a, b) for a, b in both if a.seconds is not None and b.seconds is not None]
    return dict(planned=len(pairs), valid=len(valid), wins=wins, losses=losses, ties=len(valid) - wins - losses,
                baseline=summarize([a for a, _ in valid]), treatment=summarize([b for _, b in valid]),
                valid_tokens=_paired_tokens(valid),
                net_success=wins - losses, both_passed=len(both), baseline_seconds=_time([a for a, _ in timed]),
                treatment_seconds=_time([b for _, b in timed]), both_passed_tokens=_paired_tokens(both))


def rows_for(cells: list[Cell]) -> list[dict]:
    """Keep each native host and arm separate, including partially observed pairs."""
    rows = []
    for host in sorted({c.host for c in cells}):
        configs = {c.deployment.model_config_sha256 for c in cells if c.host == host and c.deployment}
        if len(configs - {None}) > 1:
            raise ValueError("effective model configuration changed across matched sessions")
        runs = [c for c in cells if c.host == host and c.tid != "seed"]
        for group in sorted({c.group for c in runs}):
            metrics = summarize([c for c in runs if c.group == group])
            rows.append(dict(host=host, group=group, **metrics,
                             paired=_paired(runs, group) if group != Group.G0 else None))
    return rows


def replacement_oracles(rechecks: list[Path] | None) -> dict[str, Path]:
    corrections = {}
    for path in rechecks or []:
        previous = read_json(path / "binding.json")["previous"]
        tid = previous["instance_id"]
        if tid in corrections or previous["kind"] != "l2":
            raise ValueError("expected one replacement oracle per L2 task")
        corrections[tid] = path
    return corrections


def acceptance(roots: list[Path], *, rechecks: list[Path] | None = None) -> dict:
    """Pool only matched repetitions. A missing result still consumes a planned slot."""
    if not roots or (rechecks and len(roots) > 1):
        raise ValueError("provide at least one run and recheck only a single original matrix")
    corrections = replacement_oracles(rechecks)
    plans, cells = [], []
    identity = None
    for i, root in enumerate(roots, start=1):
        plan = read_json(root / "plan.json")
        schedule = [(h, t, g) for h, rows in plan["schedule"].items() for t, g in rows]
        if (not schedule or len(schedule) != len(set(schedule)) or set(corrections) - {t for _, t, _ in schedule}
                or digest(plan) in plans):
            raise ValueError("empty or duplicate schedule, run, or unrelated oracle")
        signature = digest([plan.get(k) for k in ("agent", "version", "bindings", "budget", "feed_sha256",
                                                   "skills", "source", "exposure")] + [sorted(schedule)])
        if identity is not None and identity != signature:
            raise ValueError("different experiments cannot be pooled as repetitions")
        identity = signature
        plans.append(digest(plan))
        for host, tid, group in schedule:
            cells.append(read_cell(root, plan, i, host, tid, group, corrections.get(tid)))
    return dict(schema="mindie-bench/native-acceptance/1", plans=plans, agent=plan["agent"],
                version=plan["version"], rows=rows_for(cells), cells=[asdict(c) for c in cells],
                seed_cost=[dict(host=h, **summarize([c for c in cells if c.host == h and c.tid == "seed"]))
                           for h in sorted({c.host for c in cells if c.tid == "seed"})])
