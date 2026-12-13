"""Resolve the controller's blind incident bank to immutable inputs and finite queues.

[Role] Bind task identities, exposure, budgets and host order before admission.
[Invariants] Disjoint source queues, complete replay repetitions, separate live race.
[Timeouts & Locks] No model, solver or hardware call.
[Side-Effect Policy] Only reads the controller checkout. Never mount this plan for a candidate.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

from mindie_bench.evaluation.edit_scope import instruction_sha256
from mindie_bench.evaluation.oracle_freezer import freeze_oracle
from mindie_bench.io import sha256_file, task_hash
from mindie_bench.models import TaskSpec
from mindie_bench.runner.field import load_incident, read_regular
from mindie_bench.runner.repository_incident import OBSERVATIONS, prompt

SCENARIOS = ("functional", "performance", "accuracy")


def repository_binding(repo: Path, tid: str) -> dict:
    if not re.fullmatch(r"incident-[0-9]{2}", tid):
        raise ValueError("invalid repository incident")
    root = repo / "tasks/zh-vague" / tid
    spec = TaskSpec.load(root)
    if (spec.task.instance_id != tid or spec.task.evidence != "verified" or spec.task.role != "eval"
            or {p.name for p in (root / "environment").iterdir()} != {OBSERVATIONS}):
        raise ValueError("repository incident requires verified, isolated observations")
    frozen = freeze_oracle(root, spec.oracle)
    return dict(
        kind="l2", instance_id=tid, base=spec.environment["l2"].base_commit,
        oracle=task_hash(root), oracle_sha256=frozen.sha256,
        instruction_sha=instruction_sha256(prompt(root, "<workspace>", spec)),
        public=sha256_file(root / "environment" / OBSERVATIONS), timeout=spec.budget.timeout_sec,
    )


def _hardware(repo: Path, spec: dict) -> dict:
    if (spec["performance"] != ["qwen4_pd_decode"] or spec["groups"] != ["G2"]
            or spec["budget_seconds"] != 14_400):
        raise ValueError("expected one four-hour hardware race per host")
    tid, = spec["performance"]
    root = repo / "tasks/inference" / tid
    files = ("instruction.md", "environment.md", "a3_controller.py", "a3_worker.py", "a3_audit.py", "a3_pd.py")
    if not spec["protocol"] or spec["protocol"] not in read_regular(root / "environment.md", 65536).decode():
        raise ValueError("hardware protocol and environment do not match")
    return dict(
        kind="hardware", instance_id=tid, protocol=spec["protocol"], metric=spec["metric"],
        budget=spec["budget_seconds"], files={name: sha256_file(root / name) for name in files},
    )


def _schedule(hosts: list[str], order: list[str], index: int, tools: list[str]) -> dict:
    groups = ("G0", "G2")
    return {
        host: [[tid, groups[(i + index + j + k) % 2]] for j, tid in enumerate(order) for k in range(2)]
        + [[tid, "G1"] for tid in tools]
        for i, host in enumerate(hosts)
    }


def task_plan(repo: Path) -> dict:
    """Plan independent queues. A hardware lane cannot be pooled with CPU outcomes."""
    repo = repo.resolve(strict=True)
    path = repo / "benchmarks/engineering/acceptance.toml"
    config = tomllib.loads(read_regular(path, 65536).decode())
    hosts = config["hosts"]
    if hosts != ["codex", "agy", "dsh"]:
        raise ValueError("expected three distinct native hosts in the declared order")
    names = ("repository", "replay", "hardware")
    controls = {tid for key in SCENARIOS for tid in config["controls"].get(key, [])}
    if controls.intersection(tid for name in names for key in SCENARIOS for tid in config[name].get(key, [])):
        raise ValueError("a calibration control cannot count as a scored incident")
    bindings, scenarios, lanes = {}, {}, []
    for name in names:
        spec = config[name]
        ids = [tid for key in SCENARIOS for tid in spec.get(key, [])]
        if not ids or len(set(ids)) != len(ids) or set(ids).intersection(bindings):
            raise ValueError("empty or duplicated scenario assignment")
        scenarios.update({tid: key for key in SCENARIOS for tid in spec.get(key, [])})
        if name == "hardware":
            binding = _hardware(repo, spec)
            tid = binding["instance_id"]
            if ids != [tid]:
                raise ValueError("unexpected hardware task")
            bindings[tid] = binding
            lanes.append(dict(kind=name, repetition=1, schedule={h: [[tid, "G2"]] for h in hosts}))
            continue
        if spec["groups"] != ["G0", "G2"]:
            raise ValueError("paired tasks require one baseline and one full agent")
        if name == "repository":
            orders, tools = spec["lanes"], []
            if sorted(t for lane in orders for t in lane) != sorted(ids):
                raise ValueError("repository lanes must partition the complete bank")
            bindings.update({tid: repository_binding(repo, tid) for tid in ids})
        else:
            orders, tools = spec["orders"], spec["tools_only"]
            if (spec["repetitions"] != len(orders) or len(orders) < 2
                    or any(sorted(order) != sorted(ids) for order in orders)
                    or len(set(tools)) != len(tools) or not set(tools) < set(ids)
                    or spec["budget_seconds"] != 900):
                raise ValueError("incomplete replay ordering or invalid ablation subset")
            bindings.update({tid: load_incident(repo, tid).binding(spec["budget_seconds"]) for tid in ids})
        for i, order in enumerate(orders):
            if not order:
                raise ValueError("empty queue")
            rep = i if name == "replay" else 0
            lanes.append(dict(kind=name, repetition=rep + 1, schedule=_schedule(hosts, order, rep, tools)))
    for lane in lanes:
        jobs = [cell for rows in lane["schedule"].values() for cell in rows]
        lane["sessions"] = len(jobs)
        lane["session_seconds"] = sum(
            bindings[tid].get("timeout") or bindings[tid]["budget"] for tid, _ in jobs
        )
    return dict(
        schema="mindie-bench/task-plan/1", manifest_sha256=sha256_file(path),
        scenarios=scenarios, bindings=bindings, lanes=lanes, sessions=sum(q["sessions"] for q in lanes),
        session_seconds=sum(q["session_seconds"] for q in lanes),
    )
