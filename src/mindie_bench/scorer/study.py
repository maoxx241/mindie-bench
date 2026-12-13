"""Join all native queues to the original private task plan.

[Role] Audit a full acceptance study, including independent replay repetitions.
[Invariants] Each scheduled cell has exactly one slot. Hardware scores stay separate.
[Timeouts & Locks] Pure file reads, no locks.
[Side-Effect Policy] Never execute a submitted solution or alter its record.
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from mindie_bench.io import digest, read_json
from mindie_bench.runner.acceptance_plan import SCENARIOS
from mindie_bench.scorer.acceptance import Cell, read_cell, replacement_oracles, rows_for

IDENTITY = ("agent", "source", "feed_sha256", "skills", "version", "exposure")
KINDS = {"repository": "l2", "replay": "field"}


def _check_queue(plan: dict, bank: dict, schedule: dict, kind: str) -> None:
    ids = {tid for jobs in schedule.values() for tid, _ in jobs}
    if (not ids or plan["schedule"] != schedule or set(plan["version"]) != set(schedule)
            or set(plan["skills"]) != set(schedule)):
        raise ValueError("queue differs from frozen host order or model coverage")
    if (plan["bindings"] != {tid: bank["bindings"][tid] for tid in ids}
            or any(v["kind"] != KINDS[kind] for v in plan["bindings"].values())
            or any(bank["scenarios"][tid] not in SCENARIOS for tid in ids)):
        raise ValueError("queue does not match original tasks")
    if kind == "repository" and plan["bank"] != bank["manifest_sha256"]:
        raise ValueError("bank manifest changed")


def study(bank: dict, roots: list[Path], *, host: str | None = None, rechecks: list[Path] | None = None) -> dict:
    """Use one predeclared host or the entire bank. Do not infer a subset from completed runs."""
    if bank["schema"] != "mindie-bench/task-plan/1":
        raise ValueError("expected the original task plan")
    lanes = [lane for lane in bank["lanes"] if lane["kind"] != "hardware"]
    if not lanes or len(roots) != len(lanes):
        raise ValueError("provide every non-hardware queue in task-plan order")
    corrections = replacement_oracles(rechecks)
    plans, seeds, seen = [], set(), set()
    cells: list[Cell] = []
    kinds, identity = {}, None
    for root, lane in zip(roots, lanes, strict=True):
        kind, rep = lane["kind"], lane["repetition"]
        schedule = lane["schedule"]
        if kind not in KINDS or host is not None and host not in schedule:
            raise ValueError("unexpected queue kind or host")
        if host is not None:
            schedule = {host: schedule[host]}
        plan = read_json(root / "plan.json")
        _check_queue(plan, bank, schedule, kind)
        current = {key: plan[key] for key in IDENTITY}
        if identity is not None and identity != current:
            raise ValueError("study changed product, runner, exposure or host model")
        identity = current
        if kind == "replay":
            if not plan.get("seed_sha256") or plan["seed_sha256"] in seeds:
                raise ValueError("missing or reused replay seed")
            seeds.add(plan["seed_sha256"])
        stamp = digest(plan)
        if stamp in plans:
            raise ValueError("duplicate queue")
        plans.append(stamp)
        for client, jobs in schedule.items():
            for tid, group in jobs:
                key = client, tid, group, rep
                if key in seen:
                    raise ValueError("duplicate study cell")
                seen.add(key)
                kinds[tid] = kind
                cells.append(read_cell(root, plan, rep, client, tid, group, corrections.get(tid)))
    if set(corrections) - set(kinds):
        raise ValueError("unrelated replacement oracle")
    replacements = {}
    for tid, path in corrections.items():
        binding = read_json(path / "binding.json")
        if binding["previous"] != bank["bindings"][tid]:
            raise ValueError("incompatible replacement oracle")
        replacements[tid] = binding
    hardware = [lane["schedule"] for lane in bank["lanes"] if lane["kind"] == "hardware"]
    return dict(
        schema="mindie-bench/native-study/1", bank_sha256=digest(bank), plans=plans, **identity,
        selected_host=host, replacements=replacements, separate_hardware=hardware,
        rows=rows_for(cells), cells=[asdict(c) for c in cells],
        scenarios={s: rows_for([c for c in cells if bank["scenarios"][c.tid] == s]) for s in SCENARIOS},
        populations={k: rows_for([c for c in cells if kinds[c.tid] == k]) for k in KINDS},
        tasks={tid: rows_for([c for c in cells if c.tid == tid]) for tid in sorted(kinds)},
    )
