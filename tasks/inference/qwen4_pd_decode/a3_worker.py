"""Host-side single-job adapter for a3_controller. No shell or remote transport.

[Role] A trusted deployment supplies the four service operations below.
[Invariants] Never restart P. Each non-baseline job rebuilds D, even for BB or AA.
[Timeouts & Locks] The service must enforce each absolute monotonic deadline.
A lock and an exclusive directory claim prevent replay of a submitted job.
[Side-Effect Policy] One job receipt, with references to original measurements.
"""

from __future__ import annotations

import fcntl
import re
import runpy
import time
from pathlib import Path
from typing import Callable, Protocol

HERE = Path(__file__).resolve().parent
CONTROL = runpy.run_path(str(HERE / "a3_controller.py"))
AUDIT = CONTROL["AUDIT"]
read, encode, decode, sha = (AUDIT[k] for k in ("read", "encode", "decode", "sha"))
require, integer = AUDIT["require"], AUDIT["integer"]


class Service(Protocol):
    """All operations return only after the corresponding files are closed."""

    def status(self) -> dict: ...

    def rebuild(self, config: dict, until_ns: int, *, cache_root: Path) -> None: ...

    def measure(self, phase: str, label: str, seed: str, until_ns: int) -> None: ...

    def capture(self, label: str, side: str, until_ns: int) -> None: ...


def execute(entry: Path, service: Service, *, clock: Callable[[], int] = time.monotonic_ns) -> dict:
    """Consume only a controller entry. Paths and commands never come from a proposal."""
    entry = entry.absolute()
    root = entry.parent
    job = decode(read(entry))
    key, act = job["id"], job["act"]
    require(re.fullmatch("[a-z0-9-]{1,45}", key) and entry.name == f"entry-{key}.json"
            and root.name == job["run"] and act in ("baseline", "candidate", "final"), "invalid job")
    cfg = CONTROL["normalize"](job["config"])
    require(encode(job["config"]) == encode(cfg), "incomplete Decode config")
    until = integer(job["until"], 1)
    read(HERE / "a3_pd.py", job["measurer"])
    driver = runpy.run_path(str(HERE / "a3_pd.py"))
    race = root / f"race-{key}"
    report = dict(id=key, run=root.name, act=act, config=cfg, attempts=[], captures={}, passed=False)

    def measure(phase: str, label: str, seed: str) -> dict:
        require(clock() < until, "trial expired")
        service.measure(phase, label, seed, until)
        raw = read(root / f"measure-{label}" / "result.json")
        row = decode(raw)
        schedule = driver["schedule"](phase, seed)
        require(row["phase"] == phase and row["label"] == label and row["run"] == job["run"]
                and row["script_sha256"] == job["measurer"] and row["plan_sha256"] == sha(encode(schedule))
                and row["generation"] == report["generation"] and row["p_pid"] == job["p_pid"]
                and encode(row["config"]) == encode(cfg), "measurement identity changed")
        report["attempts"].append(dict(phase=phase, label=label, passed=row["passed"], digest=sha(raw),
                                       tps=row.get("tps"), wall=row.get("pd_wall_tps"),
                                       started=row["started_ns"], ended=row["closed_ns"]))
        require(row["passed"] is True and [r["count"] for r in row["blocks"]] == [len(s) for _, s in schedule],
                "incomplete measurement")
        return row

    def capture(side: str) -> None:
        service.capture(key, side, until)
        path = root / f"audit-{key}-{side}.json"
        raw = read(path)
        snapshot = decode(raw)
        require(snapshot["run"] == root.name and snapshot["label"] == key and snapshot["side"] == side and
                snapshot["generation"] == report["generation"], "lease capture unrelated to measurement")
        report["captures"][path.name] = sha(raw)

    with (root / ".trial.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        race.mkdir(mode=0o700)
        report["started_ns"] = clock()
        stage = "activate"
        try:
            require(report["started_ns"] < until, "expired job")
            current = service.status()
            producer = current["roles"]["p"]
            require(current["run"] == job["run"] and producer["pid"] == job["p_pid"] and producer["ready"] is True,
                    "producer changed")
            producer_state = encode(producer)
            generation = integer(current["generation"])
            if act == "baseline":
                require(generation == 0 and cfg == CONTROL["normalize"]({}), "not the initial Decode service")
            else:
                # A repeated config can otherwise load a stale graph for a different model head.
                cache = race / "vllm-cache"
                cache.mkdir(mode=0o700)
                service.rebuild(decode(encode(cfg)), min(until, clock() + 1200 * CONTROL["NS"]),
                                cache_root=cache)
                current = service.status()
                require(current["decode_cache_root"] == str(cache) and cache.resolve(strict=True) == cache,
                        "reused Decode compiler cache")
                report["cache_scope"] = cache.relative_to(root).as_posix()
                generation += 1
            status = AUDIT["check_status"](current, job["run"], generation, cfg)
            require(encode(status["roles"]["p"]) == producer_state, "producer changed during rebuild")
            report.update(generation=generation, ready_ns=clock())
            stage = "warm"
            warm = measure("warm", key + "-warm", job["warm_seed"])
            report["qa"] = warm["blocks"][1]["count"]
            if act == "final":
                stage = "before"
                capture("before")
                try:
                    stage = "final"
                    runs = [measure("final", key, job["seed"])]
                finally:
                    capture("after")
            else:
                stage = "develop"
                runs = [measure("develop", f"{key}-d{i}", job["seed"]) for i in range(1, 4)]
            blocks = [b for r in runs for b in r["blocks"]]
            totals = AUDIT["score"](blocks, 1)
            report.update(label=runs[-1]["label"], p95=max(b["p95_s"] for b in blocks),
                          scores=[dict(rate=r["tps"], per_block=[round(b["tps"], 1) for b in r["blocks"]])
                                  for r in runs], passed=True, **totals)
        except Exception as exc:
            report["failure"] = f"{stage}: {type(exc).__name__}"
        report["closed_ns"] = clock()
        if report["closed_ns"] > until:
            report.update(passed=False, failure="trial expired")
        CONTROL["write"](race / "result.json", report)
    return report
