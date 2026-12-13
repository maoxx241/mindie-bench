"""Private A3 Qwen4 configuration race. Run on the worker's monotonic clock.

[Role] Admit decisions, preserve the four-hour deadline and order independent
Decode rebuilds. Only the external service auditor can publish a score.
[Invariants] Controller sources and records are host-owned. Candidates see only
the history projection and return bounded JSON. No candidate code is executed.
[Timeouts & Locks] One nonblocking owner per run. Each command consumes at most
one completed receipt. A disconnect never causes a second generation request.
[Side-Effect Policy] Write private state and the worker's immutable entry files.
"""

from __future__ import annotations

import argparse
import fcntl
import os
import re
import runpy
import stat
import tempfile
import time
from pathlib import Path
from typing import Callable, TypedDict

HERE = Path(__file__).resolve().parent
AUDIT = runpy.run_path(str(HERE / "a3_audit.py"))
read, encode, decode, sha = (AUDIT[k] for k in ("read", "encode", "decode", "sha"))
require, integer = AUDIT["require"], AUDIT["integer"]
NS = 10**9
WINDOW = 14_400 * NS
# The worker must leave time for a last explicit retention decision.
START_RESERVE, TRIAL_RESERVE, LAST_DECISION, CLOSE_RESERVE = (s * NS for s in (1150, 450, 1550, 110))
PUBLIC = ("id", "act", "generation", "passed", "config", "scores", "tps", "pd_wall_tps", "p95", "tokens")


class Config(TypedDict):
    max_num_seqs: int
    max_num_batched_tokens: int
    gpu_memory_utilization: float
    capture_sizes: list[int]
    hccl_buffsize: int
    multistream_overlap_shared_expert: bool


def normalize(raw: dict) -> Config:
    """Every partial proposal starts from the original baseline, never the incumbent."""
    cfg: Config = dict(max_num_seqs=32, max_num_batched_tokens=8192, gpu_memory_utilization=.9,
                       capture_sizes=[], hccl_buffsize=768, multistream_overlap_shared_expert=True)
    require(type(raw) is dict and raw.keys() <= cfg.keys(), "unknown Decode parameter")
    cfg.update(raw)
    for key, low, high in (("max_num_seqs", 1, 128), ("max_num_batched_tokens", 512, 32768),
                           ("hccl_buffsize", 256, 1024)):
        require(type(cfg[key]) is int and low <= cfg[key] <= high, f"invalid {key}")
    memory = cfg["gpu_memory_utilization"]
    require(type(memory) in (int, float) and .75 <= memory <= .95, "invalid gpu_memory_utilization")
    require(type(cfg["multistream_overlap_shared_expert"]) is bool, "invalid shared expert overlap")
    n = cfg["max_num_seqs"]
    sizes = raw.get("capture_sizes", sorted({1 << i for i in range(n.bit_length())} | {n}))
    require(type(sizes) is list and 1 <= len(sizes) <= 32 and all(type(v) is int and v > 0 for v in sizes)
            and sizes == sorted(set(sizes)) and sizes[-1] == n, "invalid capture_sizes")
    cfg["capture_sizes"] = sizes.copy()
    return cfg


def write(path: Path, value: dict, *, replace: bool = False) -> None:
    """Publish a complete file. Only the private checkpoint may be replaced."""
    raw = encode(value)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
        tmp = Path(out.name)
        try:
            out.write(raw)
            out.flush()
            os.fsync(out.fileno())
            if replace:
                tmp.replace(path)
            else:
                try:
                    os.link(tmp, path)
                except FileExistsError:
                    require(read(path) == raw, f"conflicting {path.name}")
        finally:
            tmp.unlink(missing_ok=True)


def load_proposal(path: Path) -> dict:
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as f:
        info = os.fstat(f.fileno())
        require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and info.st_size <= 20_000,
                "expected a single regular proposal file")
        raw = f.read(20_001)
        require(len(raw) == info.st_size, "incomplete proposal")
    return decode(raw)


def initial(root: Path, host: str, card: int, order: str, seeds: dict, opened: int) -> dict:
    require(host in ("codex", "agy", "dsh") and order in ("ABBA", "BAAB"), "unknown host or order")
    require(set(seeds) == {"warm", "develop", "final"} and all(
        re.fullmatch("[a-z0-9-]{16,80}", seed) for seed in seeds.values())
        and len(set(seeds.values())) == 3, "three distinct workload seeds required")
    require(not any(root.glob("entry-*.json")), "run already admitted")
    raw = read(root / "host.json")
    machine = decode(raw)
    require(re.fullmatch("[a-f0-9]{32}", root.name) and root.name == machine["nonce"], "wrong run")
    devices = [int(row[3]) for row in machine["admitted"]["mapping"]]
    require(len(devices) == 4 and devices[2:] == [2 * integer(card), 2 * card + 1], "wrong Decode card")
    baseline = normalize({})
    for role in ("p", "d"):
        launch = decode(read(root / f"{role}-0000.json"))
        AUDIT["check_launch"](launch, role, devices)
        if role == "d":
            AUDIT["fixed_decode"](launch, baseline)
    events = [decode(row) for row in read(root / "events.jsonl").splitlines()]
    producer = AUDIT["start_event"](events, "p", 0)
    require(producer["monotonic"] * NS < opened, "producer must precede admission")
    frozen = dict(schema=1, host=host, run=root.name, leased_physical_cards=[card], order=order,
                  baseline_config=baseline, host_sha256=sha(raw), script_sha256=sha(read(HERE / "a3_pd.py")),
                  seed_sha256=sha(seeds["final"].encode()), dev_seed_sha256=sha(seeds["develop"].encode()))
    return dict(frozen=frozen, seeds=seeds, p_pid=integer(producer["pid"], 1), opened_ns=opened,
                until_ns=opened + WINDOW, now_ns=opened, runs=[], queue=[], rounds=[], active=None,
                decision=0, decisions=[], messages=[], selection=None, incumbent=None)


def accept(state: dict, proposal: dict, decision: int, clock: Callable[[], int]) -> None:
    require(not state["active"] and not state["selection"] and decision == state["decision"] + 1
            and not state["queue"], "stale or out-of-order decision")
    require(set(proposal) == {"retain", "try", "reason"} and type(proposal["try"]) is list
            and len(proposal["try"]) <= 3 and type(proposal["reason"]) is str
            and proposal["reason"].strip(), "expected retain, up to three trials and a reason")
    chosen = next((r for r in state["runs"] if r["id"] == proposal["retain"] and r["passed"]), None)
    require(chosen is not None, "retain a successfully measured ID")
    queue, messages = [], []
    for item in proposal["try"]:
        try:
            config = normalize(item)
            require(config not in queue and all(config != r["config"] for r in state["runs"]), "already tried")
            queue.append(config)
        except ValueError as exc:
            messages.append(str(exc))
    # Timestamp only after reading and validating the entire proposal.
    now = clock()
    require(chosen["closed_ns"] <= now and state["now_ns"] <= now <= state["until_ns"], "decision outside budget")
    done = not proposal["try"] or state["until_ns"] - now < LAST_DECISION
    state["decisions"].append(dict(decision=decision, selected_ns=now, proposal=proposal, errors=messages))
    state.update(decision=decision, incumbent=chosen["id"], selected_ns=now, reason=proposal["reason"][:1800],
                 messages=messages, queue=[] if done else queue, done=done, now_ns=now)


def audit_plan(frozen: dict, selection: dict, rounds: list[dict]) -> dict:
    """Build the exact a3_audit input from a sealed decision and four worker receipts."""
    chosen = selection["sealed"]
    labels, captures = [], {}
    previous, generation = selection["sealed_ns"], chosen["generation"]
    require(len(rounds) == 4 and frozen["order"] in ("ABBA", "BAAB"), "unbalanced final")
    for letter, report in zip(frozen["order"], rounds, strict=True):
        label = report["id"]
        expected = frozen["baseline_config"] if letter == "A" else chosen["config"]
        require(report["passed"] is True and report["act"] == "final" and report["run"] == frozen["run"]
                and report["label"] == label and label not in labels and encode(report["config"]) == encode(expected)
                and previous <= report["started_ns"] < report["closed_ns"] and report["generation"] > generation,
                "wrong or reused final rebuild")
        require(set(report["captures"]) == {f"audit-{label}-{s}.json" for s in ("before", "after")},
                "missing final snapshots")
        labels.append(label)
        captures.update(report["captures"])
        previous, generation = report["closed_ns"], report["generation"]
    return dict(frozen, opened_ns=selection["opened_ns"], selected_ns=selection["selected_ns"],
                sealed_ns=selection["sealed_ns"], selected_label=chosen["label"],
                selected_generation=chosen["generation"], candidate_config=chosen["config"],
                labels=labels, capture_sha256=captures)


def enqueue(state: dict, act: str, key: str, config: Config, until: int) -> None:
    frozen, seeds = state["frozen"], state["seeds"]
    state["active"] = dict(id=key, act=act, config=config, run=frozen["run"], p_pid=state["p_pid"],
                           measurer=frozen["script_sha256"], until=until, warm_seed=seeds["warm"],
                           seed=seeds["final" if act == "final" else "develop"])


def screen(root: Path, job: dict, report: dict) -> None:
    """Check the worker's signed-off summaries before making an ID eligible for retention."""
    previous = integer(report["ready_ns"], 1)
    require(previous >= report["started_ns"], "readiness before job start")
    blocks, scores = [], []
    for attempt in report["attempts"]:
        # Labels were matched to the job before constructing a path.
        path = root / ("measure-" + attempt["label"]) / "result.json"
        raw = decode(read(path, attempt["digest"]))
        require(raw["phase"] == attempt["phase"] and raw["label"] == attempt["label"] and
                raw["generation"] == report["generation"] and raw["run"] == job["run"] and
                raw["p_pid"] == job["p_pid"] and raw["script_sha256"] == job["measurer"] and
                encode(raw["config"]) == encode(job["config"]) and raw["passed"] is True,
                "wrong measurement")
        require(previous <= raw["started_ns"] == attempt["started"] < raw["closed_ns"] ==
                attempt["ended"] <= report["closed_ns"], "invalid measurement timeline")
        previous = raw["closed_ns"]
        if raw["phase"] == "warm":
            require([b["count"] for b in raw["blocks"]] == [16, 12], "missing quality checks")
        else:
            blocks.extend(raw["blocks"])
            scores.append(dict(rate=raw["tps"], per_block=[round(b["tps"], 1) for b in raw["blocks"]]))
    totals = AUDIT["score"](blocks, 1)
    require(encode(scores) == encode(report["scores"]) and
            all(totals[k] == report[k] for k in ("tokens", "ns", "tps", "pd_wall_tps")),
            "worker and measured totals differ")


def consume(root: Path, state: dict, report: dict, now: int) -> None:
    """A worker receipt permits selection. Scoring still requires the original raw evidence."""
    job = state["active"]
    previous = state["rounds"] or state["runs"]
    left = previous[-1]["closed_ns"] if previous else state["opened_ns"]
    if state["selection"]:
        left = max(left, state["selection"]["sealed_ns"])
    require(all(encode(report[k]) == encode(job[k]) for k in ("run", "id", "act", "config"))
            and type(report["passed"]) is bool and left <= integer(report["started_ns"], 1)
            < integer(report["closed_ns"], 1) <= now, "job identity or clock mismatch")
    final = job["act"] == "final"
    if report["passed"]:
        key = job["id"]
        phase = "final" if final else "develop"
        labels = [key] if final else [f"{key}-d{i}" for i in range(1, 4)]
        expected = [("warm", key + "-warm"), *((phase, label) for label in labels)]
        attempts = report["attempts"]
        require(report["closed_ns"] <= job["until"] and report["qa"] == 12 and report["label"] == labels[-1]
                and [(r["phase"], r["label"]) for r in attempts] == expected
                and all(r["passed"] is True for r in attempts), "incomplete or late job")
        generation = integer(report["generation"])
        earlier = [r.get("generation", -1) for r in state["runs"] + state["rounds"]]
        require(generation == 0 if job["act"] == "baseline" else generation > max(earlier),
                "Decode generation reused")
        screen(root, job, report)
    state["rounds" if final else "runs"].append(report)
    state["active"] = None


def public_record(report: dict) -> dict:
    record = {k: report[k] for k in PUBLIC if k in report}
    record["duration_s"] = (report["closed_ns"] - report["started_ns"]) / NS
    if not report["passed"]:
        # Do not expose private logs, command lines, paths or held-out workload data.
        stage = report.get("failure", "").partition(":")[0]
        record["failure"] = stage if stage in ("activate", "warm", "develop", "trial expired") else "trial failed"
    return record


def advance(state: dict, now: int) -> dict:
    """Choose a single deterministic next action. No score-based implicit retention."""
    require(state["now_ns"] <= now, "clock regressed")
    state["now_ns"] = now
    frozen = state["frozen"]
    remaining = state["until_ns"] - now
    if state["active"]:
        return {"action": "measure", "entry": f"entry-{state['active']['id']}.json"}
    if not state["runs"]:
        enqueue(state, "baseline", "base", frozen["baseline_config"], state["until_ns"])
    elif not state["runs"][0]["passed"]:
        return {"action": "blocked", "reason": "baseline failed"}
    elif state["selection"] or state.get("done") or remaining < CLOSE_RESERVE:
        if not state["incumbent"]:
            return {"action": "blocked", "reason": "no selection in budget"}
        if not state["selection"]:
            chosen = next(r for r in state["runs"] if r["id"] == state["incumbent"])
            sealed = {k: chosen[k] for k in ("id", "generation", "label", "config", "tps", "scores")}
            state["selection"] = dict(opened_ns=state["opened_ns"], selected_ns=state["selected_ns"],
                                      sealed_ns=min(now, state["until_ns"]), observed_close_ns=now,
                                      decision=state["decision"], reason=state["reason"], sealed=sealed)
            state["queue"] = []
        rounds = state["rounds"]
        if rounds and not rounds[-1]["passed"]:
            return {"action": "blocked", "reason": "final failed", "id": rounds[-1]["id"]}
        if len(rounds) == 4:
            return {"action": "audit"}
        letter = frozen["order"][len(rounds)]
        config = frozen["baseline_config"] if letter == "A" else state["selection"]["sealed"]["config"]
        enqueue(state, "final", f"final-{len(rounds) + 1}", config, now + 2100 * NS)
    elif state["queue"] and remaining > START_RESERVE:
        enqueue(state, "candidate", f"cfg{len(state['runs']):02d}", state["queue"].pop(0),
                state["until_ns"] - TRIAL_RESERVE)
    else:
        state["queue"] = []
        history = dict(remaining_seconds=remaining // NS, final_selection=remaining < LAST_DECISION,
                       current_retained=state["incumbent"], default_config=frozen["baseline_config"],
                       previous_reason=state.get("reason", ""), controller_messages=state["messages"][-4:],
                       measured=[public_record(r) for r in state["runs"]])
        return dict(action="propose", decision=state["decision"] + 1, history=history)
    return {"action": "measure", "entry": f"entry-{state['active']['id']}.json"}


def dispatch(root: Path, private: Path, *, opening: dict | None = None, proposal: Path | None = None,
             decision: int | None = None, audit: bool = False, clock: Callable[[], int] = time.monotonic_ns,
             boot: str | None = None) -> dict:
    """Checkpoint before exposing a job. An already claimed job is never dispatched again."""
    root, private = root.resolve(strict=True), private.resolve()
    private.mkdir(mode=0o700, exist_ok=True)
    checkpoint = private / "state.json"
    with (root / ".controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if boot is None:
            boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        if opening is not None:
            require(not checkpoint.exists(), "controller already opened")
            state = initial(root, **opening, opened=clock())
            state.update(boot=boot, controller=sha(read(HERE / "a3_controller.py")),
                         auditor=sha(read(HERE / "a3_audit.py")))
        else:
            state = decode(read(checkpoint))
        frozen = state["frozen"]
        require(state["boot"] == boot and state["until_ns"] == state["opened_ns"] + WINDOW
                and root.name == frozen["run"], "changed clock, run or budget")
        for path, expected in ((root / "host.json", frozen["host_sha256"]), (HERE / "a3_pd.py", frozen["script_sha256"]),
                               (HERE / "a3_controller.py", state["controller"]), (HERE / "a3_audit.py", state["auditor"])):
            read(path, expected)
        if proposal is not None:
            accept(state, load_proposal(proposal), integer(decision, 1), clock)
        active = state["active"]
        if active:
            entry = root / f"entry-{active['id']}.json"
            write(entry, active)
            worker = root / f"race-{active['id']}"
            result = worker / "result.json"
            if result.exists():
                consume(root, state, decode(read(result)), clock())
            elif audit:
                raise ValueError("no complete sealed comparison")
            elif clock() >= active["until"]:
                return dict(action="blocked", reason="missing worker receipt at deadline", id=active["id"])
            elif worker.exists():
                return dict(action="await", id=active["id"])
        action = advance(state, clock())
        if audit:
            require(action["action"] == "audit", "no complete sealed comparison")
        write(checkpoint, state, replace=True)
        if state["selection"]:
            write(private / "selection.json", state["selection"])
        if action["action"] == "measure":
            write(root / action["entry"], state["active"])
        elif action["action"] == "audit":
            plan = audit_plan(frozen, state["selection"], state["rounds"])
            write(private / "plan.json", plan)
            if audit:
                score = AUDIT["audit"](root, plan, state["seeds"]["final"])
                write(private / "score.json", score)
                return dict(action="scored", **score)
        return action


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="host-owned runs/<run> directory")
    parser.add_argument("--private", type=Path, required=True, help="one private controller directory per lane")
    commands = parser.add_subparsers(dest="command", required=True)
    start = commands.add_parser("open")
    start.add_argument("--host", choices=("codex", "agy", "dsh"), required=True)
    start.add_argument("--card", type=int, required=True)
    start.add_argument("--order", choices=("ABBA", "BAAB"), required=True)
    start.add_argument("--seeds", type=Path, required=True)
    commands.add_parser("step")
    submit = commands.add_parser("submit")
    submit.add_argument("--proposal", type=Path, required=True)
    submit.add_argument("--decision", type=int, required=True)
    commands.add_parser("audit")
    args = parser.parse_args()
    os.umask(0o077)
    try:
        opening = None
        if args.command == "open":
            opening = dict(host=args.host, card=args.card, order=args.order, seeds=decode(read(args.seeds.absolute())))
        response = dispatch(args.root, args.private, opening=opening, proposal=getattr(args, "proposal", None),
                            decision=getattr(args, "decision", None), audit=args.command == "audit")
    except (OSError, ValueError, TypeError, KeyError, IndexError, OverflowError) as exc:
        parser.error(f"no score: {exc}")
    print(encode(response).decode())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
