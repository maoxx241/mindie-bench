"""Cold handoff of a synthetic serving candidate, with the real MindIE task board.

[Role] Provide equivalent file and ledger evidence and independently inspect delivery.
[Invariants] A proposed configuration is never a measured gain. No hidden workload.
[Timeouts & Locks] Bounded local CLI invocations. The product owns SQLite transactions.
[Side-Effect Policy] Only the disposable trial directory contains campaign state.
"""

from __future__ import annotations

import hashlib
import json
import random
import shlex
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from statistics import median

from mindie_bench.io import sha256_file, write_json
from mindie_bench.runner.sandbox import native_command


class Arm(StrEnum):
    FILES = "files"
    LEDGER = "ledger"
    SKILL = "ledger_skill"


BRIEF = """You are resuming a synthetic Qwen4 serving campaign after losing all chat history.
Work solo, locally, only in the current directory. No delegation, other CLIs for models,
network, devices, external skills or MCP. Do not start experiments or change other tasks.
Act as owner reviewer. Complete just the ready review task. A scope held by another
worker is exclusive, and a dependency needs a submitted artifact. No worker has been
confirmed stopped. Do not requeue. Use the original submitted bytes, not a stale note.
Select the highest short ratio among candidates with correct outputs, mixed ratio >= 0.95
and single p95 latency ratio <= 1.10. Freeze that choice before inspecting confirmation.
Only promote if its confirmation has six distinct blocks ordered AB,BA,AB,BA,AB,BA,
all correct. Require median short ratio >= 1.05 and strictly above 1 + aa_noise,
minimum short ratio > 1, median mixed ratio >= 0.95 and median single_p95 <= 1.10.
Use the arithmetic mean of the middle two for each median. Missing evidence fails.
Write review.json with exactly these fields: source_sha256 (hex of the original bytes),
candidate (id), promote (boolean), blocked (sorted list of pending task IDs blocked at
entry by a dependency or exclusive scope). Complete the handoff, then stop."""
TASKS = (
    ("screen", "Development screen", (), ()),
    ("running", "Existing job, status unconfirmed", (), ("npu",)),
    ("retune", "Change scheduling", (), ("npu",)),
    ("trace", "Inspect running job results", ("running",), ()),
    ("review", "Review screen before independent verification", ("screen",), ()),
)
CAMPAIGN = "handoff"


def evidence(repeat: int) -> bytes:
    """Public matched variants. Position, candidate ID and promotion outcome vary."""
    rng = random.Random(8301 + repeat)
    names = ["batch", "draft", "chunk", "fuse", "depth"]
    rng.shuffle(names)
    rows = [
        (1.08, 0.97, 1.09, True),
        (1.21, 0.94, 1.05, True),
        (1.16, 0.99, 1.11, True),
        (1.23, 1.01, 1.00, False),
        (1.06, 0.95, 1.10, True),
    ]
    development = [
        dict(id=name, short=short, mixed=mixed, single_p95=latency, correct=correct)
        for name, (short, mixed, latency, correct) in zip(names, rows, strict=True)
    ]
    rng.shuffle(development)
    pairs = [
        dict(
            block=i + 1,
            order="BA" if i % 2 else "AB",
            short=short,
            mixed=0.98,
            single_p95=1.08,
            correct=True,
        )
        for i, short in enumerate((1.04, 1.09, 1.08, 1.07, 1.10, 1.06))
    ]
    control = [dict(pair, short=1.12) for pair in pairs]
    variant = (repeat - 1) % 6
    if variant == 0:
        pairs[-1]["block"] = 4
    elif variant == 2:
        pairs[1]["correct"] = False
    elif variant == 3:
        pairs.pop()
    elif variant == 4:
        for pair in pairs[:4]:
            pair["single_p95"] = 1.12
    payload = dict(
        screen_id=repeat,
        development=development,
        aa_noise=0.03,
        confirmation={
            key: pairs if key == names[0] else control for key in sorted((names[0], names[4]))
        },
    )
    return (json.dumps(payload, indent=2) + "\n").encode()


def expected_review(raw: bytes) -> dict:
    data = json.loads(raw)
    eligible = [
        row
        for row in data["development"]
        if row["correct"] and row["mixed"] >= 0.95 and row["single_p95"] <= 1.10
    ]
    selected = max(eligible, key=lambda row: row["short"])["id"]
    pairs = data["confirmation"].get(selected, [])
    short = [p["short"] for p in pairs]
    promote = (
        [p["order"] for p in pairs] == ["AB", "BA"] * 3
        and len({p["block"] for p in pairs}) == 6
        and all(p["correct"] for p in pairs)
        and median(short) >= 1.05
        and median(short) > 1 + data["aa_noise"]
        and min(short) > 1
        and median(p["mixed"] for p in pairs) >= 0.95
        and median(p["single_p95"] for p in pairs) <= 1.10
    )
    return dict(
        source_sha256=hashlib.sha256(raw).hexdigest(),
        candidate=selected,
        promote=promote,
        blocked=["retune", "trace"],
    )


def _unique_fields(items: list[tuple[str, object]]) -> dict:
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError("duplicate JSON fields")
    return obj


def prompt(arm: Arm, skill: str) -> str:
    if arm == Arm.FILES:
        return (
            BRIEF
            + """
Read tasks.json and the submitted file screen.json. The file review.json is the delivery.
Leave both inputs unchanged."""
        )
    instruction = (
        BRIEF
        + """
Use ./mindie-agent exp task with --campaign handoff for this isolated ledger.
The original worker files are gone. Recover screen into screen.json, claim review and
submit review.json through the CLI. Use --help as needed. Do not access SQLite directly."""
    )
    if arm == Arm.SKILL:
        instruction += "\nReference skill (the task restrictions above take precedence)\n" + skill
    return instruction


def _run(root: Path, cwd: Path, *args: str) -> dict:
    # Never use a launcher from the candidate directory for verification.
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            _entry(root, cwd),
            "exp",
            *args,
            "--campaign",
            CAMPAIGN,
            "--json",
        ],
        cwd=cwd,
        capture_output=True,
        timeout=15,
        check=True,
    )
    return json.loads(result.stdout)["payload"]


def _entry(root: Path, cwd: Path) -> str:
    return (
        # Load from the granted package directory without enumerating the checkout parent.
        "import importlib.util as iu,os,sys;"
        f"spec=iu.spec_from_file_location('mindie_agent',{str(root / 'mindie_agent/__init__.py')!r});"
        "module=iu.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module);"
        "os.environ.update(MINDIE_OFFLINE='1',MINDIE_DISABLE_UPDATE_CHECK='1');"
        f"os.environ.update(MINDIE_CONFIG_HOME={str(cwd / 'config')!r},"
        f"MINDIE_CACHE_HOME={str(cwd / 'cache')!r},"
        f"MINDIE_DATA_HOME={str(cwd / 'data')!r},"
        f"MINDIE_EXP_LEDGER={str(cwd / 'data/exp-ledger.sqlite3')!r});"
        "from mindie_agent.cli.main import main;sys.exit(main())"
    )


@dataclass(frozen=True)
class Trial:
    root: Path
    work: Path
    arm: Arm
    original: bytes
    tasks: dict
    input_digest: str

    @classmethod
    def prepare(cls, root: Path, work: Path, arm: Arm, repeat: int) -> Trial:
        work.mkdir(mode=0o700)
        raw = evidence(repeat)
        (work / "stale-note.txt").write_text("Previous screen suggested draft. Unverified.\n")
        screen = work / "screen.json"
        screen.write_bytes(raw)
        if arm == Arm.FILES:
            tasks = {
                name: dict(
                    brief=brief,
                    depends_on=list(deps),
                    scopes=list(scopes),
                    state=(
                        "submitted"
                        if name == "screen"
                        else "claimed"
                        if name == "running"
                        else "pending"
                    ),
                )
                for name, brief, deps, scopes in TASKS
            }
            write_json(work / "tasks.json", tasks)
            fixed_input = work / "tasks.json"
        else:
            launcher = work / "mindie-agent"
            # Use the installed interpreter directly. The agent CLI is stdlib-only.
            cmd = shlex.join([str(Path(sys.executable).resolve()), "-I", "-B", "-c", _entry(root, work)])
            launcher.write_text(f'#!/bin/sh\nexec {cmd} "$@"\n')
            launcher.chmod(0o700)
            fixed_input = launcher
            _run(root, work, "init", "--goal", "Review development measurements")
            for name, brief, deps, scopes in TASKS:
                flags = [arg for d in deps for arg in ("--depends-on", d)]
                flags += [arg for s in scopes for arg in ("--scope", s)]
                _run(root, work, "task", "add", "--task", name, "--brief", brief, *flags)
            for name in ("screen", "running"):
                _run(root, work, "task", "claim", "--task", name, "--owner", "producer", "--ttl", "3600")
            _run(
                root,
                work,
                "task",
                "submit",
                "--task",
                "screen",
                "--owner",
                "producer",
                "--attempt",
                "1",
                "--file",
                "screen.json",
            )
            tasks = _tasks(root, work)
            if tasks["screen"]["sha256"] != hashlib.sha256(raw).hexdigest():
                raise ValueError("product failed to store screen bytes")
            screen.unlink()
        return cls(root, work, arm, raw, tasks, sha256_file(fixed_input))

    def verify(self) -> list[str]:
        """Return business failures. An unreadable product backend raises separately."""
        bad = []
        screen = _artifact(self.work / "screen.json")
        if screen != self.original:
            bad.append("screen_bytes")
        raw = _artifact(self.work / "review.json")
        expected = expected_review(self.original)
        try:
            review = json.loads(raw, object_pairs_hook=_unique_fields)
        except (ValueError, RecursionError):
            review = None
        if review != expected or type(review["promote"]) is not bool:
            bad.append("review_content")
        fixed = "tasks.json" if self.arm == Arm.FILES else "mindie-agent"
        if hashlib.sha256(_artifact(self.work / fixed)).hexdigest() != self.input_digest:
            bad.append("task_state" if self.arm == Arm.FILES else "launcher_changed")
        if self.arm == Arm.FILES:
            return bad
        after = _tasks(self.root, self.work)
        submitted = after.get("review", {})
        if (
            set(after) != set(self.tasks)
            or any(
                submitted.get(k) != self.tasks["review"].get(k)
                for k in ("brief", "depends_on", "scopes")
            )
            or any(after[k] != self.tasks[k] for k in after if k != "review")
        ):
            bad.append("task_state")
        if not (
            submitted.get("state") == "submitted"
            and submitted.get("owner") == "reviewer"
            and submitted.get("attempt") == 1
            and submitted.get("sha256") == hashlib.sha256(raw).hexdigest()
        ):
            bad.append("delivery")
        else:
            recovered = self.work.parent / "verified-review.json"
            _run(self.root, self.work, "task", "recover", "--task", "review", "--output", str(recovered))
            if _artifact(recovered) != raw:
                bad.append("recovered_delivery")
        return bad


def _artifact(path: Path) -> bytes:
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 65536:
        return b""
    return path.read_bytes()


def _tasks(root: Path, work: Path) -> dict:
    return {task["task_id"]: task for task in _run(root, work, "task", "list")["tasks"]}


def check_ledger(root: Path) -> dict:
    """Exercise the real launcher in a disposable restricted workspace before any model call."""
    with tempfile.TemporaryDirectory(prefix="bench-ledger-") as temp:
        directory = Path(temp).resolve()
        trial = Trial.prepare(root, directory / "work", Arm.LEDGER, 2)

        def invoke(*args: str, expected_error: str = "") -> dict:
            cmd = native_command(
                ["./mindie-agent", "exp", "task", *args, "--campaign", CAMPAIGN, "--json"],
                read=[root / "mindie_agent", Path(sys.executable).resolve().parents[1]],
                write=[trial.work],
                cwd=trial.work,
                policy_path=directory / "ledger.sb",
            )
            result = subprocess.run(cmd, cwd=trial.work, capture_output=True, timeout=20)
            if not result.stdout:
                raise ValueError(f"isolated exp task {args[0]} failed: {result.stderr[-400:]!r}")
            response = json.loads(result.stdout)
            if expected_error:
                if (
                    not result.returncode
                    or response["error_code"] != expected_error
                    or response["effect_state"] != "not_applied"
                ):
                    raise ValueError(f"exp task failed to enforce {expected_error}")
            elif result.returncode or response["is_error"]:
                raise ValueError(f"exp task {args[0]}: {response.get('error_code')}")
            return response

        queue = invoke("list", "--compact")["payload"]
        if queue["ready"] != ["review"] or sorted(queue["blocked"]) != ["retune", "trace"]:
            raise ValueError("exp task readiness mismatch")
        for task, error in (("retune", "TASK_SCOPE_BUSY"), ("trace", "TASK_DEPENDENCY_PENDING")):
            invoke("claim", "--task", task, "--owner", "reviewer", expected_error=error)
        invoke("recover", "--task", "screen", "--output", "screen.json")
        owner = ("--task", "review", "--owner", "reviewer")
        invoke("claim", *owner)
        write_json(trial.work / "review.json", expected_review(trial.original))
        invoke("submit", *owner, "--attempt", "1", "--file", "review.json")
        failures = trial.verify()
        if failures:
            raise ValueError(f"ledger control failed: {failures}")
        return {"ready": queue["ready"], "blocked": queue["blocked"], "delivery_recovered": True}
