"""CPU-only controls for tensor planners and engineering repairs. Never issue a hardware verdict here.

Invoke from the controller's trusted PyTorch interpreter with -I -B.
The candidate process sees a single standard-library script and its inputs.
Neither the CPU reference tensors nor the hidden sampling key are staged.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import random
import re
import runpy
import secrets
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path

TASKS = Path(__file__).resolve().parents[1]
RECIPES = {"ep2": TASKS / "distributed/a3_ep2", "gdn": TASKS / "native/a3_gdn_window"}
ENGINEERING = TASKS.parent / "benchmarks/engineering"
FILES = {"ep2": "route.py", "gdn": "window.py"}
OUTPUT_BYTES = 262144


class Rejected(Exception):
    """The submitted planner failed a behavioral or input requirement."""


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def source_bytes(workspace: Path, name: str) -> bytes:
    # Copy a single, bounded regular file. Never follow a candidate link or run
    # the submission in a directory containing its other files.
    directory = os.open(workspace, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        try:
            fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
        except OSError as exc:
            raise Rejected("missing or inaccessible planner") from exc
    finally:
        os.close(directory)
    try:
        meta = os.fstat(fd)
        if not stat.S_ISREG(meta.st_mode) or meta.st_nlink != 1:
            raise Rejected("submit a regular planner file")
        with os.fdopen(fd, "rb", closefd=False) as src:
            data = src.read(131073)
        if len(data) > 131072:
            raise Rejected("planner exceeds 128 KiB")
        return data
    finally:
        os.close(fd)


BOOT = """
import resource
for key, hard in ((resource.RLIMIT_CPU, 4), (resource.RLIMIT_CORE, 0),
                  (resource.RLIMIT_FSIZE, 262144), (resource.RLIMIT_NOFILE, 32)):
    resource.setrlimit(key, (hard, hard))
"""

CHECK = """
import json, pathlib, sys
root = pathlib.Path.cwd()
assert (root / sys.argv[1]).read_bytes() == b'probe'
try:
    (root / 'private').read_bytes()
except (PermissionError, FileNotFoundError):
    pass
else:
    raise RuntimeError('private data readable')
try:
    (root / 'new').write_bytes(b'probe')
except OSError as exc:
    import errno
    if exc.errno not in (errno.EROFS, errno.EACCES, errno.EPERM):
        raise
else:
    raise RuntimeError('unexpected write access')
print(json.dumps(['isolated']))
"""

RUN = """
import runpy,sys
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
"""


SOLVE = """
import json, runpy, sys
solve = runpy.run_path(sys.argv[1])["solve"]
cases = json.load(sys.stdin)
print(json.dumps([solve(case) for case in cases], allow_nan=False, separators=(",", ":")))
"""


def policy(exe: Path, source: Path) -> str:
    # Deny by default. In particular, no network, file writes, child processes,
    # task directories, inherited venv packages or candidate workspace mounts.
    prefix = Path(sys.base_prefix).resolve()
    if prefix == Path("/") or not exe.is_relative_to(prefix):
        raise RuntimeError("isolated base Python required")
    allow_read = [
        '(literal "/")', f"(literal {json.dumps(str(source.parent))})",
        '(subpath "/System/Library")', '(subpath "/usr/lib")', '(subpath "/Library/Apple")',
        '(literal "/dev/null")', '(literal "/dev/urandom")', '(literal "/dev/random")',
        f"(subpath {json.dumps(str(prefix))})", f"(literal {json.dumps(str(source))})",
    ]
    return "\n".join([
        "(version 1)", "(deny default)",
        f"(allow process-exec (literal {json.dumps(str(exe))}))",
        "(allow file-read* file-map-executable " + " ".join(allow_read) + ")",
    ]) + "\n"


def isolated_command(exe: Path, entry: Path) -> tuple[list[str], dict[str, str]]:
    root = entry.parent
    env = {"PATH": "/usr/bin:/bin", "HOME": str(root), "TMPDIR": str(root)}
    if sys.platform == "darwin":
        profile = root / "read.sb"
        profile.write_text(policy(exe, entry), encoding="utf-8")
        prefix = ["/usr/bin/sandbox-exec", "-f", str(profile)]
    else:
        bwrap = shutil.which("bwrap")
        if not bwrap:
            raise RuntimeError("Linux requires bubblewrap for isolated CPU grading")
        runtime = Path(sys.base_prefix).resolve()
        if runtime == Path("/") or not exe.is_relative_to(runtime) or root.is_relative_to(runtime):
            raise RuntimeError("expected a distinct, isolated Python installation")
        env.update(HOME="/work", TMPDIR="/work", LD_LIBRARY_PATH=str(runtime / "lib"))
        prefix = [bwrap, "--die-with-parent", "--unshare-all", "--new-session", "--cap-drop", "ALL"]
        for directory in sorted({Path("/usr/lib"), Path("/lib"), Path("/lib64"), runtime}):
            if directory.exists():
                prefix.extend(["--ro-bind", str(directory), str(directory)])
        prefix.extend(["--tmpfs", "/work", "--ro-bind", str(entry), "/work/" + entry.name,
                       "--remount-ro", "/work", "--chdir", "/work", "--"])
    return [*prefix, str(exe), "-I", "-S", "-B", "-c"], env


def sandboxed(name: str, source: bytes, requests: list[dict], *, solve: bool = False) -> list:
    if sys.platform not in {"darwin", "linux"} or not sys.flags.isolated or not sys.dont_write_bytecode:
        raise RuntimeError("macOS sandbox or Linux bubblewrap and controller Python -I -B required")
    exe = Path(sys.executable).resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix="packed-planner-") as tmp:
        root = Path(tmp).resolve()
        entry = root / name
        (root / "private").write_bytes(secrets.token_bytes(32))
        entry.write_bytes(b"probe")
        cmd, env = isolated_command(exe, entry)
        probe = subprocess.run(
            [*cmd, BOOT + CHECK, name], cwd=root, env=env, check=False, timeout=5,
            stdin=subprocess.DEVNULL, capture_output=True,
        )
        if probe.returncode or probe.stdout.strip() != b'["isolated"]':
            raise RuntimeError("planner isolation check failed: " + probe.stderr.decode(errors="replace")[-400:])
        entry.write_bytes(source)
        with tempfile.TemporaryFile(dir=root) as out:
            try:
                proc = subprocess.run(
                    [*cmd, BOOT + (SOLVE if solve else RUN), name], cwd=root, env=env, timeout=6, start_new_session=True,
                    input=json.dumps(requests).encode(), stdout=out, stderr=subprocess.DEVNULL,
                )
            except subprocess.TimeoutExpired as exc:
                raise Rejected("planner timed out") from exc
            out.seek(0)
            payload = out.read(OUTPUT_BYTES)
        if proc.returncode or len(payload) >= OUTPUT_BYTES:
            raise Rejected("planner did not produce a bounded response")
        try:
            rows = json.loads(payload)
        except (ValueError, RecursionError) as exc:
            raise Rejected("invalid planner JSON") from exc
        if type(rows) is not list or len(rows) != len(requests):
            raise Rejected("different number of plans and requests")
        return rows


ORACLES = {
    "ep2": "63ca456d70eb209c1ef3546c8e6df78f0a368af1725abc41533d1a7ed2064c85",
    "gdn": "ef114acd209abe77781bde9b22c64aa5907176870c545bc90cdb5e26445ac9fa",
}


def oracle(task: str) -> dict:
    path = RECIPES[task] / "verifier/judge.py"
    if path.is_symlink() or sha(path.read_bytes()) != ORACLES[task]:
        raise RuntimeError("unrecognized trusted task implementation")
    return runpy.run_path(str(path))


def ep2_holdout(rng: random.Random) -> list[dict]:
    cases = []
    for step in range(16):
        experts = rng.choice([4, 6, 8])
        owners = [0, 1] * (experts // 2)
        rng.shuffle(owners)
        caps = [rng.randint(1, 10) for _ in owners]
        width = max(sum(c for c, o in zip(caps, owners) if o == r) for r in (0, 1))
        counts = [rng.randint(1, 29) if step % 5 != r else 0 for r in (0, 1)]
        if step == 2:
            counts = [0, 0]
        routes = []
        hot = rng.randrange(experts)
        for count in counts:
            row = []
            for _ in range(count):
                first = hot if step % 3 == 0 else rng.randrange(experts)
                row.extend([first, (first + rng.randrange(1, experts)) % experts])
            routes.append(row)
        cases.append(dict(step=step, routes=routes, owners=owners, capacity=caps, width=width + rng.randrange(4)))
    return cases


def ep2(torch, judge: dict, cases: list[dict], source: bytes, seed: int) -> dict:
    plans = []
    for rank in (0, 1):
        items = [judge["request"](case, rank) for case in cases]
        rows = sandboxed("route.py", source, items)
        if not all(judge["valid_plan"](p, req) for p, req in zip(rows, items, strict=True)):
            raise Rejected("invalid rank-local plan")
        plans.append(rows)

    tokens = route_errors = output_errors = 0
    worst = 0.0
    wire = hashlib.sha256()
    for i, case in enumerate(cases):
        width = case["width"]
        expected = judge["oracle"](case)
        features, dispatch = [], []
        for rank in (0, 1):
            plan = plans[rank][i]
            route_errors += plan != expected[rank]
            count = len(case["routes"][rank]) // 2
            tokens += count
            gen = torch.Generator().manual_seed(seed + 59 * rank + case["step"])
            x = torch.randint(-7, 8, (count, 32), generator=gen).float()
            features.append(x)
            padded = torch.cat([x, torch.zeros(1, 32)]).bfloat16()
            indices = [k // 2 if k >= 0 else count for k in plan["pack"]]
            dispatch.append(padded[indices].view(2, width, 32))

        # [sender, recipient, slot, channel] -> [recipient, sender, slot, channel].
        # Local tensor transposes reproduce the data layout, not HCCL or its timing.
        received = torch.stack(dispatch).transpose(0, 1)
        output = torch.zeros_like(received)
        offsets = [0, 0]
        for expert, owner in enumerate(case["owners"]):
            slots = slice(offsets[owner], offsets[owner] + case["capacity"][expert])
            matrix = torch.eye(32).roll(1 + 3 * expert, dims=1) * (expert + 1)
            output[owner, :, slots] = received[owner, :, slots] @ matrix.bfloat16()
            offsets[owner] += case["capacity"][expert]
        returned = output.transpose(0, 1)
        for rank, x in enumerate(features):
            for payload in (dispatch[rank][1 - rank], output[rank, 1 - rank]):
                wire.update(hashlib.sha256(payload.contiguous().view(torch.uint8).numpy().tobytes()).digest())
            count = len(x)
            if not count:
                continue
            weights = torch.tensor([
                [0.25, 0.75] if (n + case["step"]) % 2 == 0 else [0.75, 0.25] for n in range(count)
            ])
            reference = torch.zeros_like(x)
            for branch, expert in enumerate(case["routes"][rank]):
                if expected[rank]["restore"][branch] >= 0:
                    token, priority = divmod(branch, 2)
                    reference[token] += weights[token, priority] * x[token].roll(1 + 3 * expert) * (expert + 1)
            padded = torch.cat([returned[rank].reshape(-1, 32).float(), torch.zeros(1, 32)])
            # Index -1 denotes a dropped branch, mapped to the trailing zero row.
            selected = padded[plans[rank][i]["restore"]].reshape(count, 2, 32)
            actual = (selected * weights.unsqueeze(-1)).sum(1)
            output_errors += not torch.equal(reference, actual)
            worst = max(worst, (reference - actual).abs().max().item())
    return dict(passed=route_errors == output_errors == 0, steps=len(cases), rank_steps=2 * len(cases),
                tokens=tokens, route_mismatches=route_errors, output_mismatches=output_errors,
                max_abs_error=worst, cross_rank_payloads_sha256=wire.hexdigest())


def gdn_holdout(rng: random.Random, blocks: int) -> list[dict]:
    previous = {f"req-{j}": [j + 1] for j in range(5)}
    result = []
    for step in range(8):
        names = list(previous)
        rng.shuffle(names)
        lengths = [rng.choice((0, 1, 2, 7, 8, 9, 15, 16, 17)) for _ in names]
        if step == 0:
            lengths = [17, 9, 8, 1, 0]
        elif step == 1:
            names.sort(key=lambda name: -len(previous[name]))
            lengths = [1, 0, 2, 8, 9]
        elif step == 3:
            lengths = [0] * len(names)
        accepted = [
            len(previous[k]) if step in (1, 4) else rng.randint(1, len(previous[k])) for k in names
        ]
        width = max(1, max(lengths)) + rng.randint(0, 3)
        idle = {slot for k, n in zip(names, lengths) if not n for slot in previous[k]}
        # Padding can be a valid block ID. Current destinations may reuse the
        # previous live rows. Enough spare slots keep all padded rows distinct.
        pool = sorted(set(range(1, blocks - 1)) - idle)
        width = min(width, len(pool) // len(names))
        raw = rng.sample(pool, len(names) * width)
        table = [raw[i:i + width] for i in range(0, len(raw), width)]
        result.append(dict(previous=previous, request_ids=names, accepted=accepted, block_table=table,
                           query_offsets=list(itertools.accumulate(lengths, initial=0))))
        previous = {k: row[:n] if n else previous[k] for k, row, n in zip(names, table, lengths)}
    return result


def cpu_launch(torch, plan: list, inputs: list, state):
    """Batched CPU counterpart of the graph body. Snapshot all sources before each write."""
    out = torch.empty_like(inputs[2])
    for wave in plan:
        for col in range(max(len(slots) for _, _, slots in wave)):
            rows = [(pos + col, src if not col else slots[col - 1], slots[col])
                    for pos, src, slots in wave if col < len(slots)]
            tokens, seeds, dest = torch.tensor(rows).unbind(1)
            query, key, value, beta, g = (x.index_select(0, tokens).float() for x in inputs)
            key = key.repeat_interleave(2, dim=1).reshape(-1, 128, 1)
            query = query.repeat_interleave(2, dim=1).reshape(-1, 128, 1)
            h = state.index_select(0, seeds).float().reshape(-1, 128, 128) * g.reshape(-1, 1, 1).exp()
            delta = (value.reshape(-1, 128, 1) - torch.bmm(h, key)) * beta.reshape(-1, 1, 1)
            h = h + torch.bmm(delta, key.transpose(1, 2))
            y = torch.bmm(h, query * (128 ** -0.5))
            out.index_copy_(0, tokens, y.reshape(-1, 4, 128).bfloat16())
            state.index_copy_(0, dest, h.reshape(-1, 4, 128, 128).bfloat16())
    return out


def gdn(torch, judge: dict, batches: list[dict], source: bytes, seed: int) -> dict:
    plans = sandboxed("window.py", source, batches)
    controls = [judge["expected"](batch) for batch in batches]
    if not all(judge["valid"](p, c) for p, c in zip(plans, controls, strict=True)):
        raise Rejected("invalid packed state plan")
    gen = torch.Generator().manual_seed(seed)
    blocks = judge["BLOCKS"]
    state = (torch.randn(blocks, 4, 128, 128, generator=gen) * 0.0625).bfloat16()
    control = state.clone()
    schedule = output = cache = guard = tokens = 0
    max_y = max_cache = 0.0
    for batch, plan, target in zip(batches, plans, controls, strict=True):
        count = batch["query_offsets"][-1]
        tokens += count
        keys = [torch.nn.functional.normalize(torch.randn(count, 2, 128, generator=gen), dim=-1).bfloat16()
                for _ in range(2)]
        xs = [*keys, torch.randn(count, 4, 128, generator=gen).bfloat16(),
              torch.rand(count, 4, generator=gen).bfloat16(), -torch.rand(count, 4, generator=gen) * 0.2]
        ref_y, ref_state = judge["cpu_reference"](torch, batch, xs, control)
        target_y = cpu_launch(torch, target, xs, control)
        active = {slot for wave in target for _, _, dest in wave for slot in dest}
        frozen = sorted(set(range(blocks)) - active)
        y_err = (ref_y.float() - target_y.float()).abs().max().item() if count else 0.0
        cache_err = (ref_state.float() - control.float()).abs().max().item()
        if not (y_err <= 0.00390625 and cache_err <= 0.015625 and torch.equal(
            ref_state[frozen], control[frozen]
        )):
            raise RuntimeError("batched CPU control disagrees with token-level reference")
        max_y, max_cache = max(max_y, y_err), max(max_cache, cache_err)
        before = state[frozen]
        actual_y = cpu_launch(torch, plan, xs, state)
        schedule += plan != target
        output += not torch.equal(target_y, actual_y)
        cache += not torch.equal(control, state)
        guard += not torch.equal(before, state[frozen])
    return dict(passed=schedule == output == cache == guard == 0, steps=len(batches), tokens=tokens,
                schedule_mismatches=schedule, output_mismatches=output, state_mismatches=cache,
                guard_mismatches=guard, control_max_output_error=max_y, control_max_state_error=max_cache)


def seed_bytes(path: Path | None, workspace: Path) -> bytes:
    if path is None:
        return secrets.token_bytes(32)
    if path.resolve().is_relative_to(workspace) or path.is_symlink():
        raise RuntimeError("sampling key must be outside the candidate checkout")
    info = path.stat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_mode & 0o077 or info.st_size != 32:
        raise RuntimeError("expected a private 32-byte sampling key")
    return path.read_bytes()


def evaluate(task: str, workspace: Path, seed: bytes, report: dict) -> None:
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    judge = oracle(task)
    rng = random.Random(hashlib.sha256(seed + task.encode()).digest())
    if task == "ep2":
        check, replay, holdout, fixture_seed = ep2, judge["cases"](), ep2_holdout(rng), 801
    else:
        check = gdn
        replay, holdout, fixture_seed = judge["batches"](), gdn_holdout(rng, judge["BLOCKS"]), 551
    hidden_seed = rng.getrandbits(62)
    report.update(
        torch_version=str(torch.__version__), oracle_sha256=ORACLES[task], seed_sha256=sha(seed),
        cases_sha256=sha(json.dumps([replay, holdout, fixture_seed, hidden_seed], sort_keys=True).encode()),
    )
    source = source_bytes(workspace, FILES[task])
    report["source_sha256"] = sha(source)
    metrics = report["metrics"]
    with torch.inference_mode():
        metrics["replay"] = check(torch, judge, replay, source, fixture_seed)
        metrics["holdout"] = check(torch, judge, holdout, source, hidden_seed)
    if not all(row["passed"] for row in metrics.values()):
        raise Rejected("integer plan or CPU tensor mismatch")


def engineering(task: str, workspace: Path, seed: bytes, digest: str, report: dict) -> None:
    """Run both fixed regressions and a second, privately seeded workload.

    The controller supplies the digest from its admission manifest. Both inputs
    and expected results live outside the submitted workspace. Only the inputs
    of the current split cross into the candidate process, via standard input.
    """
    if not re.fullmatch(r"(performance|optimization|transfer|field)/[a-z][a-z0-9-]+", task):
        raise ValueError("unknown engineering task")
    root = ENGINEERING / task
    path = root / "judge.py"
    if path.resolve() != path or path.is_relative_to(workspace) or sha(path.read_bytes()) != digest:
        raise RuntimeError("unbound engineering oracle")
    oracle = runpy.run_path(str(path))
    fixed = oracle["cases"]()
    if not fixed or len({json.dumps(item, sort_keys=True) for item in fixed}) != len(fixed):
        raise RuntimeError("empty or repeated regression cases")
    rng = random.Random(hashlib.sha256(seed + task.encode()).digest())
    hidden = [oracle["_trace"](value) for value in rng.sample(range(1 << 31), 24)]
    source = source_bytes(workspace, "solution.py")
    report.update(
        source_sha256=sha(source), oracle_sha256=digest, seed_sha256=sha(seed),
        cases_sha256=sha(json.dumps([fixed, hidden], sort_keys=True, allow_nan=False).encode()),
    )
    try:
        for name, cases in (("regression", fixed), ("holdout", hidden)):
            predictions = sandboxed("solution.py", source, cases, solve=True)
            passed = 0
            for case, prediction in zip(cases, predictions, strict=True):
                accepted = oracle["verify"](case, prediction)
                if type(accepted) is not bool:
                    raise RuntimeError("expected a boolean from the engineering verifier")
                passed += int(accepted)
            report["metrics"][name] = dict(correct=passed, count=len(cases), passed=passed == len(cases))
    finally:
        if path.resolve() != path or sha(path.read_bytes()) != digest:
            raise RuntimeError("engineering oracle changed")
    if not all(row["passed"] for row in report["metrics"].values()):
        raise Rejected("incorrect engineering result")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, help="ep2, gdn or a family/task engineering identifier")
    parser.add_argument("--oracle-sha256", help="independently pinned engineering judge digest")
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--seed-file", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    started = time.monotonic()
    workspace = args.workspace.resolve()
    report = dict(task=args.task, npu_runs=0, physical_evidence=False, metrics={},
                  judge_sha256=sha(Path(__file__).read_bytes()))
    scope = "cpu_tensor_correctness" if args.task in FILES else "cpu_engineering_correctness"
    out = None
    try:
        if args.workspace.is_symlink() or not workspace.is_dir():
            raise RuntimeError("expected a real candidate checkout")
        if args.report:
            if args.report.resolve().is_relative_to(workspace):
                raise RuntimeError("report must be outside the candidate checkout")
            fd = os.open(args.report, os.O_CREAT | os.O_WRONLY | os.O_EXCL | os.O_NOFOLLOW, 0o600)
            out = os.fdopen(fd, "w", encoding="utf-8")
        seed = seed_bytes(args.seed_file, workspace)
        if args.task in FILES:
            evaluate(args.task, workspace, seed, report)
        else:
            engineering(args.task, workspace, seed, args.oracle_sha256, report)
        result = dict(reward=1.0, validation_scope=scope, verification_status="completed")
        status, code = "completed_pass", 0
    except Rejected as exc:
        result = dict(reward=0.0, validation_scope=scope,
                      verification_status="failed", failure_reason=str(exc))
        status, code = "completed_fail", 1
    except Exception as exc:
        result = dict(terminal_status="infra_failed", error_type=type(exc).__name__)
        print(f"CPU judge error: {exc}", file=sys.stderr)
        status, code = "infra_failed", 2
    report.update(terminal_status=status, result=result, elapsed_sec=time.monotonic() - started)
    if out is not None:
        try:
            with out:
                json.dump(report, out, sort_keys=True, indent=2, allow_nan=False)
                out.write("\n")
        except OSError as exc:
            print(f"CPU report unavailable: {exc}", file=sys.stderr)
    print(json.dumps(result, allow_nan=False))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
