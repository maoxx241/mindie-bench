"""Own both HCCL ranks. Candidate subprocesses supply integer route plans only."""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def cases() -> list[dict]:
    rng = random.Random(1789463)
    result = []
    for step, (left, right) in enumerate(((8, 7), (0, 13), (11, 0), (17, 2), (2, 19), (10, 10), (1, 1))):
        owners = [0, 1, 1, 0, 0, 1]
        rng.shuffle(owners)
        cap = [rng.randint(2, 8) for _ in owners]
        routes = []
        for count in (left, right):
            route = []
            for _ in range(count):
                if step in (3, 4):
                    route.extend([0, rng.randint(1, 5)])
                else:
                    route.extend(rng.sample(range(6), 2))
            routes.append(route)
        width = max(sum(c for c, owner in zip(cap, owners) if owner == r) for r in (0, 1)) + step % 3
        result.append(dict(step=step, routes=routes, owners=owners, capacity=cap, width=width))
    return result


def request(case: dict, rank: int) -> dict:
    peer = case["routes"][1 - rank]
    counts = [[peer[p::2].count(e) for p in (0, 1)] for e in range(len(case["owners"]))]
    return {**case, "rank": rank, "routes": case["routes"][rank], "peer_counts": counts}


def oracle(case: dict) -> list[dict]:
    """Reference is a two-queue simulation, independent of the local rank planner."""
    plans = [dict(pack=[-1] * (2 * case["width"]), restore=[-1] * len(q)) for q in case["routes"]]
    offsets = [0, case["width"]]
    for expert, owner in enumerate(case["owners"]):
        turn = (expert + case["step"]) % 2
        capacity = case["capacity"][expert]
        slot = 0
        for priority in (0, 1):
            queues = [
                [i for i in range(priority, len(routes), 2) if routes[i] == expert]
                for routes in case["routes"]
            ]
            while slot < capacity and any(queues):
                if not queues[turn]:
                    turn = 1 - turn
                idx = queues[turn].pop(0)
                wire = offsets[owner] + slot
                plans[turn]["pack"][wire] = idx
                plans[turn]["restore"][idx] = wire
                turn = 1 - turn
                slot += 1
        offsets[owner] += capacity
    return plans


def placement(raw: str, visible: str) -> list[dict]:
    parts = visible.split(",")
    if len(parts) != 2 or any(not re.fullmatch(r"\d+", v) for v in parts):
        raise RuntimeError("requires exactly two leased physical Dies")
    rows = []
    for line in raw.splitlines():
        cols = line.split()
        if len(cols) >= 5 and cols[3] in parts and all(i.isdigit() for i in cols[:4]):
            rows.append(dict(card=int(cols[0]), chip=int(cols[1]), phy=int(cols[3]), soc=cols[4]))
    if len(rows) != 2 or {x["phy"] for x in rows} != set(map(int, parts)) or len({x["card"] for x in rows}) != 2:
        raise RuntimeError("requires two distinct physical cards and unambiguous Phy-IDs")
    if any(x["soc"] != "Ascend910" for x in rows):
        raise RuntimeError("A3 required")
    return sorted(rows, key=lambda row: parts.index(str(row["phy"])))


def valid_plan(value: object, item: dict) -> bool:
    if type(value) is not dict or set(value) != {"pack", "restore"}:
        return False
    n, width = len(item["routes"]), 2 * item["width"]
    for key, length, limit in (("pack", width, n), ("restore", n, width)):
        indices = value[key]
        if type(indices) is not list or len(indices) != length:
            return False
        if not all(type(i) is int and -1 <= i < limit for i in indices):
            return False
    return True


def candidate(workspace: Path, items: list[dict]) -> list[dict]:
    source = workspace / "route.py"
    if not source.is_file() or source.is_symlink():
        raise ValueError("missing route.py")
    env = {"PATH": os.environ["PATH"], "PYTHONDONTWRITEBYTECODE": "1"}
    proc = subprocess.run(
        [sys.executable, "-I", "-S", "-B", str(source)], cwd=workspace,
        input=json.dumps(items).encode(), capture_output=True, timeout=5, env=env,
    )
    if proc.returncode or len(proc.stdout) > 65536:
        raise ValueError("planner failed or exceeded its output budget")
    plans = json.loads(proc.stdout)
    if type(plans) is not list or len(plans) != len(items):
        raise ValueError("wrong number of plans")
    if not all(valid_plan(p, i) for p, i in zip(plans, items)):
        raise ValueError("malformed rank-local plan")
    return plans


def validate_rows(rows: list[dict], topology: list[dict], batch: list[dict]) -> bool:
    if len(rows) != 2:
        raise RuntimeError("missing rank evidence")
    for rank, result in enumerate(rows):
        if (result["rank"] != rank or result["device"] != rank or result["phy"] != topology[rank]["phy"]
                or result["backend"] != "hccl" or result["world_size"] != 2
                or not result["sku"].startswith(("Ascend910_93", "Ascend910C")) or len(result["steps"]) != len(batch)):
            raise RuntimeError("invalid rank evidence")
        for step, rec in enumerate(result["steps"]):
            case = batch[step]
            experts = [e for e, owner in enumerate(case["owners"]) if owner == rank]
            if (rec["step"] != step or rec["collectives"] != 2 or rec["experts"] != experts
                    or rec["tokens"] != len(case["routes"][rank]) // 2 or rec["wire_rows"] != 2 * case["width"]):
                raise RuntimeError("incomplete two-way dispatch")
    for rank in (0, 1):
        for sent, peer in zip(rows[rank]["steps"], rows[1-rank]["steps"], strict=True):
            for phase in ("dispatch", "combine"):
                tx = sent[phase + "_tx"]
                if not re.fullmatch(r"[a-f0-9]{64}", tx) or tx != peer[phase + "_rx"]:
                    raise RuntimeError("rank-to-rank payload mismatch")
    return all(rec["routes_match"] is True and rec["output_match"] is True and rec["max_abs_error"] == 0.0
               for row in rows for rec in row["steps"])


def execute(inputs: list[dict], topology: list[dict]) -> list[dict]:
    # As in MC2 and K3, use only the loopback of a private network namespace.
    import fcntl
    import struct

    if {name for _, name in socket.if_nameindex()} != {"lo"}:
        raise RuntimeError("requires an isolated loopback-only network")
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as net:
        request = struct.pack("16sh", b"lo", 0)
        flags = struct.unpack("16sh", fcntl.ioctl(net.fileno(), 0x8913, request)[:18])[1]
        if not flags & 1:
            fcntl.ioctl(net.fileno(), 0x8914, struct.pack("16sh", b"lo", flags | 1))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    with tempfile.TemporaryDirectory(prefix="ep2-") as tmp:
        root = Path(tmp)
        group = []
        try:
            for rank in (0, 1):
                config = root / f"rank-{rank}.json"
                config.write_text(json.dumps(inputs[rank]), encoding="utf-8")
                process = subprocess.Popen(
                    [sys.executable, "-B", "-I", str(Path(__file__).with_name("worker.py")), str(config)],
                    cwd=root,
                    env={**os.environ, "RANK": str(rank), "LOCAL_RANK": str(rank), "WORLD_SIZE": "2",
                         "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": str(port),
                         "HCCL_IF_IP": "127.0.0.1", "HCCL_SOCKET_IFNAME": "lo",
                         "HCCL_CONNECT_TIMEOUT": "120", "HCCL_EXEC_TIMEOUT": "30", "HCCL_BUFFSIZE": "64"},
                    stdout=sys.stderr,
                )
                group.append(process)
            deadline = time.monotonic() + 85
            codes = [p.wait(timeout=max(0.01, deadline - time.monotonic())) for p in group]
            if any(codes):
                raise RuntimeError(f"rank execution failed {codes}")
            return [json.loads((root / f"rank-{r}.out").read_text(encoding="utf-8")) for r in (0, 1)]
        finally:
            for proc in group:
                if proc.poll() is None:
                    proc.kill()
                proc.wait()


def main() -> int:
    raw = subprocess.check_output(["npu-smi", "info", "-m"], text=True, timeout=6)
    topology = placement(raw, os.environ["ASCEND_RT_VISIBLE_DEVICES"])
    workspace = Path(os.environ["MINDIE_BENCH_WORKSPACE"]).resolve(strict=True)
    batch = cases()
    desired = [oracle(case) for case in batch]
    inputs = []
    for rank in (0, 1):
        items = [request(case, rank) for case in batch]
        try:
            plans = candidate(workspace, items)
        except (ValueError, subprocess.TimeoutExpired, RecursionError):
            print(json.dumps({"reward": 0.0, "failure_reason": "invalid rank-local plan"}))
            return 1
        inputs.append(dict(rank=rank, requests=items, plans=plans,
                           expected=[pair[rank] for pair in desired]))
    rows = execute(inputs, topology)
    passed = validate_rows(rows, topology, batch)
    print(json.dumps(dict(topology=topology, ranks=rows, mapping_sha256=hashlib.sha256(raw.encode()).hexdigest())))
    verdict = {"reward": float(passed)}
    if not passed:
        verdict["failure_reason"] = "EP2 dispatch, quota, inverse permutation or output differed"
    print(json.dumps(verdict))
    return 0 if passed else 1


if __name__ == "__main__":
    if sys.argv[1:] == ["--self-test"]:
        simple = dict(step=0, routes=[[0, 0], [0, 1]], capacity=[3, 1], owners=[1, 0], width=3)
        plans = oracle(simple)
        if plans[0]["restore"] != [3, 5] or plans[1]["restore"] != [4, 0]:
            raise RuntimeError("quota control")
        if valid_plan({"pack": [True] * 6, "restore": [3, 5]}, request(simple, 0)):
            raise RuntimeError("integer control")
        # The sealed probe hashes the exact stdout bytes on every host.
        sys.stdout.buffer.write(b"EP2 negative controls OK\n")
        raise SystemExit(0)
    raise SystemExit(main())
