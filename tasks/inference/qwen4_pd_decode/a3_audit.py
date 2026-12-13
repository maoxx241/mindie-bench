"""Independently audit the controller's A3 Qwen4 PP2 -> DP2 measurements.

[Role] Verify immutable lease and launch records, reconstruct the four final
runs and all paired blocks, and count only delivered Decode token IDs.
[Invariants] Read only controller-owned paths. Never execute a candidate.
The schedule generator must match the launch-time digest in the private plan.
[Timeouts & Locks] No service or network calls. Read closed measurement files.
[Side-Effect Policy] The optional output is created once, only after verification.

Pass the original runs/<run> directory to --root, a private controller JSON to
--plan and the held-out schedule seed to --seed. The plan binds the host, run,
monotonic budget, both launch configurations, selected third development pass,
both seed digests, script and host digests, physical D card, four ordered labels
and eight capture digests. The result includes two balanced comparisons.
"""

from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import json
import math
import re
import runpy
from collections import Counter
from pathlib import Path

WINDOW = 14_400 * 10**9
MODEL = "Qwen4-35B-A3B"
RELEASE = re.compile(r"^\|\s*npu-smi\s+\S+\s+Version:\s*(\S+)", re.MULTILINE)
LISTEN = re.compile(r"Transfer Engine RPC using P2P handshake, listening on (127\.0\.0\.1:\d+)")
HOLD = re.compile(r"Delaying free of (\d+) blocks for request (\S+)")
RECEIVED = re.compile(
    r"KV cache transfer for requests (\[.*?\]) took ([\d.]+) ms "
    r"\((\d+) ranges, (\d+) bytes\)\. local_ip 127\.0\.0\.1 local_device_id \d+ "
    r"remote_session_id (127\.0\.0\.1:\d+)"
)
PROCESS = re.compile(r"^\|\s*(\d+)\s+(\d+)\s*\|\s*(\d+)\s*\|\s*(\S+)", re.MULTILINE)
COUNTERS = {
    "prompt_tokens_by_source_total", "prompt_tokens_total", "request_success_total",
    "generation_tokens_total", "external_prefix_cache_hits_total",
}


def require(condition: bool, why: str) -> None:
    if not condition:
        raise ValueError(why)


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def encode(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()


def unique(items: list[tuple[str, object]]) -> dict:
    result = dict(items)
    require(len(result) == len(items), "duplicate object field")
    return result


def decode(raw: str | bytes) -> dict:
    value = json.loads(raw, object_pairs_hook=unique)
    require(isinstance(value, dict), "expected JSON object")
    encode(value)  # Reject non-finite numbers at the evidence boundary.
    return value


def read(path: Path, expected: str | None = None) -> bytes:
    require(path.resolve(strict=True) == path and path.is_file(), f"untrusted file {path.name}")
    raw = path.read_bytes()
    if expected is not None:
        require(sha(raw) == expected, f"digest mismatch for {path.name}")
    return raw


def integer(value: int, minimum: int = 0) -> int:
    require(type(value) is int and value >= minimum, "invalid integer evidence")
    return value


def check_plan(plan: dict, seed: str) -> None:
    require(integer(plan["schema"]) == 1 and plan["host"] in ("codex", "agy", "dsh"), "unknown trial")
    require(re.fullmatch("[0-9a-f]{32}", plan["run"]), "invalid running lease")
    opened, selected, sealed = (integer(plan[k], 1) for k in ("opened_ns", "selected_ns", "sealed_ns"))
    require(opened < selected <= sealed <= opened + WINDOW, "outside continuous four-hour budget")
    cards = plan["leased_physical_cards"]
    require(isinstance(cards, list) and len(cards) == 1, "PP2 -> DP2 requires one physical D card")
    integer(cards[0])
    integer(plan["selected_generation"])
    labels = plan["labels"]
    require(plan["order"] in ("ABBA", "BAAB"), "expected one AB and one BA pair")
    require(isinstance(labels, list) and len(set(labels)) == len(labels) == 4 and
            all(re.fullmatch("[a-z0-9-]{1,72}", k) for k in labels), "invalid final labels")
    require(len(seed) >= 16 and plan["seed_sha256"] == sha(seed.encode()), "wrong final split")
    expected = {f"audit-{label}-{side}.json" for label in labels for side in ("before", "after")}
    require(expected == set(plan["capture_sha256"]), "missing or unexpected capture")
    for digest in [plan["host_sha256"], plan["script_sha256"], plan["dev_seed_sha256"],
                   *plan["capture_sha256"].values()]:
        require(re.fullmatch("[0-9a-f]{64}", digest), "invalid digest")


def option(args: list[str], flag: str) -> str:
    require(args.count(flag) == 1, f"missing or ambiguous launch option {flag}")
    return args[args.index(flag) + 1]


def check_launch(record: dict, role: str, devices: list[int]) -> None:
    args, env = record["args"], record["env"]
    is_p = role == "p"
    require(record["role"] == role and args[3:6] == ["vllm", "serve", "/model"], "wrong model launch")
    require(env["ASCEND_VISIBLE_DEVICES"] == ",".join(map(str, devices)), "different NPU lease")
    require(env["ASCEND_RT_VISIBLE_DEVICES"] == ("0,1" if is_p else "2,3"), "P/D placement changed")
    for flag, value in (
        ("--tensor-parallel-size", "1"), ("--pipeline-parallel-size", "2" if is_p else "1"),
        ("--data-parallel-size", "1" if is_p else "2"), ("--host", "127.0.0.1"),
        ("--served-model-name", MODEL), ("--dtype", "bfloat16"), ("--quantization", "ascend"),
    ):
        require(option(args, flag) == value, f"unexpected {flag}")
    config = decode(option(args, "--kv-transfer-config"))
    require(config["kv_connector"] == "MooncakeConnectorV2" and
            config["kv_role"] == ("kv_producer" if is_p else "kv_consumer"), "invalid P/D connector")


def fixed_decode(record: dict, config: dict) -> bytes:
    """Return the invariant command after extracting exactly the permitted six knobs."""
    rec = copy.deepcopy(record)
    args, env = rec["args"], rec["env"]

    def take(flag: str) -> str:
        value = option(args, flag)
        args[args.index(flag) + 1] = "<parameter>"
        return value

    capture = decode(take("--compilation-config"))
    extra = decode(take("--additional-config"))
    parameters = {
        "max_num_seqs": int(take("--max-num-seqs")),
        "max_num_batched_tokens": int(take("--max-num-batched-tokens")),
        "gpu_memory_utilization": float(take("--gpu-memory-utilization")),
        "capture_sizes": capture.pop("decode_cudagraph_capture_request_sizes"),
        "multistream_overlap_shared_expert": extra.pop("multistream_overlap_shared_expert"),
        "hccl_buffsize": int(env.pop("HCCL_BUFFSIZE")),
    }
    require(int(env.pop("HCCL_BUFFSIZE_EP")) == parameters["hccl_buffsize"], "inconsistent EP buffer")
    require(capture["cudagraph_mode"] == "FULL_DECODE_ONLY" and "--no-enable-prefix-caching" in args,
            "changed Decode graph or cache mode")
    require(encode(parameters) == encode(config), "submitted and launched configuration differ")
    return encode([rec, capture, extra])


def check_processes(data: dict, cards: list[int]) -> list[tuple[int, int, int, str]]:
    rows = []
    for field in ("host_smi", "container_smi"):
        smi = data[field]
        healthy = re.findall(r"^\|\s*(\d+)\s+Ascend910\s*\|\s*(\S+)", smi, re.MULTILINE)
        require(sorted(healthy) == sorted((str(k), "OK") for k in cards for _ in range(2)),
                "missing or unhealthy device")
        rows.append(sorted((int(c), int(d), integer(data["processes"][pid], 1) if field == "host_smi"
                            else int(pid), name) for c, d, pid, name in PROCESS.findall(smi)))
    require(rows[0] == rows[1] and rows[0], "host and container processes differ")
    require(len(set(data["processes"].values())) == len(data["processes"]) and
            {r[2] for r in rows[0]} == set(data["processes"].values()), "incomplete process mapping")
    workers = Counter()
    for card, chip, pid, name in rows[0]:
        require(card in cards and chip in (0, 1), "process outside lease")
        role = "p" if card == cards[0] else "d"
        if name == ("VLLMWorker_PP" if role == "p" else "VLLMWorker_DP"):
            workers[(card, chip)] += 1
        elif name == "vllm":
            require(pid == data["status"]["roles"][role]["pid"], "wrong service owner")
        else:
            require(name == "VLLMAPIServer", "unexpected worker")
    require(workers == Counter((card, chip) for card in cards for chip in (0, 1)), "incomplete worker set")
    return rows[0]


def check_status(status: dict, run: str, generation: int, config: dict) -> dict:
    require(status["run"] == run and integer(status["generation"]) == generation and status["ready"] is True,
            "service unavailable or generation changed")
    require(encode(status["config"]) == encode(config), "service configuration differs")
    for role in ("p", "d", "proxy"):
        record = status["roles"][role]
        integer(record["pid"], 1)
        require(record["ready"] is True and record["exit"] is None, "inactive service role")
        index = generation if role == "d" else 0
        require(record["log"] == f"/bench/runs/{run}/{role}-{index:04d}.log", "unrelated service log")
    return {k: status[k] for k in ("run", "generation", "config", "roles", "request_id")}


def check_capture(data: dict, host: dict, d_card: int) -> dict:
    mapping = host["admitted"]["mapping"]
    require(mapping == host["initial"]["mapping"] and len(mapping) == 4, "unconfirmed allocation")
    devices = [int(row[3]) for row in mapping]
    cards = [int(mapping[0][0]), d_card]
    require(len(set(cards)) == 2 and
            devices == [2 * card + chip for card in cards for chip in (0, 1)], "wrong physical card")
    require(mapping == [[str(dev // 2), str(dev % 2), str(dev), str(dev), "Ascend910"]
                        for dev in devices], "wrong host die mapping")
    require(encode(data["devices"]) == encode(devices), "different container lease")
    actual = [s.split()[:5] for s in data["mapping"].splitlines() if s.split()[-1:] == ["Ascend910"]]
    require(actual == [[str(dev // 2), str(dev % 2), str(i), str(dev), "Ascend910"]
                       for i, dev in enumerate(devices)], "wrong die mapping")
    locks = data["leases"]
    require(set(locks) == set(map(str, devices)), "incomplete lease coverage")
    holders = [{integer(row[scope], 1) for row in locks.values()} for scope in ("host", "container")]
    require(all(len(s) == 1 for s in holders) and holders[0] != holders[1], "ambiguous lease holder")
    require(data["network"] == "none" and data["image"] == host["image"] and
            data["layers_sha256"] == host["rootfs_sha256"] and data["weights_sha256"] == host["weights_sha256"],
            "runtime provenance changed")
    mounted, = data["model_mount"]
    require(mounted["Destination"] == "/model" and mounted["RW"] is False and
            mounted["Source"] + ":/model:ro" in host["command"], "unverified model mount")
    for flag, field in (("--cpuset-cpus", "cpus"), ("--cpuset-mems", "mems")):
        require(option(host["command"], flag) == data[field], "host CPU or memory placement changed")
    version, build = data["installed"]
    require(version.startswith("Version=") and build.startswith("Innerversion=") and
            all(item.partition("=")[2] for item in data["installed"]) and
            data["installed"] == data["container_installed"], "different driver installations")
    for raw in (data["host_smi"], data["container_smi"], host["admitted"]["driver"]):
        require(RELEASE.findall(raw) == [version.partition("=")[2]], "running driver differs")
    require(set(data["firmware"]) == {f"{c}:{d}" for c in cards for d in (0, 1)} and
            all(re.fullmatch(r"Firmware Version\s*:\s*\d+(?:\.\d+)+", x) for x in data["firmware"].values()),
            "missing board firmware")
    processes = check_processes(data, cards)
    fixed = {k: data[k] for k in ("boot_id", "container", "leases", "installed", "firmware")}
    fixed["producer_workers"] = [row for row in processes if row[0] == cards[0]]
    fixed["producer"] = data["status"]["roles"]["p"]
    return fixed


def samples(raw: str) -> dict:
    result = {}
    for line in raw.splitlines():
        if not line.startswith("vllm:") or line[5:].split("{")[0] not in COUNTERS:
            continue
        key, value = line.rsplit(None, 1)
        labels = unique(re.findall(r'(\w+)="([^"]+)"', key))
        require(labels["model_name"] == MODEL, "unassigned workload")
        name = key[5:].split("{")[0]
        extra = labels.get("source", labels.get("finished_reason", ""))
        identity = (int(labels["engine"]), name, extra)
        number = float(value)
        require(identity not in result and number >= 0 and number.is_integer(), "ambiguous metric")
        result[identity] = int(number)
    return result


def deltas(before: str, after: str, engines: int) -> dict:
    start, end = samples(before), samples(after)
    require(start.keys() == end.keys(), "changed metric identities")
    require({k[0] for k in start} == set(range(engines)), "missing engine")
    out = Counter()
    for (engine, name, tag), initial in start.items():
        current = end[engine, name, tag]
        require(current >= initial, "counter reset")
        out[tag if name == "prompt_tokens_by_source_total" else name] += current - initial
        if name == "request_success_total":
            out["finish_" + tag] += current - initial
    return dict(out)


def check_metrics(p: dict, d: dict, rows: list[dict]) -> None:
    count = len(rows)
    tokens = sum(len(row["d"]["choices"][0]["token_ids"]) for row in rows)
    remote = sum(row["p"]["kv_transfer_params"]["remote_num_prompt_tokens"] for row in rows)
    require(p["request_success_total"] == p["finish_length"] == p["generation_tokens_total"] == count and
            p["prompt_tokens_total"] == p["local_compute"] + p["local_cache_hit"] == remote and
            p["external_kv_transfer"] == 0, "producer metrics disagree")
    require(d["prompt_tokens_total"] == remote + count and d["local_cache_hit"] == 0 and
            d["external_prefix_cache_hits_total"] == d["external_kv_transfer"] == remote and
            d["local_compute"] == d["request_success_total"] == count and
            d["generation_tokens_total"] == tokens, "consumer metrics disagree")
    expected = Counter(row["d"]["choices"][0]["finish_reason"] for row in rows)
    require(all(d["finish_" + tag] == value for tag, value in expected.items()), "wrong finish reason")


def transfer_bytes(rows: list[dict], producer: str, consumer: str, preamble: str) -> int:
    """Cross-check both PP peers per request. A batch length is credited once."""
    sources = LISTEN.findall(preamble)
    require(len(set(sources)) == len(sources) == 2, "ambiguous PP peers")
    held = HOLD.findall(producer)
    leases = {rid: int(count) for count, rid in held}
    require(len(leases) == len(held) == len(rows), "duplicate or missing producer lease")
    seen = {}
    for row in rows:
        rid = "chatcmpl-" + row["id"]
        require(rid not in seen, "duplicate client id")
        seen[rid] = set()
        kv = row["p"]["kv_transfer_params"]
        internal = kv["remote_request_id"]
        require(isinstance(kv["remote_block_ids"], list) and all(
            isinstance(group, list) and all(type(block) is int and block >= 0 for block in group)
            for group in kv["remote_block_ids"]), "invalid KV allocation")
        integer(kv["remote_num_prompt_tokens"], 1)
        integer(kv["last_token_id"])
        require(integer(kv["remote_port"], 1) <= 65535, "invalid transfer endpoint")
        require(row["d_start_ns"] - row["start_ns"] < integer(kv["remote_kv_lease_duration"], 1) * 10**9,
                "Decode dispatched outside the producer lease")
        require(re.fullmatch(re.escape(rid) + "-[a-f0-9]{8}", internal) and
                leases.get(internal) == sum(map(len, kv["remote_block_ids"])) > 0,
                "different producer allocation")
        require(kv["remote_engine_id"] in preamble and
                f"listening on tcp://{kv['remote_host']}:{kv['remote_port']}" in preamble,
                "producer endpoint changed")
    total = 0
    attempts = {}
    for raw, ms, ranges, size, peer in RECEIVED.findall(consumer):
        group = ast.literal_eval(raw)
        require(type(group) is list and group and math.isfinite(float(ms)) and int(size) and int(ranges)
                and peer in sources, "unbound transfer")
        for internal in group:
            rid, suffix = internal.rsplit("-", 1)
            require(re.fullmatch("[0-9a-f]{8}", suffix) and rid in seen, "unrelated consumer")
            require(attempts.setdefault(rid, internal) == internal, "mixed consumer attempts")
            require(peer not in seen[rid], "repeated PP transfer")
            seen[rid].add(peer)
        total += int(size)
    require(all(peers == set(sources) for peers in seen.values()), "incomplete transfer")
    return total


def logs(root: Path, generation: int) -> dict[str, bytes]:
    result = {"p": read(root / "p-0000.log"), "d": read(root / f"d-{generation:04d}.log")}
    captures = re.findall(rb"\(Worker_DP(\d+)_EP\d+ pid=\d+\).*Graph capturing finished", result["d"])
    require(sorted(captures) == [b"0", b"1"], "incomplete Decode graph capture")
    return result


def verify_block(directory: Path, data: dict, traces: dict[str, bytes], status: dict,
                 previous: dict, seen: set[str]) -> int:
    rows = data["rows"]
    require(rows and encode(decode(read(directory / "responses.json"))) == encode({"errors": [], "rows": rows}),
            "mismatched or failed response")
    for side in ("before", "after"):
        actual = decode(read(directory / f"{side}-status.json"))
        require(check_status(actual, status["run"], status["generation"], status["config"]) == status,
                "block service changed")
    for role in ("p", "d"):
        start, end = data["offsets"][role]
        require(previous[role] <= integer(start) < integer(end) <= len(traces[role]), "overlapping logs")
        require(traces[role][start:end].decode() == data[role + "_log"], "log bytes differ")
        previous[role] = end
    p_pre = traces["p"][:data["offsets"]["p"][0]].decode(errors="replace")
    require(LISTEN.findall(p_pre) == data["listeners"], "unrelated PP endpoints")
    for row in rows:
        key = row["id"]
        require(re.fullmatch(r"bench[0-9a-f]{32}", key) and key not in seen, "replayed client identity")
        seen.add(key)
        for value in ("start_ns", "middle_ns", "d_start_ns", "end_ns"):
            integer(row[value], 1)
        require(row["p"]["choices"][0]["finish_reason"] == "length", "unexpected producer termination")
        for raw in (row["p"], row["d"]):
            require(type(raw["prompt_token_ids"]) is list and
                    all(type(token) is int and token >= 0 for token in raw["prompt_token_ids"]), "invalid prompt")
            usage = raw["usage"]
            require(integer(usage["total_tokens"]) == integer(usage["prompt_tokens"]) +
                    integer(usage["completion_tokens"]), "inconsistent usage")
    p, d = (deltas(read(directory / f"{prefix}before.txt").decode(),
                   read(directory / f"{prefix}after.txt").decode(), engines)
            for prefix, engines in (("p-", 1), ("", 2)))
    check_metrics(p, d, rows)
    return transfer_bytes(rows, data["p_log"], data["d_log"], p_pre)


def recompute_block(data: dict, block: dict, actual_bytes: int) -> None:
    """Use raw D responses and the common barrier even if the launcher reports plausible totals."""
    rows = data["rows"]
    barrier = data["decode_start_ns"]
    end = max(row["end_ns"] for row in rows)
    require(max(row["middle_ns"] for row in rows) <= barrier <= min(row["d_start_ns"] for row in rows),
            "Decode started before every producer finished")
    ids = [row["d"]["choices"][0]["token_ids"] for row in rows]
    tokens = sum(map(len, ids))
    remote = sum(len(row["d"]["prompt_token_ids"]) - 1 for row in rows)
    require(block["tokens"] == tokens and block["token_sha256"] == sha(encode(ids)) and
            block["ns"] == end - barrier and block["pd_wall_ns"] == end - data["start_ns"] and
            block["count"] == block["prompt_bridge"] == len(rows) and block["prompt_replayed"] == 0 and
            block["prompt_remote"] == remote and block["kv_bytes"] == actual_bytes, "inconsistent block totals")


def score(blocks: list[dict], cards: int) -> dict:
    """Pool durations and committed tokens rather than averaging client rates."""
    require(blocks and integer(cards, 1), "empty measurement")
    tokens = sum(integer(b["tokens"], 1) for b in blocks)
    ns = sum(integer(b["ns"], 1) for b in blocks)
    wall = sum(integer(b["pd_wall_ns"], 1) for b in blocks)
    require(wall >= ns, "inverted service interval")
    return {"tokens": tokens, "ns": ns, "pd_wall_ns": wall,
            "tps": 1e9 * tokens / ns / cards, "pd_wall_tps": 1e9 * tokens / wall / cards}


def start_event(events: list[dict], role: str, generation: int) -> dict:
    matching = [r for r in events if r["event"] == "started" and r["role"] == role
                and r["generation"] == generation]
    require(len(matching) == 1, "missing or duplicate service start")
    return matching[0]


def verify_round(root: Path, label: str, plan: dict, jobs: list, driver: dict, status: dict,
                 left_ns: int, right_ns: int, seen: set[str], *, phase: str = "final") -> dict:
    folder = root / ("measure-" + label)
    admission = decode(read(folder / "admission.json"))
    result = decode(read(folder / "result.json"))
    initial = dict(phase=phase, label=label, plan_sha256=sha(encode(jobs)), script_sha256=plan["script_sha256"],
                   run=root.name, config=status["config"], generation=status["generation"],
                   p_pid=status["roles"]["p"]["pid"], blocks=[], passed=False,
                   started_ns=integer(result["started_ns"], 1))
    require(encode(admission) == encode(initial), "wrong phase, schedule or admission")
    start = initial["started_ns"]
    end = integer(result["closed_ns"], 1)
    require(left_ns <= start < end <= right_ns, "outside measured lease")
    traces = logs(root, status["generation"])
    previous = {"p": 0, "d": 0}
    blocks = []
    for name, schedule in jobs:
        directory = folder / name
        data = decode(read(directory / "evidence.json"))
        require(start <= integer(data["start_ns"], 1) < integer(data["decode_start_ns"], 1) <
                integer(data["end_ns"], 1) <= end, "overlapping or inverted blocks")
        start = data["end_ns"]
        require(encode([r["item"] for r in data["rows"]]) == encode(schedule), "schedule mismatch")
        actual = verify_block(directory, data, traces, status, previous, seen)
        block = driver["validate"](data, schedule)
        recompute_block(data, block, actual)
        blocks.append(block)
    progress = decode(read(folder / "progress.json"))
    require(encode(progress) == encode(dict(initial, blocks=blocks)), "progress differs from raw measurements")
    totals = score(blocks, len(plan["leased_physical_cards"]))
    if phase == "warm":
        totals = {key: totals[key] for key in ("tokens", "ns")}
    recalculated = dict(progress, passed=True, closed_ns=end, **totals)
    require(encode(result) == encode(recalculated), "published result differs from raw measurements")
    return recalculated


def verify_race(root: Path, plan: dict, key: str, status: dict, driver: dict, seen: set[str],
                earliest: int, *, window: tuple[int, int] | None = None) -> dict:
    """Reconstruct the trusted worker's complete session, including uncounted quality checks."""
    final = window is not None
    act = "final" if final else ("candidate" if status["generation"] else "baseline")
    entry = decode(read(root / f"entry-{key}.json"))
    folder = root / f"race-{key}"
    result = decode(read(folder / "result.json"))
    for report in (entry, result):
        require(report["act"] == act and report["id"] == key and report["run"] == root.name and
                encode(report["config"]) == encode(status["config"]), "wrong job identity")
    require(entry["measurer"] == plan["script_sha256"] and entry["p_pid"] == status["roles"]["p"]["pid"],
            "job producer or measurement changed")
    require(integer(result["generation"]) == status["generation"] and result["passed"] is True and
            integer(result["qa"]) == 12,
            "job failed or incomplete quality gate")
    start, ready, end = (integer(result[k], 1) for k in ("started_ns", "ready_ns", "closed_ns"))
    require(earliest <= start <= ready < end <= integer(entry["until"], 1) and
            (final or end <= plan["selected_ns"]), "job outside measured lease")
    expected = {f"audit-{key}-{side}.json": plan["capture_sha256"][f"audit-{key}-{side}.json"]
                for side in ("before", "after")} if final else {}
    require(result["captures"] == expected, "job snapshot digest mismatch")
    seed = entry["seed"]
    require(sha(seed.encode()) == plan["seed_sha256" if final else "dev_seed_sha256"] and
            len({plan["seed_sha256"], plan["dev_seed_sha256"], sha(entry["warm_seed"].encode())}) == 3,
            "unverified workload split")
    warm = verify_round(root, key + "-warm", plan, driver["schedule"]("warm", entry["warm_seed"]), driver,
                        status, ready, window[0] if window else end, seen, phase="warm")
    require([b["count"] for b in warm["blocks"]] == [16, 12], "missing warmup or quality checks")
    phase = "final" if final else "develop"
    labels = [key] if final else [f"{key}-d{i}" for i in range(1, 4)]
    jobs = driver["schedule"](phase, seed)
    left, right = window or (warm["closed_ns"], end)
    require(warm["closed_ns"] <= left < right <= end, "incorrect snapshot interval")
    runs = []
    for label in labels:
        record = verify_round(root, label, plan, jobs, driver, status, left, right, seen, phase=phase)
        left = record["closed_ns"]
        runs.append(record)
    attempts = [dict(phase=r["phase"], label=r["label"], passed=True, started=r["started_ns"],
                     ended=r["closed_ns"], tps=r.get("tps"), wall=r.get("pd_wall_tps"),
                     digest=sha(read(root / ("measure-" + r["label"]) / "result.json"))) for r in [warm, *runs]]
    require(encode(attempts) == encode(result["attempts"]), "job omitted or modified an attempt")
    totals = score([block for r in runs for block in r["blocks"]], len(plan["leased_physical_cards"]))
    require(result["label"] == labels[-1] and all(result[k] == totals[k] for k in ("tokens", "ns", "tps", "pd_wall_tps")),
            "worker summary differs from delivered outputs")
    return dict(last=runs[-1], warm_seed=entry["warm_seed"], totals=totals, closed_ns=end,
                started_ns=start, ready_ns=ready, warm_closed_ns=warm["closed_ns"])


def compare(rounds: list[dict], order: str, n_cards: int) -> dict:
    require(len(rounds) == 4 and order in ("ABBA", "BAAB"), "unbalanced comparison")
    require(all(len(r["blocks"]) == 6 for r in rounds), "incomplete block coverage")
    totals = {arm: score([block for letter, r in zip(order, rounds, strict=True)
                          if arm == letter for block in r["blocks"]], n_cards) for arm in "AB"}
    pairs = []
    for base in (0, 2):
        a, b = (rounds[base + order[base:base + 2].index(arm)] for arm in "AB")
        ratios, identical = [], 0
        for left, right in zip(a["blocks"], b["blocks"], strict=True):
            require(left["schedule_sha256"] == right["schedule_sha256"] and left["tokens"] == right["tokens"],
                    "unpaired workloads")
            ratios.append(left["ns"] / right["ns"])
            identical += left["token_sha256"] == right["token_sha256"]
        pairs.append(dict(baseline=a["label"], candidate=b["label"], block_ratios=ratios,
                          matching_output_blocks=identical, ratio=a["ns"] / b["ns"]))
    return dict(baseline=totals["A"], candidate=totals["B"], ratio=totals["B"]["tps"] / totals["A"]["tps"],
                pd_wall_ratio=totals["B"]["pd_wall_tps"] / totals["A"]["pd_wall_tps"], pairs=pairs)


def audit(root: Path, plan: dict, seed: str) -> dict:
    """Use the original service directory. All timestamps share the host monotonic clock."""
    root = root.absolute()
    check_plan(plan, seed)
    require(root.name == plan["run"], "wrong run directory")
    script = Path(__file__).resolve().with_name("a3_pd.py")
    read(script, plan["script_sha256"])
    driver = runpy.run_path(str(script))
    jobs = driver["schedule"]("final", seed)
    require(len(jobs) == len({name for name, _ in jobs}) == 6, "six distinct final blocks required")
    actual = {file.parent.name for file in root.glob("measure-*/admission.json")
              if decode(read(file))["phase"] == "final"}
    require(actual == {"measure-" + label for label in plan["labels"]}, "omitted or missing final attempts")
    issued = {file.name for file in root.glob("entry-*.json") if decode(read(file))["act"] == "final"}
    require(issued == {f"entry-{label}.json" for label in plan["labels"]}, "omitted or missing jobs")
    host = decode(read(root / "host.json", plan["host_sha256"]))
    cid = read(root / "container.id").decode().strip()
    require(re.fullmatch("[0-9a-f]{64}", cid) and host["nonce"] == root.name, "wrong container")
    events = [decode(row) for row in read(root / "events.jsonl").splitlines()]
    p_start = start_event(events, "p", 0)
    require(p_start["monotonic"] * 1e9 <= plan["opened_ns"], "producer not fixed before opening")
    seen = set()
    label = plan["selected_label"]
    require(re.fullmatch("[a-z0-9-]{1,45}-d3", label) and label not in plan["labels"], "invalid selection")
    selected = plan["selected_generation"]
    first = decode(read(root / ("measure-" + label) / "dev0/before-status.json"))
    selected_status = check_status(first, root.name, selected, plan["candidate_config"])
    require(selected_status["roles"]["p"]["pid"] == p_start["pid"], "different producer during selection")
    development = verify_race(root, plan, label[:-3], selected_status, driver, seen, plan["opened_ns"])
    cards = plan["leased_physical_cards"]
    p_name = "p-0000.json"
    p_raw = read(root / p_name)
    devices = [int(row[3]) for row in host["admitted"]["mapping"]]
    check_launch(decode(p_raw), "p", devices)
    selected_start = start_event(events, "d", selected)
    require(selected_start["pid"] == selected_status["roles"]["d"]["pid"] and
            (development["started_ns"] if selected else 0) <= selected_start["monotonic"] * 1e9 <= development["ready_ns"],
            "selected service started outside search or wrong process")
    arguments = {k: read(root / f"d-{index:04d}.json") for k, index in (("A", 0), ("B", selected))}
    fixed = []
    configs = {"A": plan["baseline_config"], "B": plan["candidate_config"]}
    for arm, raw in arguments.items():
        launch = decode(raw)
        check_launch(launch, "d", devices)
        fixed.append(fixed_decode(launch, configs[arm]))
    require(fixed[0] == fixed[1], "candidate changed a fixed setting")
    rounds = []
    previous = plan["sealed_ns"]
    generation = selected
    captures = []
    for arm, label in zip(plan["order"], plan["labels"], strict=True):
        ends = []
        for side in ("before", "after"):
            name = f"audit-{label}-{side}.json"
            data = decode(read(root / name, plan["capture_sha256"][name]))
            require(data["schema"] == 1 and data["label"] == label and data["side"] == side and
                    data["run"] == root.name and data["container"] == cid, "wrong snapshot")
            gen = integer(data["generation"], 1)
            d_name = f"d-{gen:04d}.json"
            require(data["files"] == {"host.json": plan["host_sha256"], p_name: sha(p_raw),
                                      d_name: sha(arguments[arm])} and read(root / d_name) == arguments[arm],
                    "rebuilt command differs from selection")
            status = check_status(data["status"], root.name, gen, configs[arm])
            require(status["roles"]["p"]["pid"] == p_start["pid"], "producer process changed")
            fixed_deployment = check_capture(data, host, cards[0])
            require(not captures or captures[0] == fixed_deployment, "lease, driver or producer changed")
            captures.append(fixed_deployment)
            require(integer(data["start_ns"], 1) <= integer(data["end_ns"], 1), "inverted capture")
            ends.append((data, status))
        (before, initial), (after, final) = ends
        require(initial == final and before["processes"] == after["processes"], "worker set changed")
        require(gen > generation, "Decode service not independently rebuilt")
        generation = gen
        d_start = start_event(events, "d", gen)
        require(d_start["pid"] == initial["roles"]["d"]["pid"] and
                previous <= d_start["monotonic"] * 1e9 < before["start_ns"],
                "fresh Decode service required after sealing")
        race = verify_race(root, plan, label, initial, driver, seen, previous,
                           window=(before["end_ns"], after["start_ns"]))
        require(race["started_ns"] <= d_start["monotonic"] * 1e9 <= race["ready_ns"] and
                race["warm_closed_ns"] <= before["start_ns"] and race["closed_ns"] >= after["end_ns"] and
                race["warm_seed"] == development["warm_seed"],
                "changed warmup or incomplete job")
        rounds.append(race["last"])
        previous = race["closed_ns"]
    require(not any(event["role"] == "p" and event["monotonic"] * 1e9 < previous and
                    (event["event"] == "stopped" or event["event"] == "started" and event != p_start
                     or event["event"] == "readiness" and not event["ready"] and
                     event["monotonic"] * 1e9 >= plan["opened_ns"])
                    for event in events), "producer interrupted")
    return dict(schema=1, host=plan["host"], run=root.name, order=plan["order"],
                search_ns=plan["sealed_ns"] - plan["opened_ns"], leased_physical_cards=cards,
                driver=captures[0]["installed"], firmware=captures[0]["firmware"],
                selected=development["last"]["label"], development=development["totals"],
                quality_requests=12 * (1 + len(rounds)), plan_sha256=sha(encode(plan)), rounds=rounds,
                **compare(rounds, plan["order"], len(cards)))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--seed", required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        result = audit(args.root, decode(read(args.plan.absolute())), args.seed)
    except (ValueError, OSError, TypeError, IndexError, KeyError, SyntaxError, OverflowError) as exc:
        parser.error(f"no score: {exc}")
    if args.output:
        with args.output.open("xb") as output:
            output.write(encode(result) + b"\n")
    print(encode(result).decode())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
