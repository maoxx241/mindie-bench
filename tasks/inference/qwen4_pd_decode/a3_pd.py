"""Controller-only Qwen4 A3 PD measurement. Run inside an isolated service namespace.

Join the actual PP2 producer handoffs, both Mooncake pull receipts and the
consumer's token counters. The SFA connector deliberately leaves the last
prompt token for D. Only committed, delivered D output earns credit.
"""

from __future__ import annotations

import argparse
import ast
import asyncio
import hashlib
import json
import math
import os
import random
import re
import time
import uuid
from pathlib import Path

MODEL = "Qwen4-35B-A3B"
BASE = Path("/tmp/mbpd-state/status.json")
TRANSFER = re.compile(
    r"KV cache transfer for requests (\[.*?\]) took ([0-9.]+) ms "
    r"\((\d+) ranges, (\d+) bytes\).*?remote_session_id (127\.0\.0\.1:\d+)"
)
LISTEN = re.compile(r"Transfer Engine RPC .*? listening on (127\.0\.0\.1:\d+)")
KEYS = ("local_compute", "local_cache_hit", "external_kv_transfer", "generation")
PHASES = {"smoke", "warm", "develop", "qualify", "final"}
TOPICS = (
    "coastal wetland restoration", "city cycle networks", "library digitization",
    "desert solar farms", "night train timetables", "rainwater harvesting",
    "school breakfast programs", "public garden planning", "retrofitting old houses",
    "harbor air quality", "translation for museums", "rural bus services",
)
PREFIX = ("Give a concrete example, describe the assumptions behind it, discuss a downside, "
          "and show how an independent reviewer could check the result. ")
# These prompts explicitly request a direct briefing. A leaked role header
# can consume the whole token budget while satisfying the length/diversity checks.
ROLE_PREFIX = re.compile(
    r"^(?:<\|(?:im_start|im_end|system|assistant)\|>|"
    r"(?:\[\s*)?(?:system\s*:|assistant\s*:|"
    r"(?:you are|i am|as)\s+an?\s+(?:\w+\s+){0,3}(?:assistant|language model)\b))",
    re.IGNORECASE,
)


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def compact(x: object) -> bytes:
    return json.dumps(x, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


def sha(x: object) -> str:
    return hashlib.sha256(compact(x)).hexdigest()


def requests(seed: str, width: int, length: int, qa: bool) -> list[dict]:
    """Deterministic workload shared by the contestants. Each split has a separate seed."""
    rng = random.Random(seed)
    out = []
    for i in range(width):
        if qa:
            a, b = rng.sample(range(11, 50), 2)
            question = f"Only answer with the decimal result of {a} + {b}. Do not include any explanation."
            target = str(a + b)
        else:
            topic = rng.choice(TOPICS)
            target = None
            marker = rng.randrange(10_000_000, 100_000_000)
            question = (
                f"Planning file {marker}, section {i + 1}. Write a detailed 1,500-word briefing about {topic} "
                "for a regional council. Use natural English, starting directly with the briefing. "
                + PREFIX + f"Compare costs for {rng.randrange(11, 99)} sites over {rng.randrange(2, 16)} years. "
                "Discuss implementation, include a worked example, and conclude with specific tests for success."
            )
        body = dict(model=MODEL, messages=[{"role": "user", "content": question}],
                    temperature=0, max_tokens=length, stream=False, return_token_ids=True,
                    chat_template_kwargs={"enable_thinking": False})
        out.append(dict(index=i, body=body, answer=target))
    return out


def counters(raw: str) -> dict[str, int]:
    out = dict.fromkeys(KEYS, 0)
    seen = set()
    for line in raw.splitlines():
        if not line.startswith(("vllm:prompt_tokens_by_source_total{", "vllm:generation_tokens_total{")):
            continue
        key, value = line.rsplit(None, 1)
        labels = dict(re.findall(r'(\w+)="([^"]+)"', key))
        if labels.get("model_name") != MODEL:
            continue
        kind = labels["source"] if key.startswith("vllm:prompt") else "generation"
        row = (labels["engine"], kind)
        require(row not in seen and kind in out, "unexpected metric identity")
        seen.add(row)
        n = float(value)
        require(n.is_integer() and n >= 0, "invalid token counter")
        out[kind] += int(n)
    require(seen == {(rank, k) for rank in ("0", "1") for k in out}, "missing PP/DP counter")
    return out


def verify_payload(row: dict) -> None:
    p, d, item = row["p"], row["d"], row["item"]
    request_id = "chatcmpl-" + row["id"]
    for raw in (p, d):
        require(raw["id"] == request_id and raw["model"] == MODEL, "response identity")
        require(len(raw["choices"]) == 1, "choice count")
        ids = raw["choices"][0]["token_ids"]
        require(type(ids) is list and len(ids) == raw["usage"]["completion_tokens"] and
                all(type(token) is int and token >= 0 for token in ids), "output ids")
    kv = p["kv_transfer_params"]
    require(kv["do_remote_prefill"] is True and kv["do_remote_decode"] is False and
            kv["remote_host"] == "127.0.0.1" and bool(kv["remote_engine_id"]) and
            kv["remote_request_id"].startswith(request_id + "-") and any(kv["remote_block_ids"]),
            "incomplete producer handoff")
    require(p["prompt_token_ids"] == d["prompt_token_ids"] and
            len(d["prompt_token_ids"]) == d["usage"]["prompt_tokens"] == p["usage"]["prompt_tokens"] and
            kv["remote_num_prompt_tokens"] + 1 == d["usage"]["prompt_tokens"], "wrong SFA split")
    require(len(p["choices"][0]["token_ids"]) == 1 and
            kv["last_token_id"] == p["choices"][0]["token_ids"][0], "producer terminator")
    choice = d["choices"][0]
    output = choice["message"]["content"].strip()
    require(choice["token_ids"] and kv["last_token_id"] != choice["token_ids"][0], "producer token in output")
    if item["answer"] is None:
        require(choice["finish_reason"] == "length" and
                len(choice["token_ids"]) == item["body"]["max_tokens"],
                f"short or extraneous output at index {item['index']}: "
                f"{len(choice['token_ids'])}/{item['body']['max_tokens']} ({choice['finish_reason']})")
        require(ROLE_PREFIX.match(output) is None, f"unexpected role prefix at index {item['index']}")
        require(len(output) >= 64 and len(set(output.lower().split())) >= 12, "degenerate output")
    else:
        require(choice["finish_reason"] == "stop" and output == item["answer"], "incorrect answer")


def verify_handoffs(rows: list[dict], p_log: str, d_log: str, listeners: list[str]) -> dict:
    """Batched logs can cover several requests. Never multiply bytes by batch size."""
    by_request = {"chatcmpl-" + r["id"]: set() for r in rows}
    require(len(by_request) == len(rows) and len(set(listeners)) == 2, "ambiguous peers")
    pending = set(re.findall(r"Delaying free of \d+ blocks for request (\S+)", p_log))
    for r in rows:
        require(r["p"]["kv_transfer_params"]["remote_request_id"] in pending, "missing producer lease")
    nbytes = 0
    transfers = []
    for group, elapsed, ranges, size, address in TRANSFER.findall(d_log):
        ids = ast.literal_eval(group)
        require(isinstance(ids, list) and ids and address in listeners and int(ranges) and int(size),
                "unverified peer or empty transfer")
        for internal in ids:
            rid, suffix = internal.rsplit("-", 1)
            require(re.fullmatch(r"[0-9a-f]{8}", suffix) and rid in by_request, "unrelated consumer")
            require(address not in by_request[rid], "duplicate peer transfer")
            by_request[rid].add(address)
        nbytes += int(size)
        transfers.append(dict(requests=ids, ms=float(elapsed), ranges=int(ranges), size=int(size), peer=address))
    require(all(v == set(listeners) for v in by_request.values()), "incomplete PP2 handoff")
    return dict(transfers=transfers, transferred_bytes=nbytes)


def validate(data: dict, plan: list[dict]) -> dict:
    rows = data["rows"]
    require(plan and [r["item"] for r in rows] == plan, "schedule mismatch")
    require(data["end_ns"] == max(r["end_ns"] for r in rows), "unexpected end timestamp")
    for row in rows:
        require(data["start_ns"] <= row["start_ns"] < row["middle_ns"] <= data["decode_start_ns"]
                <= row["d_start_ns"] < row["end_ns"], "invalid timing")
        verify_payload(row)
    meter = data["counters"]
    generated = sum(len(r["d"]["choices"][0]["token_ids"]) for r in rows)
    remote = sum(r["p"]["kv_transfer_params"]["remote_num_prompt_tokens"] for r in rows)
    expected = dict(local_compute=len(rows), local_cache_hit=0, external_kv_transfer=remote, generation=generated)
    require(meter == expected, f"unexpected D work {meter}, expected {expected}")
    transfers = verify_handoffs(rows, data["p_log"], data["d_log"], data["listeners"])
    pd_ns = data["end_ns"] - data["start_ns"]
    nsec = data["end_ns"] - data["decode_start_ns"]
    wall = nsec / 1e9
    require(0 < wall <= 180 and 0 < pd_ns <= 180 * 10**9, "batch service deadline")
    secs = sorted((r["end_ns"] - data["decode_start_ns"]) / 1e9 for r in rows)
    prefill = sorted((r["middle_ns"] - data["start_ns"]) / 1e9 for r in rows)
    ix = math.ceil(.95 * len(rows)) - 1
    return dict(count=len(rows), tokens=generated, ns=nsec, tps=generated / wall,
                pd_wall_tps=generated * 1e9 / pd_ns, pd_wall_ns=pd_ns, p95_s=secs[ix], prefill_p95_s=prefill[ix], kv_bytes=transfers["transferred_bytes"],
                prompt_remote=remote, prompt_bridge=len(rows), prompt_replayed=0,
                token_sha256=sha([r["d"]["choices"][0]["token_ids"] for r in rows]),
                schedule_sha256=sha(plan))


async def prefill_request(client, item: dict, directory: Path) -> dict:
    key = "bench" + uuid.uuid4().hex
    headers = {"X-Request-Id": key}
    body = item["body"]
    prefill = {**body, "min_tokens": 1, "max_tokens": 1, "kv_transfer_params": {
        "do_remote_decode": True, "do_remote_prefill": False, "remote_engine_id": None,
        "remote_block_ids": None, "remote_host": None, "remote_port": None,
    }}
    start = time.monotonic_ns()
    p = await client.post("http://127.0.0.1:18911/v1/chat/completions", headers=headers, json=prefill)
    mid = time.monotonic_ns()
    if p.status_code != 200:
        (directory / (key + "-p.error")).write_bytes(p.content)
    producer = p.raise_for_status().json()
    handoff = producer["kv_transfer_params"]
    require(handoff.get("remote_request_id") and handoff.get("remote_block_ids"), "missing KV")
    return dict(id=key, item=item, start_ns=start, middle_ns=mid, p=producer)


async def decode_request(client, producer_row: dict, directory: Path) -> dict:
    key = producer_row["id"]
    headers = {"X-Request-Id": key}
    body = producer_row["item"]["body"]
    handoff = producer_row["p"]["kv_transfer_params"]
    d_start_ns = time.monotonic_ns()
    d = await client.post("http://127.0.0.1:18913/v1/chat/completions", headers=headers,
                          json={**body, "kv_transfer_params": handoff})
    end = time.monotonic_ns()
    if d.status_code != 200:
        (directory / (key + "-d.error")).write_bytes(d.content)
    consumer = d.raise_for_status().json()
    return {**producer_row, "d_start_ns": d_start_ns, "end_ns": end, "d": consumer}


def read_offset(path: Path, start: int) -> str:
    with path.open("rb") as src:
        src.seek(start)
        return src.read().decode(errors="replace")


def request_errors(stage: str, results: list, start_ns: int) -> list[dict]:
    """Keep empty-message transport exceptions distinguishable without resubmitting a request."""
    elapsed = time.monotonic_ns() - start_ns
    return [
        dict(stage=stage, index=i, error=type(exc).__name__, detail=repr(exc)[:300],
             cause=type(exc.__cause__).__name__ if exc.__cause__ is not None else None,
             cohort_elapsed_ns=elapsed)
        for i, exc in enumerate(results) if isinstance(exc, BaseException)
    ]


async def measure(client, dest: Path, name: str, plan: list[dict]) -> dict:
    directory = dest / name
    directory.mkdir()
    before = json.loads(BASE.read_bytes())
    require(before["ready"] and not (BASE.parent / "request.json").exists(), "service is changing")
    paths = {k: Path(before["roles"][k]["log"]) for k in ("p", "d")}
    listeners = LISTEN.findall(paths["p"].read_text(errors="replace"))
    offsets = {k: f.stat().st_size for k, f in paths.items()}
    url = "http://127.0.0.1:18913/metrics"
    p_url = "http://127.0.0.1:18911/metrics"
    (directory / "before-status.json").write_bytes(compact(before))
    (directory / "p-before.txt").write_bytes((await client.get(p_url)).raise_for_status().content)
    start = (await client.get(url)).raise_for_status().text
    initial = counters(start)
    (directory / "before.txt").write_text(start)
    launch = time.monotonic_ns()
    prefill = await asyncio.gather(*(prefill_request(client, item, directory) for item in plan),
                                   return_exceptions=True)
    p_errors = request_errors("prefill", prefill, launch)
    if p_errors:
        (directory / "prefill-failures.json").write_bytes(compact(p_errors))
        raise ValueError(f"prefill errors {p_errors[:2]}")
    # No Decode traffic before the entire Prefill cohort is ready. Count all
    # D traffic, KV pulls, queuing and last-response latency inside this gate.
    decode_start = time.monotonic_ns()
    responses = await asyncio.gather(*(decode_request(client, r, directory) for r in prefill),
                                     return_exceptions=True)
    failures = request_errors("decode", responses, decode_start)
    rows = [r for r in responses if isinstance(r, dict)]
    (directory / "responses.json").write_bytes(compact(dict(errors=failures, rows=rows)))
    require(not failures and len(rows) == len(plan), f"client errors {failures[:2]}")
    tokens = sum(r["d"]["usage"]["completion_tokens"] for r in rows)
    for _ in range(25):
        await asyncio.sleep(.25)
        finish = (await client.get(url)).raise_for_status().text
        values = counters(finish)
        delta = {k: values[k] - initial[k] for k in KEYS}
        if delta["generation"] >= tokens:
            break
    (directory / "after.txt").write_text(finish)
    status = json.loads(BASE.read_bytes())
    (directory / "after-status.json").write_bytes(compact(status))
    (directory / "p-after.txt").write_bytes((await client.get(p_url)).raise_for_status().content)
    require(all(status[k] == before[k] for k in ["run", "generation", "config", "ready"]), "generation changed")
    require(status["roles"]["p"]["pid"] == before["roles"]["p"]["pid"], "P not fixed")
    data = dict(rows=rows, start_ns=launch, decode_start_ns=decode_start, end_ns=max(r["end_ns"] for r in rows),
                counters=delta, listeners=listeners, p_log=read_offset(paths["p"], offsets["p"]),
                d_log=read_offset(paths["d"], offsets["d"]))
    data["offsets"] = {k: [start, start + len(data[k + "_log"].encode())] for k, start in offsets.items()}
    (directory / "evidence.json").write_bytes(compact(data))
    return validate(data, plan)


def schedule(phase: str, secret: str) -> list[tuple[str, list[dict]]]:
    require(phase in PHASES and len(secret) >= 16, "invalid measurement phase")
    if phase == "smoke":
        blocks = [("canary", 4, 48, True), ("tiny", 8, 96, False)]
    elif phase == "warm":
        blocks = [("warm", 16, 96, False), ("quality", 12, 48, True)]
    elif phase == "develop":
        blocks = [("dev0", 32, 128, False), ("dev1", 48, 128, False)]
    elif phase == "qualify":
        blocks = [("check", 12, 48, True), ("load", 48, 128, False)]
    else:
        blocks = [(f"block{i}", width, 128, False) for i, width in enumerate((32, 48, 48, 32, 32, 48))]
    return [(name, requests(sha([secret, phase, name]), width, length, qa)) for name, width, length, qa in blocks]


def measurement_client():
    import httpx

    # A wave spends seconds on the opposite service. Do not carry idle sockets
    # across that gap or retry a possibly committed P/D request.
    limits = httpx.Limits(max_connections=128, max_keepalive_connections=0)
    return httpx.AsyncClient(timeout=180, trust_env=False, limits=limits)


async def run(args) -> None:
    os.umask(0o077)
    status = json.loads(BASE.read_bytes())
    require(status["ready"] and re.fullmatch(r"[a-z0-9-]{1,72}", args.label), "invalid run")
    directory = Path("/bench/runs") / status["run"] / ("measure-" + args.label)
    directory.mkdir(mode=0o700)
    jobs = schedule(args.phase, args.seed)
    info = dict(phase=args.phase, config=status["config"], generation=status["generation"],
                run=status["run"], p_pid=status["roles"]["p"]["pid"], started_ns=time.monotonic_ns(),
                label=args.label, plan_sha256=sha(jobs), script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                blocks=[], passed=False)
    (directory / "admission.json").write_bytes(compact(info))
    try:
        async with measurement_client() as client:
            for name, plan in jobs:
                info["blocks"].append(await measure(client, directory, name, plan))
                (directory / "progress.json").write_bytes(compact(info))
        info.update(passed=True, tokens=sum(b["tokens"] for b in info["blocks"]),
                    ns=sum(b["ns"] for b in info["blocks"]))
        if args.phase in {"develop", "final"}:
            info["tps"] = 1e9 * info["tokens"] / info["ns"]
            info["pd_wall_ns"] = sum(b["pd_wall_ns"] for b in info["blocks"])
            info["pd_wall_tps"] = 1e9 * info["tokens"] / info["pd_wall_ns"]
    except Exception as exc:
        info["failure"] = str(exc)[:500]
        raise
    finally:
        info["closed_ns"] = time.monotonic_ns()
        (directory / "result.json").write_bytes(compact(info))
        print(json.dumps(info, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", required=True, choices=sorted(PHASES))
    parser.add_argument("--label", required=True)
    parser.add_argument("--seed", required=True)
    asyncio.run(run(parser.parse_args()))
