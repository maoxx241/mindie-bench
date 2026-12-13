"""Offline negative controls for the Qwen4 A3 raw service auditor. No accelerator reservation."""

from __future__ import annotations

import asyncio
import copy
import json
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

TASK = Path(__file__).resolve().parents[1] / "tasks/inference/qwen4_pd_decode"
AUDIT = runpy.run_path(str(TASK / "a3_audit.py"))
MODEL = AUDIT["MODEL"]
ENCODE = AUDIT["encode"]
SHA = AUDIT["sha"]
SEED = "fresh-synthetic-test-seed"
DEV = "fresh-development-test-seed"
WARM = "fresh-warmup-test-seed"
SESSION = "3" * 32
CONFIG = dict(max_num_seqs=32, max_num_batched_tokens=8192, gpu_memory_utilization=.9,
              capture_sizes=[1, 2, 4, 8, 16, 32], hccl_buffsize=768,
              multistream_overlap_shared_expert=True)
CANDIDATE = dict(CONFIG, max_num_seqs=48, capture_sizes=CONFIG["capture_sizes"] + [48])
ENDPOINTS = ["127.0.0.1:15001", "127.0.0.1:15002"]
HEADER = "".join(f"Transfer Engine RPC using P2P handshake, listening on {peer}\n" for peer in ENDPOINTS)
HEADER += "Mooncake scheduler sending thread listening on tcp://127.0.0.1:33612\n"
HEADER += "Initializing Mooncake Scheduler example-pp\n"
LAYERS = "6" * 64
WEIGHTS = "7" * 64


def put(where: Path, item: object) -> str:
    raw = ENCODE(item)
    where.write_bytes(raw)
    return SHA(raw)


def append_log(trace: bytearray, text: str) -> list[int]:
    # The auditor slices raw UTF-8 bytes, including the service's LF delimiters.
    start = len(trace)
    trace.extend(text.encode("utf-8"))
    return [start, len(trace)]


def launch(config, p=False):
    args = [
        "taskset", "-c", "8-37", "vllm", "serve", "/model", "--host", "127.0.0.1",
        "--served-model-name", MODEL, "--dtype", "bfloat16", "--quantization", "ascend",
        "--tensor-parallel-size", "1", "--pipeline-parallel-size", "2" if p else "1",
        "--data-parallel-size", "1" if p else "2", "--max-num-seqs", str(config["max_num_seqs"]),
        "--max-num-batched-tokens", str(config["max_num_batched_tokens"]),
        "--gpu-memory-utilization", str(config["gpu_memory_utilization"]),
        "--compilation-config", json.dumps({"cudagraph_mode": "FULL_DECODE_ONLY",
                                            "decode_cudagraph_capture_request_sizes": config["capture_sizes"]}),
        "--additional-config", json.dumps({"enable_fused_mc2": 0, "multistream_overlap_shared_expert":
                                           config["multistream_overlap_shared_expert"]}),
        "--kv-transfer-config", json.dumps({"kv_connector": "MooncakeConnectorV2",
                                           "kv_role": "kv_producer" if p else "kv_consumer"}),
    ]
    if not p:
        args.append("--no-enable-prefix-caching")
    return dict(role="p" if p else "d", args=args,
                env=dict(ASCEND_VISIBLE_DEVICES="4,5,6,7", ASCEND_RT_VISIBLE_DEVICES="0,1" if p else "2,3",
                         HCCL_BUFFSIZE=str(config["hccl_buffsize"]), HCCL_BUFFSIZE_EP=str(config["hccl_buffsize"])))


def status(gen, config):
    roles = {}
    for name, pid in (("p", 101), ("d", 200 + gen), ("proxy", 301)):
        suffix = gen if name == "d" else 0
        roles[name] = dict(pid=pid, ready=True, exit=None, started=pid, log=f"/bench/runs/{SESSION}/{name}-{suffix:04d}.log")
    return dict(roles=roles, generation=gen, config=config, ready=True, request_id=str(gen), run=SESSION)


def host():
    mapping = [[str(i // 2), str(i % 2), str(i), str(i), "Ascend910"] for i in range(4, 8)]
    sample = dict(mapping=mapping, driver="| npu-smi 23.1.2   Version: 26.1.1 |")
    return dict(nonce=SESSION, initial=sample, admitted=sample, weights_sha256=WEIGHTS, rootfs_sha256=LAYERS,
                image="sha256:" + "8" * 64,
                command=["--cpuset-cpus", "8-71", "--cpuset-mems", "0,4", "/weights:/model:ro"])


def capture(label, side, service, files, clock):
    generation = service["generation"]
    pids = [(2, 0, 101, "vllm"), (2, 0, 110, "VLLMWorker_PP"), (2, 1, 111, "VLLMWorker_PP"),
            (3, 0, 200 + generation, "vllm"), (3, 0, 240, "VLLMWorker_DP"), (3, 1, 241, "VLLMWorker_DP")]
    metrics = "| npu-smi 23.1.2 Version: 26.1.1 |\n" + "".join(
        f"| {i} Ascend910 | OK |\n" for i in [2, 2, 3, 3]
    )
    processes = {}
    outer = inner = metrics
    for card, chip, pid, name in pids:
        processes[str(pid + 1000)] = pid
        outer += f"| {card} {chip} | {pid + 1000} | {name} | 60000 | NA |\n"
        inner += f"| {card} {chip} | {pid} | {name} | 60000 | {pid} |\n"
    version = ["Version=26.1.1", "Innerversion=build1"]
    return dict(schema=1, side=side, label=label, run=SESSION, container="2" * 64,
                devices=list(range(4, 8)), processes=processes, network="none",
                leases={str(k): {"host": 1, "container": 2} for k in range(4, 8)}, installed=version,
                container_installed=version, host_smi=outer, container_smi=inner, start_ns=clock, end_ns=clock + 1,
                model_mount=[dict(Source="/weights", Destination="/model", RW=False)], boot_id="test-boot",
                cpus="8-71", mems="0,4", generation=generation, status=service, files=files,
                firmware={f"{c}:{t}": "Firmware Version : 7.8.0.5.216" for c in (2, 3) for t in (0, 1)},
                mapping="\n".join(f"{i // 2} {i % 2} {i - 4} {i} Ascend910" for i in range(4, 8)),
                image=host()["image"], layers_sha256=LAYERS, weights_sha256=WEIGHTS)


def row(item, serial, clock):
    key = f"bench{serial:032x}"
    rid = f"chatcmpl-{key}"
    kv = dict(remote_engine_id="example-pp", remote_request_id=rid + "-11111111",
              remote_num_prompt_tokens=3, remote_block_ids=[[2], [3]], remote_host="127.0.0.1",
              remote_port=33612, remote_kv_lease_duration=120, do_remote_prefill=True,
              do_remote_decode=False, last_token_id=4)
    base = dict(id=rid, model=MODEL, prompt_token_ids=[1, 2, 3, 4])
    p = dict(base, choices=[dict(token_ids=[4], finish_reason="length")], kv_transfer_params=kv,
             usage=dict(prompt_tokens=4, completion_tokens=1, total_tokens=5))
    answer = item.get("answer")
    n = 3 if answer else item.get("body", {}).get("max_tokens", 128)
    d = dict(base, choices=[dict(token_ids=list(range(10, 10+n)), finish_reason="stop" if answer else "length",
                              message={"content": answer or " ".join("word" + str(k) for k in range(50))})],
             usage=dict(prompt_tokens=4, completion_tokens=n, total_tokens=n+4))
    return dict(p=p, d=d, item=item, id=key, start_ns=clock + 1, middle_ns=clock + 2, d_start_ns=clock + 4,
                end_ns=clock + 5_000_003)


def receipts(rows):
    p = "".join("Delaying free of 2 blocks for request " + r["p"]["kv_transfer_params"]["remote_request_id"]
                + "\n" for r in rows)
    remote = [r["d"]["id"] + "-22222222" for r in rows]
    d = "".join(f"KV cache transfer for requests {remote} took 1.2 ms (10 ranges, 4000 bytes). "
                f"local_ip 127.0.0.1 local_device_id 0 remote_session_id {peer}\n" for peer in ENDPOINTS)
    return p, d


def metrics(n, p, warm=0, qa=0):
    lines = []
    for engine in range(1 if p else 2):
        size = n if engine == 0 else 0
        stop = qa if not p and engine == 0 else 0
        generated = size if p else size * 128 - stop * 125 - (warm * 32 if engine == 0 else 0)
        for metric, count, key in (
            ("prompt_tokens_total", size * (3 if p else 4), ""),
            ("request_success_total", size - stop, ',finished_reason="length"'),
            ("request_success_total", stop, ',finished_reason="stop"'),
            ("generation_tokens_total", generated, ""),
            ("external_prefix_cache_hits_total", size * (0 if p else 3), ""),
            ("prompt_tokens_by_source_total", size * (3 if p else 1), ',source="local_compute"'),
            ("prompt_tokens_by_source_total", 0, ',source="local_cache_hit"'),
            ("prompt_tokens_by_source_total", size * (0 if p else 3), ',source="external_kv_transfer"'),
        ):
            lines.append(f'vllm:{metric}{{engine="{engine}",model_name="{MODEL}"{key}}} {count}.0')
    return "\n".join(lines)


@pytest.mark.tier0
def test_measurement_client_disables_only_idle_connection_reuse(monkeypatch):
    monkeypatch.setitem(sys.modules, "httpx", SimpleNamespace(Limits=dict, AsyncClient=dict))
    pd = runpy.run_path(str(TASK / "a3_pd.py"))
    assert pd["measurement_client"]() == dict(
        timeout=180, trust_env=False, limits=dict(max_connections=128, max_keepalive_connections=0)
    )


@pytest.mark.tier0
@pytest.mark.parametrize("failed_stage", ["prefill", "decode"])
def test_transport_failure_preserves_blank_exception_and_stops_batch(tmp_path, monkeypatch, failed_stage):
    pd = runpy.run_path(str(TASK / "a3_pd.py"))
    name, plan = pd["schedule"]("final", SEED)[2]
    assert len(plan) == 48
    service = status(1, CONFIG)
    for role in ("p", "d"):
        path = tmp_path / f"{role}.log"
        path.write_text(HEADER if role == "p" else "", encoding="utf-8")
        service["roles"][role]["log"] = str(path)
    state = tmp_path / "status.json"
    put(state, service)
    monkeypatch.setitem(pd["measure"].__globals__, "BASE", state)
    indices = {item["body"]["messages"][0]["content"]: item["index"] for item in plan}
    calls = {"prefill": [], "decode": []}

    class ReadError(Exception):
        pass

    class Client:
        async def get(self, url):
            text = metrics(0, ":18911/" in url)
            return SimpleNamespace(raise_for_status=lambda: SimpleNamespace(text=text, content=text.encode()))

        async def post(self, url, *, headers, json):
            stage = "prefill" if ":18911/" in url else "decode"
            index = indices[json["messages"][0]["content"]]
            calls[stage].append(index)
            if stage == "decode":
                assert json["max_tokens"] == 128 and "min_tokens" not in json and "ignore_eos" not in json
            if stage == failed_stage and index == 17:
                raise ReadError() from ConnectionResetError()
            key = "chatcmpl-" + headers["X-Request-Id"]
            body = dict(id=key)
            if stage == "prefill":
                body["kv_transfer_params"] = dict(remote_request_id=key + "-11111111", remote_block_ids=[[1]])
            return SimpleNamespace(status_code=200, raise_for_status=lambda: SimpleNamespace(json=lambda: body))

    message = "prefill errors" if failed_stage == "prefill" else "client errors"
    with pytest.raises(ValueError, match=message):
        asyncio.run(pd["measure"](Client(), tmp_path, name, plan))
    assert sorted(calls["prefill"]) == list(range(48))
    folder = tmp_path / name
    assert not (folder / "evidence.json").exists()
    if failed_stage == "prefill":
        assert calls["decode"] == [] and not (folder / "responses.json").exists()
        errors = json.loads((folder / "prefill-failures.json").read_bytes())
    else:
        assert sorted(calls["decode"]) == list(range(48))
        report = json.loads((folder / "responses.json").read_bytes())
        assert [r["item"]["index"] for r in report["rows"]] == [i for i in range(48) if i != 17]
        errors = report["errors"]
    (error,) = errors
    assert error.pop("cohort_elapsed_ns") >= 0
    assert error == dict(stage=failed_stage, index=17, error="ReadError", detail="ReadError()",
                         cause="ConnectionResetError")


@pytest.mark.tier0
@pytest.mark.parametrize(("reason", "size"), [("stop", 14), ("length", 14), ("stop", 128)])
def test_one_incomplete_or_stopped_decode_invalidates_all_48_responses(reason, size):
    pd = runpy.run_path(str(TASK / "a3_pd.py"))
    _, items = pd["schedule"]("final", SEED)[1]
    rows = [row(item, i, 100) for i, item in enumerate(items)]
    p_log, d_log = receipts(rows)
    data = dict(rows=rows, start_ns=100, decode_start_ns=103, end_ns=rows[-1]["end_ns"],
                p_log=p_log, d_log=d_log, listeners=ENDPOINTS,
                counters=dict(local_compute=48, local_cache_hit=0, external_kv_transfer=144, generation=48 * 128))
    assert pd["validate"](data, items)["tokens"] == 48 * 128
    response = rows[17]["d"]
    choice = response["choices"][0]
    choice.update(finish_reason=reason, token_ids=choice["token_ids"][:size])
    response["usage"].update(completion_tokens=size, total_tokens=4 + size)
    data["counters"]["generation"] = 47 * 128 + size
    with pytest.raises(ValueError, match=rf"short or extraneous output at index 17: {size}/128 \({reason}\)"):
        pd["validate"](data, items)


@pytest.mark.tier0
@pytest.mark.parametrize("prefix", [
    "[You are an AI assistant. Here is how to answer the request.]",
    "  You are a helpful assistant.",
    "System: write a report",
    "<|im_start|>assistant",
])
def test_full_length_cannot_hide_a_leaked_role_header(prefix):
    pd = runpy.run_path(str(TASK / "a3_pd.py"))
    _, items = pd["schedule"]("final", SEED)[0]
    sample = row(items[0], 1, 100)
    choice = sample["d"]["choices"][0]
    original = choice["message"]["content"]
    choice["message"]["content"] = prefix + "\n" + original
    with pytest.raises(ValueError, match="unexpected role prefix at index 0"):
        pd["verify_payload"](sample)
    choice["message"]["content"] = "## City cycle networks\nA planning assistant can review " + original
    pd["verify_payload"](sample)


@pytest.mark.tier0
def test_quality_gate_accepts_stop_only_for_the_correct_answer():
    pd = runpy.run_path(str(TASK / "a3_pd.py"))
    _, items = pd["schedule"]("warm", WARM)[1]
    sample = row(items[0], 1, 100)
    pd["verify_payload"](sample)
    choice = sample["d"]["choices"][0]
    choice["finish_reason"] = "length"
    with pytest.raises(ValueError, match="incorrect answer"):
        pd["verify_payload"](sample)
    choice.update(finish_reason="stop", message={"content": "wrong"})
    with pytest.raises(ValueError, match="incorrect answer"):
        pd["verify_payload"](sample)


def make_record(root: Path, order="ABBA"):
    pd = runpy.run_path(str(TASK / "a3_pd.py"))
    root.mkdir()
    plan = dict(schema=1, host="codex", order=order, labels=["r1", "r2", "r3", "r4"], run=SESSION,
                host_sha256=put(root / "host.json", host()), leased_physical_cards=[3],
                seed_sha256=SHA(SEED.encode()), script_sha256=SHA((TASK / "a3_pd.py").read_bytes()),
                opened_ns=10**9, selected_ns=4*10**9, sealed_ns=5*10**9, selected_generation=1,
                selected_label="dev-d3", baseline_config=CONFIG, candidate_config=CANDIDATE,
                dev_seed_sha256=SHA(DEV.encode()), capture_sha256={})
    (root / "container.id").write_bytes(b"2" * 64)
    files = {"host.json": plan["host_sha256"], "p-0000.json": put(root / "p-0000.json", launch(CONFIG, True))}
    put(root / "d-0000.json", launch(CONFIG))
    put(root / "d-0001.json", launch(CANDIDATE))
    events = [dict(role="p", event="started", generation=0, pid=101, monotonic=.01)]
    producer = bytearray(HEADER, "utf-8")
    clock = 2 * 10**9
    serial = 0
    sequence = [("dev", "B"), *zip(plan["labels"], order, strict=True)]
    def measure(label, phase, seed):
        nonlocal clock, serial
        jobs = pd["schedule"](phase, seed)
        clock += 10
        folder = root / f"measure-{label}"
        folder.mkdir()
        info = dict(phase=phase, run=SESSION, label=label, generation=gen, started_ns=clock, config=config,
                    p_pid=101, plan_sha256=SHA(ENCODE(jobs)), script_sha256=plan["script_sha256"], passed=False, blocks=[])
        put(folder / "admission.json", info)
        count = 0
        for block, items in jobs:
            clock += 10**7
            directory = folder / block
            directory.mkdir()
            rows = [row(item, serial + i, clock) for i, item in enumerate(items)]
            serial += len(rows)
            p, d = receipts(rows)
            data = dict(rows=rows, start_ns=clock, decode_start_ns=clock+3, end_ns=clock+5_000_003,
                        p_log=p, d_log=d, listeners=ENDPOINTS,
                        offsets={"p": append_log(producer, p), "d": append_log(consumer, d)},
                        counters=dict(local_compute=len(rows), local_cache_hit=0,
                                      external_kv_transfer=len(rows)*3,
                                      generation=sum(r["d"]["usage"]["completion_tokens"] for r in rows)))
            put(directory / "evidence.json", data)
            put(directory / "responses.json", dict(errors=[], rows=rows))
            for side, total in (("before", count), ("after", count+len(rows))):
                warm = min(total, 16) if phase == "warm" else 0
                answered = total - warm if phase == "warm" else 0
                put(directory / (side + "-status.json"), service)
                (directory / f"{side}.txt").write_bytes(metrics(total, False, warm, answered).encode("utf-8"))
                (directory / f"p-{side}.txt").write_bytes(metrics(total, True).encode("utf-8"))
            count += len(rows)
            info["blocks"].append(pd["validate"](data, items))
        clock += 10**7
        put(folder / "progress.json", info)
        totals = AUDIT["score"](info["blocks"], 1)
        if phase == "warm":
            totals = {k: totals[k] for k in ("tokens", "ns")}
        result = dict(info, passed=True, closed_ns=clock, **totals)
        digest = put(folder / "result.json", result)
        attempts.append(dict(phase=phase, label=label, passed=True, digest=digest,
                             tps=result.get("tps"), wall=result.get("pd_wall_tps"),
                             started=info["started_ns"], ended=clock))
        clock += 10
        return result

    for gen, (key, arm) in enumerate(sequence, start=1):
        final = key != "dev"
        if gen == 2:
            clock = 6 * 10**9
        config = CONFIG if arm == "A" else CANDIDATE
        service = status(gen, config)
        path = f"d-{gen:04d}.json"
        files_now = {**files, path: put(root / path, launch(config))}
        events.append(dict(role="d", event="started", generation=gen, pid=200 + gen, monotonic=clock / 1e9 + .01))
        meta = dict(run=SESSION, id=key, act="final" if final else "candidate", config=config)
        put(root / f"entry-{key}.json", dict(meta, seed=SEED if final else DEV, warm_seed=WARM,
                                              measurer=plan["script_sha256"], p_pid=101, until=10**12))
        attempts, captures = [], {}
        started = clock
        clock += 10**8
        ready = clock
        consumer = bytearray("".join(f"(Worker_DP{i}_EP{i} pid=1) INFO Graph capturing finished\n"
                                     for i in (0, 1)), "utf-8")
        measure(key + "-warm", "warm", WARM)
        if final:
            name = f"audit-{key}-before.json"
            captures[name] = put(root / name, capture(key, "before", service, files_now, clock))
            records = [measure(key, "final", SEED)]
            name = f"audit-{key}-after.json"
            captures[name] = put(root / name, capture(key, "after", service, files_now, clock))
            plan["capture_sha256"].update(captures)
        else:
            records = [measure(f"{key}-d{i}", "develop", DEV) for i in (1, 2, 3)]
        (root / f"d-{gen:04d}.log").write_bytes(consumer)
        clock += 10
        folder = root / f"race-{key}"
        folder.mkdir()
        totals = AUDIT["score"]([b for r in records for b in r["blocks"]], 1)
        put(folder / "result.json", dict(meta, passed=True, generation=gen, started_ns=started, ready_ns=ready,
                                          closed_ns=clock, label=records[-1]["label"], attempts=attempts,
                                          captures=captures, qa=12, **totals))
        clock += 10**8
    (root / "p-0000.log").write_bytes(producer)
    (root / "events.jsonl").write_bytes("".join(json.dumps(e) + "\n" for e in events).encode("utf-8"))
    return plan


@pytest.mark.tier1
@pytest.mark.parametrize("order", ["ABBA", "BAAB"])
def test_recompute_both_orders_and_protect_raw_files(tmp_path, order):
    root = tmp_path.resolve() / SESSION
    plan = make_record(root, order)
    result = AUDIT["audit"](root, plan, SEED)
    assert result["ratio"] == result["pd_wall_ratio"] == 1
    assert result["quality_requests"] == 60 and result["development"]["tokens"] == 3 * 80 * 128
    assert result["baseline"]["tokens"] == result["candidate"]["tokens"] == 2 * 240 * 128
    assert [r["matching_output_blocks"] for r in result["pairs"]] == [6, 6]
    assert result["rounds"][0]["blocks"][0]["kv_bytes"] == 8000
    assert result["rounds"][0]["tps"] > result["rounds"][0]["pd_wall_tps"]
    with pytest.raises(ValueError, match="continuous"):
        AUDIT["audit"](root, dict(plan, sealed_ns=plan["opened_ns"] + AUDIT["WINDOW"] + 1), SEED)
    with pytest.raises(ValueError, match="split"):
        AUDIT["audit"](root, plan, SEED + "-dev")
    with pytest.raises(ValueError, match="capture"):
        AUDIT["audit"](root, dict(plan, capture_sha256={}), SEED)
    with pytest.raises(ValueError, match="differ"):
        AUDIT["audit"](root, dict(plan, order=order.translate(str.maketrans("AB", "BA"))), SEED)
    with pytest.raises(ValueError, match="order|pair"):
        AUDIT["audit"](root, dict(plan, order="ABAB"), SEED)
    paths = [
        ("audit-r1-before.json", b"{}", "digest"),
        ("measure-r1/block0/responses.json", b'{"errors":[],"rows":[]}', "response"),
        ("measure-r1/block0/before.txt", b"", "metric"),
        ("measure-r1/block0/after.txt", b"", "metric"),
        ("measure-dev-d3/dev0/p-after.txt", b"", "metric"),
        ("measure-dev-d1/dev1/after.txt", b"", "metric"),
        ("measure-r1-warm/quality/responses.json", b'{"errors":[],"rows":[]}', "response"),
        ("measure-r1/block0/after-status.json", ENCODE(status(0, CONFIG)), "generation"),
        ("measure-r1/block0/p-before.txt", b"", "metric"),
        ("measure-r1/block0/p-after.txt", b"", "metric"),
    ]
    for relative, modified, pattern in paths:
        path = root / relative
        original = path.read_bytes()
        path.write_bytes(modified)
        with pytest.raises(ValueError, match=pattern):
            AUDIT["audit"](root, plan, SEED)
        path.write_bytes(original)
    path = root / "d-0002.log"
    original = path.read_bytes()
    for modified in (original.replace(b"4000 bytes", b"5000 bytes"), original.replace(b"\n", b"\r\n")):
        path.write_bytes(modified)
        with pytest.raises(ValueError, match="log bytes differ"):
            AUDIT["audit"](root, plan, SEED)


@pytest.mark.tier1
def test_private_plan_cli_rejects_substituted_seed_and_hidden_worker_attempt(tmp_path, monkeypatch):
    root = tmp_path.resolve() / SESSION
    plan = make_record(root)
    path = root.parent / "private.json"
    output = root.parent / "summary.json"
    monkeypatch.setattr(sys, "argv", ["a3_audit.py", "--root", str(root), "--plan", str(path),
                                      "--seed", SEED, "--output", str(output)])
    put(path, dict(plan, dev_seed_sha256=plan["seed_sha256"]))
    with pytest.raises(SystemExit, match="2"):
        AUDIT["main"]()
    assert not output.exists()
    put(path, plan)
    assert AUDIT["main"]() == 0
    assert json.loads(output.read_bytes())["plan_sha256"] == SHA(ENCODE(plan))
    result = root / "race-dev/result.json"
    edited = json.loads(result.read_bytes())
    edited["attempts"].pop()
    put(result, edited)
    with pytest.raises(ValueError, match="omitted"):
        AUDIT["audit"](root, plan, SEED)


@pytest.mark.tier1
def test_no_replacement_of_selected_or_sealed_attempts(tmp_path):
    root = tmp_path.resolve() / SESSION
    plan = make_record(root)
    with pytest.raises(ValueError, match="generation"):
        AUDIT["audit"](root, dict(plan, selected_generation=0), SEED)
    with pytest.raises(ValueError, match="selection"):
        AUDIT["audit"](root, dict(plan, selected_label="r1"), SEED)
    with pytest.raises(ValueError, match="outside measured lease"):
        AUDIT["audit"](root, dict(plan, selected_ns=2 * 10**9), SEED)
    with pytest.raises(ValueError, match="fresh Decode"):
        AUDIT["audit"](root, dict(plan, sealed_ns=7 * 10**9), SEED)
    extra = root / "measure-failed"
    extra.mkdir()
    put(extra / "admission.json", dict(phase="final"))
    with pytest.raises(ValueError, match="omitted"):
        AUDIT["audit"](root, plan, SEED)


@pytest.mark.tier1
def test_fixed_producer_no_reused_lease_and_no_unrecorded_decode_changes(tmp_path):
    root = tmp_path.resolve() / SESSION
    plan = make_record(root)
    path = "audit-r1-after.json"
    receipt = json.loads((root / path).read_bytes())
    original = plan["capture_sha256"][path]
    for change, reason in (
        (dict(boot_id="different"), "lease"),
        (dict(leases={str(k): {"host": 100, "container": 2} for k in range(4, 8)}), "lease"),
        (dict(files={}), "rebuilt command"),
    ):
        plan["capture_sha256"][path] = put(root / path, {**receipt, **change})
        with pytest.raises(ValueError, match=reason):
            AUDIT["audit"](root, plan, SEED)
    plan["capture_sha256"][path] = put(root / path, receipt)
    assert plan["capture_sha256"][path] == original
    selected = root / "d-0001.json"
    record = json.loads(selected.read_bytes())
    record["args"].append("--new-option")
    put(selected, record)
    with pytest.raises(ValueError, match="fixed setting"):
        AUDIT["audit"](root, plan, SEED)


@pytest.mark.tier0
def test_reject_disguised_transfer_failures_and_do_not_multiply_group_bytes():
    rows = [row({}, index, 100) for index in range(3)]
    p, d = receipts(rows)
    verify = AUDIT["transfer_bytes"]
    assert verify(rows, p, d, HEADER) == 8000
    for corrupt in (
        d + d, d.splitlines()[0], d.replace(ENDPOINTS[0], "127.0.0.1:13333"),
        d.replace("-22222222", "-99999999", 1), d.replace("4000 bytes", "0 bytes"),
    ):
        with pytest.raises(ValueError):
            verify(rows, p, corrupt, HEADER)
    with pytest.raises(ValueError):
        verify(rows, p.replace("free of 2", "free of 4"), d, HEADER)
    rows[0]["d_start_ns"] += 120 * 10**9
    with pytest.raises(ValueError, match="producer lease"):
        verify(rows, p, d, HEADER)


@pytest.mark.tier0
def test_earlier_partial_dispatch_or_extra_marker_tokens_invalidate_score():
    rows = [row({}, k, 100) for k in range(3)]
    data = dict(rows=rows, decode_start_ns=103, start_ns=100)
    ids = [r["d"]["choices"][0]["token_ids"] for r in rows]
    block = dict(tokens=384, token_sha256=SHA(ENCODE(ids)), ns=5_000_000, pd_wall_ns=5_000_003,
                 count=3, prompt_bridge=3, prompt_replayed=0, prompt_remote=9, kv_bytes=8000)
    check = AUDIT["recompute_block"]
    check(data, block, 8000)
    with pytest.raises(ValueError, match="block totals"):
        check(data, dict(block, tokens=387), 8000)
    with pytest.raises(ValueError, match="block totals"):
        check(data, dict(block, ns=4_999_999), 8000)
    rows[1]["d_start_ns"] = 102
    with pytest.raises(ValueError, match="before every producer"):
        check(data, block, 8000)


@pytest.mark.tier0
def test_only_the_sfa_boundary_token_can_run_on_d():
    rows = [row({}, 1, 1)]
    deltas = AUDIT["deltas"]
    check = AUDIT["check_metrics"]
    p = deltas(metrics(0, True), metrics(1, True), 1)
    d = deltas(metrics(0, False), metrics(1, False), 2)
    check(p, d, rows)
    for edited in (dict(d, external_kv_transfer=2, local_compute=2),
                   dict(d, generation_tokens_total=129), dict(d, local_cache_hit=1)):
        with pytest.raises(ValueError, match="consumer"):
            check(p, edited, rows)
    with pytest.raises(ValueError, match="producer"):
        check(dict(p, local_compute=1), d, rows)
    with pytest.raises(ValueError, match="reset"):
        deltas(metrics(2, False), metrics(1, False), 2)


@pytest.mark.tier0
def test_lease_chips_processes_and_driver_must_agree():
    original = capture("r1", "before", status(1, CONFIG), {}, 9)
    check = AUDIT["check_capture"]
    check(original, host(), 3)
    for key, value in (
        ("leases", {}), ("network", "host"), ("firmware", {}), ("devices", [4, 5, 6]),
        ("container_smi", original["container_smi"].replace("26.1.1", "26.2.0")),
        ("host_smi", original["host_smi"].replace("OK", "Alarm", 1)),
        ("container_smi", original["container_smi"].replace("VLLMWorker_DP", "other", 1)),
    ):
        with pytest.raises(ValueError):
            check(dict(original, **{key: value}), host(), 3)
    with pytest.raises(ValueError, match="physical"):
        check(original, host(), 2)


@pytest.mark.tier0
def test_counterbalanced_pooled_tps_and_first_token_exclusion():
    first = dict(tokens=10, ns=100, pd_wall_ns=200, token_sha256="a", schedule_sha256="s")
    last = dict(first, ns=400, pd_wall_ns=600)
    score = AUDIT["score"]([first, last], 2)
    assert score["tps"] == 20 * 1e9 / 500 / 2
    assert score["pd_wall_tps"] == 20 * 1e9 / 800 / 2
    a = dict(label="a", blocks=[first] * 6, ns=600)
    b = dict(label="b", blocks=[last] * 6, ns=2400)
    result = AUDIT["compare"]([a, b, b, a], "ABBA", 1)
    assert result["ratio"] == .25
    changed = copy.deepcopy(b)
    changed["blocks"][0]["schedule_sha256"] = "another"
    with pytest.raises(ValueError, match="unpaired"):
        AUDIT["compare"]([a, changed, b, a], "ABBA", 1)
