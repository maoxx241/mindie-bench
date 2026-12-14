"""Exercise the submitted Mooncake V2 control path using a local message transport.

No networking, collective, device or model is initialized. Each scenario runs
in a short-lived child so a blocked receive or unbounded shutdown cannot stall
another scenario. The loaded facades, schedulers and threads are production code.
"""

from __future__ import annotations

import gc
import importlib
import json
import logging
import os
import queue
import subprocess
import sys
import threading
import time
import weakref
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType
from types import SimpleNamespace as NS

ROOT = Path(os.environ.get("MINDIE_BENCH_WORKSPACE", ".")).resolve()
MOON = "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake"
BASE = "vllm.distributed.kv_transfer.kv_connector"


class Ticket(str):
    """Weak-referenceable request id, with normal str equality and hashing."""

    def __str__(self):
        # Keep the weak reference attached through the normal message decoder.
        return self


class Channel:
    def __init__(self, wire):
        self.wire = wire
        self.owner = threading.get_ident()
        self.closers = []

    def close(self, linger=0):
        self.closers.append(threading.get_ident())

    destroy = close
    term = close

    def setsockopt(self, *args):
        pass

    def send(self, data):
        assert data[0] == b"done_recving_msg"
        self.ticket = data[1]
        self.wire.sent.append(self.ticket)

    def recv(self):
        if self.ticket == "unreachable":
            # The real socket helpers decide how often to retry this failure.
            time.sleep(0.02)
            raise OSError("peer unavailable")
        return b"ACK"


class Wire:
    """Queue-backed ROUTER handshake and REQ delivery, including a failed peer."""

    def __init__(self):
        self.inbox = queue.Queue()
        self.replies = queue.Queue()
        self.resources = []
        self.sent = []

    def acquire(self, **kwargs):
        channel = Channel(self)
        self.resources.append(channel)
        return channel

    @contextmanager
    def listen(self, *args):
        channel = self.acquire()
        channel.recv_multipart = lambda: self.inbox.get(timeout=0.03)
        channel.send_multipart = self.replies.put
        try:
            yield channel
        finally:
            channel.close()

    def ask(self, *payload):
        self.inbox.put([b"requester", b"", payload])
        response = self.replies.get(timeout=2)
        assert tuple(response[:2]) == (b"requester", b""), "wrong routing identity"
        return response[2]

    def check_closed(self):
        assert self.resources, "no control channel was opened"
        for channel in self.resources:
            assert channel.closers == [channel.owner], "resource leaked or closed outside its owner"


def module(name, **exports):
    if name not in sys.modules:
        entry = ModuleType(name)
        entry.__path__ = []
        sys.modules[name] = entry
        parent, _, leaf = name.rpartition(".")
        if parent:
            setattr(module(parent), leaf, entry)
    vars(sys.modules[name]).update(exports)
    return sys.modules[name]


class Base:
    def __init__(self, *args):
        pass

    def shutdown(self):
        pass


def install(wire):
    # Bind external interfaces while keeping scheduler and helper code under test.
    logger = logging.getLogger("control")
    logger.disabled = True
    module("vllm.logger", logger=logger)
    module("vllm.config", VllmConfig=NS)
    module("vllm.envs", VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT=600)
    module("vllm.utils.math_utils", cdiv=lambda a, b: -(-a // b))
    module(
        "vllm.utils.network_utils",
        get_ip=lambda: "local",
        make_zmq_socket=wire.acquire,
        make_zmq_path=lambda protocol, host, port: f"{protocol}://{host}:{port}",
    )
    module("vllm.v1.core.sched.output", SchedulerOutput=NS)
    module("vllm.v1.outputs", KVConnectorOutput=NS)
    module("vllm.v1.request", RequestStatus=NS(FINISHED_LENGTH_CAPPED="capped"))
    module(
        "vllm.v1.kv_cache_interface",
        MambaSpec=Base,
        SlidingWindowSpec=Base,
        UniformTypeKVCacheSpecs=Base,
    )
    module(BASE + ".utils", BlockIds=tuple, EngineId=str)
    module(
        BASE + ".v1.base",
        KVConnectorBase_V1=Base,
        SupportsHMA=type("HMA", (), {}),
        KVConnectorHandshakeMetadata=NS,
        KVConnectorMetadata=NS,
        KVConnectorRole=NS(SCHEDULER=1, WORKER=2),
        KVConnectorTransferResults=NS,
    )
    module(
        BASE + ".v1.metrics",
        KVConnectorPromMetrics=NS,
        KVConnectorStats=NS,
        PromMetric=NS,
        PromMetricT=NS,
    )
    module(
        "vllm_ascend.ascend_config",
        init_ascend_config=lambda _: None,
        get_ascend_config=lambda: NS(kvpp_config=NS(size=1)),
    )
    module("vllm_ascend.core.kv_cache_interface", is_circular_kv_cache_spec=lambda _: False)
    module("vllm_ascend.distributed.kv_transfer.utils.utils", RegisterRegions=NS, tensor_storage_key=id)
    module("vllm_ascend.utils", get_kv_cache_tensor_layers=lambda _: ())
    module("torch", Tensor=object)
    module(
        "zmq", Context=wire.acquire, Socket=Channel, Again=queue.Empty, ZMQError=OSError,
        ROUTER=1, REQ=2, SNDTIMEO=3, RCVTIMEO=4,
    )
    # Pass decoded tuples across the queue. The wire format is outside this test.
    module(
        "msgspec.msgpack",
        Encoder=lambda: NS(encode=lambda msg: msg),
        Decoder=lambda **kw: NS(decode=lambda msg: msg),
    )
    module(MOON, __path__=[str(ROOT.joinpath(*MOON.split(".")))])
    module(MOON + ".base_worker", MooncakeBaseConnectorWorker=Base)
    module(MOON + ".pull_worker", MooncakePullConnectorWorker=Base)
    module(
        MOON + ".metadata",
        MooncakeConnectorMetadata=NS,
        MooncakePCPTransferMetadata=NS,
        MooncakePPTransferMetadata=NS,
        MooncakeTPTransferMetadata=NS,
        MooncakeTransferMetadata=NS,
        MooncakeTransferMetadataGroups=NS,
    )
    # Keep the submitted send/receive helpers, including their actual calling
    # conventions, retry policy and error handling. Only bind the local listener.
    transport = importlib.import_module(MOON + ".utils")
    transport.zmq_ctx = wire.listen
    module(MOON + ".stats", MooncakeKVConnectorStats=NS, MooncakePromMetrics=NS)
    return importlib.import_module(MOON + ".connector").MooncakeConnector


def start(producer):
    wire = Wire()
    cls = install(wire)
    config = NS(
        kv_transfer_config=NS(
            engine_id="local", kv_port=7050, is_kv_producer=producer, is_kv_consumer=not producer
        ),
        parallel_config=NS(
            data_parallel_size=1,
            data_parallel_rank=0,
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
        ),
        model_config=NS(),
        cache_config=NS(block_size=16),
        speculative_config=None,
    )
    connector = cls(config, 1, NS(kv_cache_groups=[NS(kv_cache_spec=NS(block_size=16))]))
    if producer:
        metadata = NS(
            engine_id="local",
            block_size=16,
            num_blocks=512,
            layer_names=["layer.0"],
            group_indices=[0],
            layer_block_sizes=[16],
            block_strides=[[128]],
            block_lens=[[128]],
            block_shapes=[[(1, 16, 4)]],
            block_size_scales=[[1]],
            kv_caches_base_addr=[[4096]],
            local_ip="local",
            te_rpc_port=7051,
            handshake_port=7052,
        )
        connector.set_xfer_handshake_metadata_pp_aware({0: metadata})
    return connector, wire


def submit(connector, ticket):
    request = NS(
        request_id=ticket,
        status="capped",
        prompt_token_ids=[1, 2, 3],
        output_token_ids=[4],
        kv_transfer_params={"do_remote_decode": True},
    )
    delayed, params = connector.request_finished(request, [9])
    assert delayed and params["remote_request_id"] == ticket, (
        "producer released the blocks before transfer"
    )


def drain(connector):
    output = NS(finished_recving=None, finished_sending={"existing"})
    connector.update_connector_output(output)
    assert "existing" in output.finished_sending, "another contributor's completion was dropped"
    return output.finished_sending - {"existing"}


def retention():
    connector, wire = start(True)

    def finish(i):
        name = Ticket(f"q{i}")
        submit(connector, name)
        assert wire.ask(b"done_recving_msg", name) == b"ACK"
        assert drain(connector) == {name}, "expected exactly one completion"
        assert not drain(connector), "completion reported twice"
        return weakref.ref(name)

    refs = [finish(i) for i in range(128)]
    # Advance the control loop beyond the last decoded frame. Duplicate and
    # stale notifications are exercised independently from normal retirement.
    assert wire.ask(b"get_meta_msg").engine_id == "local"
    gc.collect()
    kept = sum(ref() is not None for ref in refs)
    assert kept == 0, f"{kept} completed requests remain reachable after draining"
    connector.shutdown()


def control_messages():
    connector, wire = start(True)
    assert wire.ask(b"get_meta_msg").engine_id == "local"

    def done(rid):
        assert wire.ask(b"done_recving_msg", rid) == b"ACK", "missing completion acknowledgement"

    done("late")
    assert not drain(connector)
    submit(connector, "late")
    submit(connector, "current")
    assert not drain(connector), "a stale message released a new request"
    done("current")
    assert drain(connector) == {"current"}
    done("current")
    assert not drain(connector)
    done("late")
    assert drain(connector) == {"late"}
    sender = connector.connector_scheduler._sending_thread
    sender.add_delayed_request("expired", time.time() - 3600)
    assert drain(connector) == {"expired"}
    done("expired")
    assert not drain(connector), "timed-out request completed twice"
    connector.shutdown()


def receive(connector, ticket, tokens=0):
    params = dict(
        do_remote_prefill=True,
        remote_block_ids=[[0]],
        remote_engine_id="peer",
        remote_host="offline" if ticket == "unreachable" else "source",
        remote_port=7050,
        remote_request_id=ticket,
    )
    request = NS(request_id=Ticket("local-" + ticket), kv_transfer_params=params)
    blocks = NS(get_block_ids=lambda: ([9],), get_unhashed_block_ids_all_groups=lambda: ([9],))
    connector.update_state_after_alloc(request, blocks, tokens)
    return weakref.ref(request.request_id)


def delivery():
    connector, wire = start(False)
    receive(connector, "unreachable")
    receive(connector, "fast")
    receive(connector, "batched", tokens=3)
    connector.update_connector_output(
        NS(finished_recving=["local-batched"], failed_recving=set(), finished_sending=None)
    )
    receiver = connector.connector_scheduler._recving_thread
    pending = receiver.request_queue
    with pending.all_tasks_done:
        assert pending.all_tasks_done.wait_for(lambda: pending.unfinished_tasks == 0, timeout=2), (
            "unreachable peer kept the completion queue active"
        )
    assert "unreachable" in wire.sent, "failed endpoint was skipped"
    successful = [ticket for ticket in wire.sent if ticket != "unreachable"]
    assert sorted(successful) == ["batched", "fast"], f"missing or duplicate deliveries: {successful!r}"
    assert receiver.is_alive(), "completion worker stopped on a failed endpoint"
    receive(connector, "later")
    with pending.all_tasks_done:
        assert pending.all_tasks_done.wait_for(lambda: pending.unfinished_tasks == 0, timeout=2)
    assert wire.sent[-1:] == ["later"] and wire.sent.count("later") == 1, "worker stopped delivering"
    connector.shutdown()
    assert not receiver.is_alive(), "idle consumer survived shutdown"
    wire.check_closed()


def retirement():
    connector, wire = start(True)
    sender = connector.connector_scheduler._sending_thread
    ticket = Ticket("pending")
    pending = weakref.ref(ticket)
    submit(connector, ticket)
    del ticket
    assert not drain(connector), "pending transfer was released early"
    connector.shutdown()
    connector.shutdown()
    assert not sender.is_alive(), "idle producer survived shutdown"
    # The connector stays alive. An implementation can release its scheduler
    # instead of clearing individual maps. Do not pin it or call it after close.
    del sender
    gc.collect()
    assert pending() is None, "unreleased pending producer work"
    wire.check_closed()


def consumer_retirement():
    connector, _ = start(False)
    receiver = connector.connector_scheduler._recving_thread
    ticket = Ticket("pending")
    remote_id = weakref.ref(ticket)
    local_id = receive(connector, ticket, tokens=4)
    del ticket
    connector.shutdown()
    connector.shutdown()
    assert not receiver.is_alive(), "idle completion worker survived shutdown"
    assert not receiver.request_queue.unfinished_tasks
    del receiver
    gc.collect()
    assert local_id() is None and remote_id() is None, "consumer retained request state after retirement"


def control():
    ticket = Ticket("probe")
    ref = weakref.ref(ticket)
    assert ref() is ticket
    del ticket
    gc.collect()
    assert ref() is None
    signal = threading.Event()
    thread = threading.Thread(target=signal.set, daemon=True)
    thread.start()
    thread.join(1)
    assert signal.is_set() and not thread.is_alive()


CASES = {
    "retention": retention,
    "messages": control_messages,
    "delivery": delivery,
    "producer": retirement,
    "consumer": consumer_retirement,
}


def bounded(name):
    cmd = [sys.executable, "-I", "-B", str(Path(__file__).resolve()), "--case", name]
    try:
        outcome = subprocess.run(cmd, timeout=6, capture_output=True, text=True)
    except subprocess.TimeoutExpired as exc:
        raise AssertionError(f"{name} made no progress before bounded shutdown") from exc
    if outcome.returncode or outcome.stdout.strip() != "passed":
        reason = outcome.stderr.strip().splitlines()[-1:] or ["incomplete observation"]
        raise AssertionError(f"{name}: {reason[0][:280]}")


def main():
    if sys.argv[1:] == ["--control"]:
        bounded("control")
        print("scheduler-runtime-ok")
        return 0
    if sys.argv[1:2] == ["--case"]:
        name = sys.argv[2]
        (control if name == "control" else CASES[name])()
        print("passed")
        return 0
    fields = dict(validation_scope="cpu_behavior", performance_status="unmeasured")
    failures = []
    for name in CASES:
        try:
            bounded(name)
        except AssertionError as exc:
            failures.append(str(exc))
    if failures:
        print(
            json.dumps(
                dict(
                    fields,
                    reward=0.0,
                    correctness_verified=False,
                    error_type="AssertionError",
                    failure_reason=" | ".join(failures),
                )
            )
        )
        return 1
    print(json.dumps(dict(fields, reward=1.0, correctness_verified=True)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
