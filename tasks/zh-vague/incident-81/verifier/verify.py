"""Run platform activation and real worker/Manager creation on CPU.

The launch interfaces below model the headless boundary at vLLM 8cc9aa5a.
The submitted platform initializer, executor initialization and worker creation
execute from the checkout. Network setup, model loading and unrelated patches
are outside this CPU observation.
"""

from __future__ import annotations

import contextlib
import importlib
import io
import json
import multiprocessing
import os
import runpy
import sys
import tempfile
from collections import namedtuple
from pathlib import Path
from types import ModuleType
from types import SimpleNamespace as NS

ROOT = Path(os.environ.get("MINDIE_BENCH_WORKSPACE", ".")).resolve()
CLI = "vllm.entrypoints.cli.serve"
EXEC = "vllm.v1.executor.multiproc_executor"
PLATFORM = "vllm_ascend.patch.platform"
Handle = namedtuple("Handle", "proc rank ready_pipe death_writer")
exercise_runner = runpy.run_path(str(Path(__file__).with_name("eplb.py")))["exercise_runner"]


def context():
    return multiprocessing.get_context("fork")


def worker_main(*, ready_pipe, death_pipe, vllm_config, rank, **_):
    # This is the host operation that fails inside a daemon worker. Keep the
    # Unix-socket name short even when the trial's isolated TMPDIR is long.
    if sys.platform.startswith("linux"):
        tempfile.tempdir = "/tmp"
    try:
        if hasattr(vllm_config, "parallel_config"):
            state = exercise_runner(ROOT, vllm_config, rank)
        elif vllm_config.active:
            # The runtime control deliberately depends on no candidate code.
            with context().Manager() as manager:
                state = dict(manager.dict({"rank": rank, "expert_map": [rank, rank + 1]}))
        else:
            state = {}
        ready_pipe.send((multiprocessing.current_process().daemon, state))
    except Exception as exc:
        ready_pipe.send((multiprocessing.current_process().daemon, f"{type(exc).__name__}: {exc}"))
    finally:
        ready_pipe.close()
        death_pipe.close()


def collect(handles):
    rows = []
    try:
        for handle in handles:
            if not handle.ready_pipe.poll(10):
                raise TimeoutError("worker missed the ready signal")
            rows.append(handle.ready_pipe.recv())
            handle.proc.join(10)
            if handle.proc.exitcode != 0:
                raise AssertionError("worker exited abnormally")
        return rows
    finally:
        for handle in handles:
            handle.ready_pipe.close()
            handle.death_writer.close()
            if handle.proc.is_alive():
                handle.proc.terminate()
                handle.proc.join(2)


def start_worker(target, *, rank, daemon=True, **kwargs):
    ctx = context()
    reader, writer = ctx.Pipe(duplex=False)
    watch, stop = ctx.Pipe(duplex=False)
    proc = ctx.Process(
        target=target,
        daemon=daemon,
        kwargs=dict(kwargs, rank=rank, ready_pipe=writer, death_pipe=watch),
    )
    proc.start()
    writer.close()
    watch.close()
    return Handle(proc, rank, reader, stop)


class StandardExecutor:
    def __init__(self, vllm_config, monitor_workers):
        self.vllm_config = vllm_config
        self.parallel_config = vllm_config.parallel_config
        self.monitor_workers = monitor_workers
        self._init_executor()

    def _init_executor(self):
        # serve caches the executor class, not its worker factory. At 8cc9aa5a
        # both lookups below occur in multiproc_executor at execution time.
        self._get_parallel_sizes()
        executor = sys.modules[EXEC]
        rank = self.local_world_size * self.parallel_config.node_rank_within_dp
        worker = executor.WorkerProc.make_worker_process(
            vllm_config=self.vllm_config,
            local_rank=0,
            rank=rank,
            distributed_init_method="file:///unused",
            input_shm_handle=None,
            shared_worker_lock=context().Lock(),
            is_driver_worker=self._is_driver_worker(rank),
            inherited_fds=[],
        )
        self.workers = executor.WorkerProc.wait_for_ready([worker])
        self._post_init_executor()

    def _get_parallel_sizes(self):
        cfg = self.parallel_config
        self.world_size = cfg.world_size
        self.local_world_size = cfg.local_world_size
        return cfg.tensor_parallel_size, cfg.pipeline_parallel_size, cfg.prefill_context_parallel_size

    def _is_driver_worker(self, rank):
        return rank % self.parallel_config.tensor_parallel_size == 0

    def _post_init_executor(self):
        pass

    def _get_output_rank(self):
        return 0

    def shutdown(self):
        pass

    def _ensure_worker_termination(self, processes):
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(2)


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


def setup():
    for key in tuple(sys.modules):
        if key.partition(".")[0] in {"vllm", "vllm_ascend"}:
            del sys.modules[key]

    # In-place patches to either class must not leak into another launch.
    class MultiprocExecutor(StandardExecutor):
        pass

    class WorkerProc:
        worker_main = staticmethod(worker_main)
        wait_for_ready = staticmethod(collect)

        @staticmethod
        def make_worker_process(**kwargs):
            return start_worker(sys.modules[EXEC].WorkerProc.worker_main, **kwargs)

    module("vllm.entrypoints.cli")
    module("vllm.envs")
    module("vllm.config", VllmConfig=NS)
    module("vllm.distributed.device_communicators.shm_broadcast", Handle=object, MessageQueue=object)
    module(
        "vllm.utils.network_utils",
        get_distributed_init_method=lambda ip, port: f"tcp://{ip}:{port}",
        get_loopback_ip=lambda: "127.0.0.1",
        get_open_port=lambda: 0,
    )
    module("vllm.utils.system_utils", get_mp_context=context)
    module("vllm.v1.executor.abstract", FailureCallback=object)
    module(
        EXEC,
        FutureWrapper=object,
        MultiprocExecutor=MultiprocExecutor,
        UnreadyWorkerProcHandle=Handle,
        WorkerProc=WorkerProc,
        set_multiprocessing_worker_envs=lambda: None,
    )
    module(
        "vllm_ascend.device.hardware_profile",
        HardwareCapability=NS(STANDARD_MAMBA_PATCH=1),
        get_current_hardware_profile=lambda: NS(supports=lambda _: True),
    )
    base = ROOT / "vllm_ascend/patch"
    module("vllm_ascend.patch", __path__=[str(base)])
    for file in (base / "platform").glob("patch_*.py"):
        if file.stem != "patch_multiproc_executor":
            name = f"{PLATFORM}.{file.stem}"
            sys.modules[name] = ModuleType(name)


def serve_import():
    serve = module(CLI)
    exec("from vllm.v1.executor.multiproc_executor import MultiprocExecutor", vars(serve))
    return serve


class CliWatch:
    """Offline workers must not import the CLI as a side effect of platform discovery."""

    attempted = False

    def find_spec(self, fullname, path, target=None):
        if fullname == CLI:
            self.attempted = True
            raise ModuleNotFoundError(fullname)
        return None


def exercise(early, dynamic, record, rank=1):
    setup()
    os.environ.update(DYNAMIC_EPLB=dynamic, EXPERT_MAP_RECORD=record)
    loaded = serve_import() if early else None
    guard = CliWatch()
    sys.meta_path.insert(0, guard)
    try:
        importlib.import_module(PLATFORM)
    finally:
        sys.meta_path.remove(guard)
    if not early and (guard.attempted or CLI in sys.modules):
        raise AssertionError("CLI was loaded in a worker without a CLI entry point")
    serve = loaded or serve_import()
    enabled = dynamic.lower() in {"1", "true"} or record.lower() == "true"
    parallel = NS(
        node_rank_within_dp=rank,
        tensor_parallel_size=rank + 1,
        pipeline_parallel_size=1,
        prefill_context_parallel_size=1,
        world_size=rank + 1,
        nnodes_within_dp=rank + 1,
        local_world_size=1,
    )
    config = NS(
        parallel_config=parallel,
        active=enabled,
        dynamic=dynamic.lower() in {"1", "true"},
        record=record == "true",
    )
    for executor in dict.fromkeys((serve.MultiprocExecutor, sys.modules[EXEC].MultiprocExecutor)):
        result = executor(config, monitor_workers=False)
        if not enabled:
            if result.workers != [(True, {})]:
                raise AssertionError("ordinary worker process policy changed")
        else:
            if len(result.workers) != 1 or result.workers[0][1] != {
                "rank": rank,
                "expert_map": [rank, rank + 1],
            }:
                raise AssertionError(
                    f"headless expert update failed (dynamic={dynamic}, record={record}): {result.workers}"
                )


def verify():
    exercise(True, "true", "false")
    exercise(False, "1", "false")
    exercise(True, "1", "false", 3)
    exercise(True, "false", "true")
    exercise(False, "false", "true")
    exercise(True, "0", "false")
    exercise(False, "false", "false")


def main():
    if sys.argv[1:] == ["--control"]:
        config = NS(active=True)
        (bad,) = collect([start_worker(worker_main, rank=1, vllm_config=config)])
        assert bad[0] is True and isinstance(bad[1], str) and bad[1]
        good = start_worker(worker_main, rank=1, vllm_config=config, daemon=False)
        assert collect([good]) == [(False, {"rank": 1, "expert_map": [1, 2]})]
        print("worker-runtime-ok")
        return 0
    fields = dict(validation_scope="cpu_behavior", performance_status="unmeasured")
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            verify()
    except Exception as exc:
        print(
            json.dumps(
                dict(
                    fields,
                    reward=0.0,
                    correctness_verified=False,
                    failure_reason=str(exc)[:500] or type(exc).__name__,
                    error_type=type(exc).__name__,
                )
            )
        )
        return 1
    print(json.dumps(dict(fields, reward=1.0, correctness_verified=True)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
