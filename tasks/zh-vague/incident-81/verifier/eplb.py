"""Run the checkout's configuration, runner and planner process on the host.

The class definitions are executed intact. Bind only their Python dependencies
and a small CPU stand-in for each accelerator operation used during construction.
The terminal probe is a real queue exchange and a cross-process shared update.
"""

from __future__ import annotations

import ast
import contextlib
import dataclasses
import logging
import multiprocessing
import os
import sys
import tempfile
from types import ModuleType
from types import SimpleNamespace as NS

LOGGER = logging.getLogger("worker")
LOGGER.disabled = True
PLANNER = "vllm_ascend.eplb.core.eplb_worker"


def isolated_class(path, name, *, module_name=None, **dependencies):
    # Keep the complete class, including its original constructor, dispatch and
    # helper methods. Skip module-level accelerator discovery and tensor imports.
    tree = ast.parse(path.read_bytes(), filename=str(path))
    body = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            if all(item.name.partition(".")[0] in sys.stdlib_module_names for item in node.names):
                body.append(node)
        elif isinstance(node, ast.ImportFrom):
            if node.module == PLANNER or (node.module and node.module.partition(".")[0] in sys.stdlib_module_names):
                body.append(node)
        elif isinstance(node, ast.ClassDef):
            # The planner can delegate lifecycle or transport to other classes
            # in its module. Only substitute the injected device policy.
            if node.name == name or (module_name and node.name not in dependencies):
                body.append(node)
        elif module_name and isinstance(node, (ast.Assign, ast.AnnAssign)):
            try:
                ast.literal_eval(node.value)
            except (ValueError, TypeError):
                continue
            body.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name not in dependencies:
            if all(ast.unparse(d) in {"contextmanager", "contextlib.contextmanager"} for d in node.decorator_list):
                body.append(node)
    module = ast.Module(body=body, type_ignores=[])
    if module_name:
        # The submitted runner may import shared process helpers, including
        # aliases, from the planner. Keep that real Python module in this child.
        sys.modules[module_name] = ModuleType(module_name)
        namespace = vars(sys.modules[module_name])
    else:
        namespace = dict(__name__="__main__")
    namespace.update(__file__=str(path), logger=LOGGER, **dependencies)
    exec(compile(module, str(path), "exec"), namespace)
    return namespace[name]


def noop(*args, **kwargs):
    return None


class CpuBase:
    """The vLLM base constructor supplies configuration and buffer factories."""

    def __init__(self, cfg, device):
        self.device = device
        self.vllm_config = cfg
        self.parallel_config = cfg.parallel_config
        self.cache_config = cfg.cache_config
        self.model_config = cfg.model_config
        self.scheduler_config = cfg.scheduler_config
        self.speculative_config = cfg.speculative_config
        self.compilation_config = NS(cudagraph_capture_sizes=[], cudagraph_mode=None)
        self.dtype = self.offload_config = None
        self.uniform_decode_query_len = 1
        self.max_num_reqs = self.scheduler_config.max_num_seqs
        self.max_encoder_len = 0
        self.use_async_scheduling = self.is_pooling_model = False

    _make_buffer = staticmethod(noop)


class PlannerStep:
    """Only the device policy computation is replaced in the planner process."""

    def __init__(self, shared_dict, *args, **kwargs):
        self.state = shared_dict

    def do_update(self):
        rank = self.state["moe_load"]
        self.state["expert_map"] = [rank, rank + 1]
        return rank


def runner_class(src, ascend):
    isolated_class(src / "eplb/core/eplb_worker.py", "EplbProcess", module_name=PLANNER, EplbWorker=PlannerStep)
    torch = NS(
        int32=int,
        int64=int,
        empty=noop,
        zeros=lambda *a, **kw: NS(numpy=noop),
        inference_mode=lambda: lambda func: func,
    )
    return isolated_class(
        src / "worker/model_runner_v1.py",
        "NPUModelRunner",
        GPUModelRunner=CpuBase,
        torch=torch,
        PIN_MEMORY=False,
        _torch_cuda_wrapper=contextlib.nullcontext,
        CUDAGraphMode=NS(NONE=None),
        set_offloader=noop,
        create_offloader=noop,
        check_gdn_layer=noop,
        AscendSampler=object,
        get_ascend_config=lambda: ascend,
        is_score_encoder_cache_manager=noop,
        KVPPRuntime=object,
        enable_sfa=noop,
        model_uses_kpool_indexer=noop,
        get_attn_backend=lambda *a, **kw: object,
        AscendAttentionBackend=type("Attention", (), {}),
        AscendMLABackend=type("MLA", (), {}),
        get_dcp_group=lambda: NS(world_size=1, rank_in_group=0),
        enable_sfa_dcp_replicated_indexer=noop,
        get_c_env=noop,
        set_cos_and_sin=noop,
        set_mc2_tokens_capacity=noop,
        set_mc2_mask=noop,
        set_potential_max_tokens=noop,
        D2DExpertWeightLoader=object,
        EplbUpdator=noop,
        NPUInputBatch=noop,
        build_logitsprocs=noop,
        model_parallel_is_initialized=noop,
    )


def exercise_runner(root, cfg, rank):
    # This subprocess is isolated. Use the same explicit start method as the
    # outer worker even on interpreters that default to forkserver.
    multiprocessing.set_start_method("fork", force=True)
    src = root / "vllm_ascend"
    config = isolated_class(
        src / "ascend_config.py",
        "EplbConfig",
        config=dataclasses.dataclass,
        model_validator=lambda **kw: lambda fn: fn,
        StairConfig=object,
    )
    with tempfile.TemporaryDirectory() as tmp:
        settings = dict(dynamic_eplb=cfg.dynamic)
        if cfg.record:
            # Recording is requested by the configuration, not by the env
            # gate alone. Exercise the upstream conversion to dynamic EPLB.
            settings["expert_map_record_path"] = os.path.join(tmp, "map.json")
        cfg.additional_config = {"eplb_config": settings}
        eplb = config(**settings)
        eplb._validate_config()
        assert eplb.dynamic_eplb is cfg.active, "EPLB activation changed"
        ascend = NS(eplb_config=eplb, dump_config_path=None, sparse_kv_offload_config=NS(enabled=False))
        cfg.parallel_config.data_parallel_size = 1
        cfg.parallel_config.data_parallel_rank = 0
        cfg.parallel_config.cp_kv_cache_interleave_size = 1
        cfg.scheduler_config = NS(max_num_batched_tokens=16, max_num_seqs=2)
        cfg.model_config = NS(
            is_multimodal_model=False,
            use_mla=False,
            is_mm_prefix_lm=False,
            max_model_len=32,
            get_vocab_size=lambda: 512,
            logits_processors=[],
        )
        cfg.cache_config = NS(block_size=16, cache_dtype="auto")
        cfg.attention_config = NS(indexer_kv_dtype="auto")
        cfg.speculative_config = cfg.kv_transfer_config = None
        cls = runner_class(src, ascend)
        runner = cls.__new__(cls)
        try:
            cls.__init__(runner, cfg, "cpu")
            if not cfg.active:
                assert not multiprocessing.active_children(), "inactive runner started extra children"
                return {}
            assert runner.dynamic_eplb and runner.process.is_alive(), "planner failed to start"
            runner.shared_dict["moe_load"] = rank
            runner.eplb_process.planner_q.put(1)
            assert runner.eplb_process.block_update_q.get(timeout=3) == rank, "lost planner response"
            return dict(rank=rank, expert_map=runner.shared_dict["expert_map"])
        finally:
            # The probe owns the lifetime of the planner it just exercised.
            process = getattr(runner, "process", None)
            if process is not None and process.is_alive():
                process.terminate()
                process.join(2)
                assert not process.is_alive(), "planner failed to stop"
            manager = getattr(runner, "manager", None)
            if manager is not None:
                manager.shutdown()
            assert not multiprocessing.active_children(), "worker children survived shutdown"
