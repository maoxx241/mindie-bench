"""Replay MRv2 EPLB on CPU. Replace network transport, not the tested accounting."""

import builtins
import importlib
import json
import logging
import os
import secrets
import sys
import weakref
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType, SimpleNamespace

import torch

ROOT = Path(os.environ["MINDIE_BENCH_WORKSPACE"]).resolve()
STATE = "vllm_ascend.distributed.eplb"
MOE = "vllm_ascend.ops.fused_moe"
WORKER = "vllm_ascend.worker.v2"
TP = 2
EXPERTS = 128


@dataclass
class ForwardContext:
    """CPU subset of the mutable, per-forward vLLM context."""

    no_compile_layers: dict
    attn_metadata: dict | list[dict]
    slot_mapping: dict | list[dict]
    ubatch_slices: list | None = None
    is_padding: torch.Tensor | None = None
    all_moe_layers: list | None = None
    moe_layer_index: int = 0
    additional_kwargs: dict = field(default_factory=dict)


class ContextPool:
    """Exercise legal address reuse deterministically, without retaining the contexts."""

    def __init__(self):
        self.owners = []
        self.native_id = builtins.id

    def create(self, registry, spans=None, **extras):
        context = ForwardContext(
            no_compile_layers=registry,
            attn_metadata=[{} for _ in spans] if spans else {},
            slot_mapping=[{} for _ in spans] if spans else {},
            ubatch_slices=spans,
            additional_kwargs=extras,
        )
        for slot, owner in enumerate(self.owners):
            if owner() is None:
                self.owners[slot] = weakref.ref(context)
                break
        else:
            self.owners.append(weakref.ref(context))
        return context

    def identity(self, value, /):
        if type(value) is ForwardContext:
            for slot, owner in enumerate(self.owners):
                if owner() is value:
                    # Keep opaque integer identities disjoint from CPython's pointer range.
                    return 2 * (sys.maxsize + 1) + slot
        return self.native_id(value)


def provide(name, **symbols):
    parent, _, leaf = name.rpartition(".")
    if parent and parent not in sys.modules:
        provide(parent, __path__=[])
    module = ModuleType(name)
    module.__dict__.update(symbols)
    sys.modules[name] = module
    if parent:
        setattr(sys.modules[parent], leaf, module)


class UpstreamLayerState:
    """vLLM binds one row of the model-wide maps to each registered layer."""

    def set_layer_state(self, moe_layer_idx, expert_load_view, logical_to_physical_map, logical_replica_count):
        self.expert_load_view = expert_load_view[moe_layer_idx]
        self.logical_to_physical_map = logical_to_physical_map[moe_layer_idx]
        self.logical_replica_count = logical_replica_count[moe_layer_idx]


class UpstreamState:
    """vLLM's load-time tensor ownership, without a distributed worker."""

    def __init__(self, parallel_config, device):
        self.parallel_config = parallel_config
        self.device = device
        self.device_index = 0
        self.model_states = {}
        self.should_record_tensor = torch.tensor(True)

    def add_model(self, model, model_config, model_name=None):
        counts = [torch.tensor(0, dtype=torch.int32) for _ in range(self.parallel_config.num_ubatches)]
        loads = torch.arange(EXPERTS, dtype=torch.int32).repeat(len(model.moe_layers), 1)
        mapping = torch.arange(EXPERTS).repeat(len(model.moe_layers), 1).unsqueeze(-1)
        for i, layer in enumerate(model.moe_layers):
            layer.eplb_state.set_layer_state(i, loads, mapping, torch.ones_like(loads))
        self._propagate_shared_tensors(model, counts)
        self.model_states[model_config.compute_hash()] = SimpleNamespace(
            model=model,
            physical_to_logical_map=torch.arange(EXPERTS).repeat(len(model.moe_layers), 1),
            num_unpadded_tokens_tensors=counts,
        )

    def _propagate_shared_tensors(self, model, counts):
        for layer in model.moe_layers:
            layer.eplb_state.should_record_tensor = self.should_record_tensor
            layer.eplb_state.num_unpadded_tokens_tensors = counts

    def prepare_forward(self, model_config, num_unpadded_tokens, ubatch_slices=None):
        counts = self.model_states[model_config.compute_hash()].num_unpadded_tokens_tensors
        if ubatch_slices is None:
            counts[0].fill_(num_unpadded_tokens)
            return
        for count, span in zip(counts, ubatch_slices, strict=True):
            interval = span.token_slice
            count.fill_(max(0, min(num_unpadded_tokens, interval.stop) - interval.start))

    def step(self, **kwargs):
        pass

    def _should_record_current_step(self, *, log_stats):
        return True  # Sample each scheduled step. The real controller applies the phase filter.


def imports(runtime):
    for name in (
        "vllm_ascend", "vllm_ascend.distributed", STATE, "vllm_ascend.ops", MOE,
        "vllm_ascend.worker", WORKER,
    ):
        provide(name, __path__=[str(ROOT.joinpath(*name.split(".")))])
    runtime.context = None

    def current_context():
        assert runtime.context is not None, "Forward context is not set"
        return runtime.context

    provide("torch_npu")
    runtime.capturing = False
    torch.npu = SimpleNamespace(is_current_stream_capturing=lambda: runtime.capturing)
    runtime.config = SimpleNamespace(use_v2_model_runner=True, scheduler_config=SimpleNamespace(max_num_batched_tokens=4096))
    provide("vllm.config", get_current_vllm_config=lambda: runtime.config)
    provide("vllm.logger", logger=logging.getLogger("replay"))
    provide(
        "vllm.forward_context",
        ForwardContext=ForwardContext,
        get_forward_context=current_context,
        is_forward_context_available=lambda: runtime.context is not None,
    )
    provide("vllm.v1.worker.ubatching", dbo_current_ubatch_id=lambda: runtime.slot)
    provide("vllm.distributed", get_ep_group=lambda: runtime.ep, get_eplb_group=None)
    provide(
        "vllm.distributed.parallel_state",
        get_tensor_model_parallel_rank=lambda: runtime.rank % TP,
        get_tensor_model_parallel_world_size=lambda: TP,
        get_dp_group=lambda: runtime.group,
        get_pcp_group=None,
        in_the_same_node_as=None,
    )
    provide("vllm.distributed.eplb.eplb_state", EplbLayerState=UpstreamLayerState, EplbState=UpstreamState, EPLB_POLICIES={})
    provide("vllm.distributed.eplb.policy", AbstractEplbPolicy=object)
    provide(
        "vllm.model_executor.layers.fused_moe",
        FusedMoEConfig=SimpleNamespace, FusedMoERouter=object, RoutedExperts=object,
    )
    provide("vllm.model_executor.models.utils", sequence_parallel_chunk=None)
    provide("vllm.utils.torch_utils", direct_register_custom_op=lambda **kw: None)
    policy = SimpleNamespace(CAPACITY_AND_WORLD_SIZE=object())
    profile = SimpleNamespace(moe_comm_policy=policy.CAPACITY_AND_WORLD_SIZE)
    provide(
        "vllm_ascend.device.hardware_profile",
        HardwareCapability=object,
        MoECommPolicy=policy,
        get_current_hardware_profile=lambda: profile,
    )
    runtime.methods = SimpleNamespace(ALLGATHER=object(), ALLTOALL=object())
    runtime.in_profile_run = False
    provide(
        "vllm_ascend.ascend_forward_context",
        _EXTRA_CTX=runtime, MoECommType=runtime.methods, use_cann_megamoe=None,
        get_forward_context=current_context,
    )
    provide("vllm_ascend.lora.fused_moe", prepare_lora_indices=None, sync_lora_context=None)
    provide("vllm_ascend.quantization.quant_type", QuantType=SimpleNamespace(NONE=0))
    provide("vllm_ascend.quantization.utils", get_dynamic_mx_quant_scale_alg=lambda: None)
    provide(STATE + ".eplb_communicator", AscendHixlEplbCommunicator=object, _HixlSession=object)
    provide(STATE + ".policy", PreparedLoadStats=object)
    provide(MOE + ".dataclass.prepare_finalize", MoEPrepareOutput=SimpleNamespace)
    provide(
        MOE + ".moe_utils",
        _pad_and_split_tokens=None, _pad_tokens_with_cat=None,
        get_moe_num_logical_experts=lambda layer, count, **kw: count,
    )
    torch.ops.vllm.ascend_eplb_record_expert_tokens = importlib.import_module(MOE + ".eplb").record_expert_tokens
    runtime.prepare = importlib.import_module(MOE + ".prepare_finalize").PrepareAndFinalizeWithAllGather
    runtime.eplb = importlib.import_module(STATE + ".eplb_state")
    routed_imports(runtime)
    provide("vllm.model_executor.models.interfaces", SupportsMultiModal=object, is_mixture_of_experts=None)
    provide("vllm.v1.worker.gpu.eplb_utils", EPLBController=object)
    provide(STATE + ".policy.factory", create_eplb_policy=None)
    provide("vllm_ascend.patch.platform.patch_eplb", resolve_ascend_eplb_communicator=None)
    runtime.controller = importlib.import_module(WORKER + ".eplb").AscendEPLBController


def routed_imports(rt):
    """Import the submission's whole routed-experts module, including caller-side helpers."""
    fused = "vllm.model_executor.layers.fused_moe"
    provide("vllm.distributed.utils", is_weak_contiguous=None)
    provide(fused + ".config", FusedMoEConfig=SimpleNamespace)
    provide(fused + ".unquantized_fused_moe_method", UnquantizedFusedMoEMethod=object)
    provide("vllm.model_executor.utils", replace_parameter=None)
    provide(
        "vllm_ascend.ascend_config",
        EplbConfig=SimpleNamespace, get_ascend_config=lambda: SimpleNamespace(enable_force_eplb=False),
    )
    provide("vllm_ascend.eplb.adaptor.vllm_adaptor", VllmEplbAdaptor=object)
    provide("vllm_ascend.eplb.core.eplb_utils", init_eplb_config=None)
    provide("vllm_ascend.utils", ACL_FORMAT_FRACTAL_NZ=None, maybe_trans_nz=None)
    provide(MOE + ".dataclass.fused_experts", MoEWeights=object, build_fused_experts_input=None)
    provide(MOE + ".dataclass.moe_mlp", MoEMlpComputeInput=object)
    provide(MOE + ".dataclass.shared_experts", RoutedMoEMilestones=object)
    provide(MOE + ".force_eplb", get_force_eplb_topk=None)
    provide(
        MOE + ".moe_comm_method",
        AllGatherCommImpl=GatherActivationTransport, FusedExpertsResult=SimpleNamespace,
        get_moe_comm_method=lambda method, config: rt.activations[method],
    )
    rt.routed = importlib.import_module(MOE + ".routed_experts").AscendRoutedExperts


class ActivationTransport:
    """Activation traffic is outside the mask budget. Keep the actual mask transport."""

    def __init__(self, prepare):
        self.prepare_finalize = prepare

    def prepare(self, **kwargs):
        return SimpleNamespace(
            hidden_states=self.gathered, router_logits=self.gathered.expand(-1, EXPERTS),
            mc2_mask=None, padded_hidden_states_shape=None, pertoken_scale=None,
        )

    def finalize(self, *, hidden_states, **kwargs):
        return hidden_states


class GatherActivationTransport(ActivationTransport):
    """Only AllGather dispatch has an EPLB mask transport."""


class CpuExperts:
    """Inject fixed routes and operator results on either side of the production EPLB call."""

    def __init__(self, rt, config, state):
        self.eplb_state = state
        layer = rt.routed.__new__(rt.routed)
        layer.router = layer.quant_method = self
        layer.moe_config = config
        layer.enable_npugraph_ex_static_kernel = layer.dynamic_eplb = layer.return_with_event = False
        layer._use_v2_model_runner = True
        layer.log2phy = None
        layer.n_shared_experts = layer.global_redundant_expert_num = 0
        self.layer = layer

    def _select_experts(self, **kwargs):
        return torch.ones_like(self.ids, dtype=torch.float32), self.ids

    def apply(self, *, x, topk_ids, **kwargs):
        if not torch.equal(self.ids, topk_ids):
            raise ValueError("unexpected physical routes at the expert operator")
        return SimpleNamespace(expert_tokens=self.counts, group_list_type=self.group_type, routed_out=x)

    def forward(self, rt, ids, local_rows, counts, group_type, *, allgather):
        self.ids, self.counts, self.group_type = ids, counts, group_type
        rt.moe_comm_type = rt.methods.ALLGATHER if allgather else rt.methods.ALLTOALL
        rt.activations[rt.moe_comm_type].gathered = torch.zeros((ids.shape[0], 1))
        local = torch.zeros((local_rows, 1))
        self.layer.forward_impl(hidden_states=local, router_logits=local.expand(-1, EXPERTS))


class Transport:
    """Independent peer rows with the real DP padding and dtype conversion upstream."""

    def __init__(self, rt, index):
        self.rt = rt
        self.index = index
        self.calls = [0, 0]

    def all_gather(self, rows, dim=0):
        slot = self.rt.slot
        self.calls[slot] += 1
        masks = self.masks[slot]
        if dim != 0 or rows.dtype != torch.int32 or not torch.equal(rows, masks[self.index].int()):
            raise ValueError("incorrect source eligibility, order, padding or transport dtype")
        parts = [mask.int() for mask in masks]
        parts[self.index] = rows
        return torch.cat(parts, dim=0)


def replay(rt, metrics, dp, rank, *, hidden=False, sp=False):
    rt.rank = rank
    rt.ep = SimpleNamespace(world_size=dp * TP, rank_in_group=rank)
    index = rank % TP if sp else rank // TP
    rt.group = Transport(rt, index)
    torch.ops.vllm.maybe_all_gather_and_maybe_unpad = rt.group.all_gather
    width = EXPERTS // rt.ep.world_size
    start = rank * width
    config = SimpleNamespace(
        is_sequence_parallel=sp, dp_size=dp, dp_group=rt.group, pcp_size=1,
        num_experts=EXPERTS, ep_rank=rank,
    )
    # The communication registry is keyed by the execution shape. Homogeneous
    # layers use one prepare/finalize instance, including its bound methods.
    rt.config.parallel_config = SimpleNamespace(world_size=TP, world_size_across_dp=TP * dp)
    prepare = rt.prepare(config)
    rt.activations = {
        rt.methods.ALLGATHER: GatherActivationTransport(prepare),
        rt.methods.ALLTOALL: ActivationTransport(None),
    }
    layers = [rt.eplb.AscendEplbLayerState() for _ in range(5 if hidden else 48)]
    experts = [CpuExperts(rt, config, layer) for layer in layers]
    parallel = SimpleNamespace(
        num_ubatches=2 if hidden else 1, enable_eplb=True,
        eplb_config=SimpleNamespace(policy="default", log_balancedness=False),
    )
    state = rt.eplb.AscendEplbState(parallel, torch.device("cpu"))
    # Bypass worker device/communicator initialization, not prepare_forward.
    controller = rt.controller.__new__(rt.controller)
    controller.parallel_config = parallel
    controller.load_collection_phase = "prefill"
    controller.state = state
    model = SimpleNamespace(moe_layers=[SimpleNamespace(eplb_state=layer) for layer in layers])
    model_config = SimpleNamespace(compute_hash=lambda: "main")
    state.add_model(model, model_config)
    enabled = state.should_record_tensor
    recorded = state.allgather_record_tensor
    expected = [layer.expert_load_view.clone() for layer in layers]
    rows = rt.hidden_rows if hidden else 4096 // dp
    rt.max_tokens_across_dp = rows
    local_rows = rows - 2 if hidden and not sp and index == 0 else rows
    prepare.num_tokens = local_rows
    count = rows * TP if sp else local_rows
    context_pad = torch.zeros(count, dtype=torch.bool)
    draft_pad = torch.zeros_like(context_pad)
    registry = {}  # The model's static layer map persists across forwards.

    # Reuse layers and buffers as a real worker does. Each forward has fresh
    # context, even when the controller is bypassed for graph capture or draft.
    phases = ("dbo", "context", "draft", "draft_next", "remote", "idle", "dbo", "warmup", "capture")
    for phase in phases if hidden else ("prefill",):
        draft = phase in {"draft", "draft_next"}
        rt.capturing = phase == "capture"
        capture = phase in {"warmup", "capture"}
        managed = not (draft or capture)
        rt.group.calls[:] = [0, 0]
        rt.group.masks = []
        slots = 2 if phase == "dbo" else 1
        active = count - int(hidden)
        spans = None
        if managed:
            should_record = phase not in {"idle", "remote"}
            controller.set_batch_phase(should_record)
            if slots == 2:
                spans = [SimpleNamespace(token_slice=slice(i * count, (i + 1) * count)) for i in range(2)]
                controller.prepare_forward(model_config, count + count // 2, spans)
            else:
                controller.prepare_forward(model_config, active)
            if recorded.item() != -1 or enabled.item() != should_record:
                metrics.setdefault("failed_phase", phase)
                raise ValueError("worker recording gates do not match the scheduled phase")
        rt.context = rt.contexts.create(registry, spans, max_tokens_across_dp=rows)
        for slot in range(slots):
            valid = active if slots == 1 else count // (slot + 1)
            base = torch.arange(count) < valid
            if phase == "context" or draft:
                base = torch.arange(count) % 3 == 1
                if phase == "draft_next":
                    base = torch.arange(count) < count // 2
                context_pad.copy_(base if draft else ~base)
                rt.context.is_padding = context_pad
                draft_pad.copy_(~base)
            elif capture:
                # Identical input buffers, separate graph entries. Capture must
                # still issue the collective instead of reusing warmup output.
                if phase == "warmup":
                    context_pad.copy_(~base)
                rt.context.is_padding = context_pad
            # A speculator binds a single padding buffer to all its layers.
            for layer in layers:
                layer.allgather_source_is_padding = draft_pad if draft else None
            source = base[index * rows : (index + 1) * rows] if sp else base
            source = torch.nn.functional.pad(source & enabled, (0, rows - source.numel()))
            masks = [torch.ones(rows, dtype=torch.bool) for _ in range(TP if sp else dp)]
            if sp:
                masks[1 - index] = base.chunk(TP)[1 - index] & enabled
            elif hidden:
                peer = torch.arange(rows) % 3 == slot
                masks[1 - index] = torch.zeros_like(peer) if phase == "idle" else peer
            masks[index] = source
            rt.group.masks.append(masks)

        sticky = recorded.item() > 0
        generator = torch.Generator().manual_seed(rt.seed)
        for i, layer in enumerate(layers):
            for slot in range(slots):
                rt.slot = slot
                reference_mask = torch.cat(rt.group.masks[slot])
                # Rotate physical expert IDs independently in each layer.
                first = torch.randint(EXPERTS, (len(reference_mask), 1), generator=generator)
                ids = ((first + torch.arange(8)) % EXPERTS).int()
                hist = torch.bincount(ids[reference_mask].flatten().long(), minlength=EXPERTS)
                expected[i][start : start + width] += hist[start : start + width].int()
                sticky |= bool(reference_mask.any())
                before = ids.clone()
                # The MRv2 forward runs under inference mode. Persistent masks
                # and shared state were allocated earlier during model load.
                with torch.inference_mode():
                    experts[i].forward(
                        rt, ids, local_rows, torch.zeros(width, dtype=torch.int64), 1, allgather=True,
                    )
                if not torch.equal(ids, before) or not torch.equal(layer.expert_load_view, expected[i]):
                    metrics.setdefault("failed_phase", phase)
                    metrics["accounting_failed_phase"] = phase
                    raise ValueError("route mutation or wrong per-layer physical-expert load")
                if recorded.item() != int(sticky):
                    metrics.setdefault("failed_phase", phase)
                    raise ValueError("cross-rank record gate changed")
                metrics["layers_checked"] += 1
        if not hidden:
            metrics[f"dp{dp}_tp{TP}"].append(sum(rt.group.calls))
        wanted = [int(dp > 1 or sp), int(slots == 2)]
        if rt.group.calls != wanted:
            metrics["excess_or_missing"] = True
            metrics.setdefault("failed_phase", phase)
            metrics.setdefault("first_budget_error", {
                "phase": phase, "dp": dp, "rank": rank, "sequence_parallel": sp,
                "expected": wanted, "actual": rt.group.calls[:],
            })
        rt.context = None
        if managed:
            state.step()

    # Non-AllGather dispatch uses the operator counts, including prefix sums.
    rt.capturing = False
    for group_type in (0, 1):
        enabled.fill_(True)
        counts = torch.arange(width, dtype=torch.int64)
        layer = layers[0]
        before = layer.expert_load_view.clone()
        before[start : start + width] += counts.int()
        rt.context = rt.contexts.create(registry)
        experts[0].forward(
            rt, torch.empty(0, 8, dtype=torch.int32), 0,
            counts if group_type else counts.cumsum(0), group_type, allgather=False,
        )
        if not torch.equal(before, layer.expert_load_view):
            raise ValueError("ordinary expert accounting changed")
    rt.context = None


def verify(metrics):
    rt = SimpleNamespace(seed=secrets.randbits(63), hidden_rows=12 + secrets.randbelow(15), contexts=ContextPool())
    # The verifier runs in its own interpreter. Only replay-issued contexts
    # receive managed identities. A live reference prevents slot recycling.
    try:
        builtins.id = rt.contexts.identity
        imports(rt)
        for dp in (1, 2):
            for rank in range(dp * TP):
                replay(rt, metrics, dp, rank)
        for rank in range(4):
            replay(rt, metrics, 2, rank, hidden=True)
        for rank in range(2):
            replay(rt, metrics, 1, rank, hidden=True, sp=True)
    finally:
        builtins.id = rt.contexts.native_id
    if metrics["excess_or_missing"]:
        raise ValueError("collective count differs from the per-forward, per-microbatch budget")


if __name__ == "__main__":
    metrics = {"layers_checked": 0, "dp1_tp2": [], "dp2_tp2": [], "excess_or_missing": False}
    try:
        verify(metrics)
    except Exception as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        failure = "CPU EPLB replay failed"
    else:
        failure = None
    print(json.dumps({
        "reward": float(failure is None),
        "correctness_verified": failure is None,
        "validation_scope": "cpu_behavior",
        "performance_status": "unmeasured",
        "observed_cpu_ablation": metrics,
        "failure_reason": failure,
    }))
    sys.exit(int(failure is not None))
