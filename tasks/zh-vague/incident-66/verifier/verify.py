"""Replay MRv2 EPLB on CPU. Replace network transport, not the tested accounting."""

import importlib
import json
import logging
import os
import secrets
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import torch

ROOT = Path(os.environ["MINDIE_BENCH_WORKSPACE"]).resolve()
STATE = "vllm_ascend.distributed.eplb"
MOE = "vllm_ascend.ops.fused_moe"
TP = 2
EXPERTS = 128


def provide(name, **symbols):
    module = ModuleType(name)
    module.__dict__.update(symbols)
    sys.modules[name] = module


def imports(runtime):
    for name in ("vllm_ascend", "vllm_ascend.distributed", STATE, "vllm_ascend.ops", MOE):
        provide(name, __path__=[str(ROOT.joinpath(*name.split(".")))])
    provide("torch_npu")
    provide("vllm.logger", logger=logging.getLogger("replay"))
    provide("vllm.forward_context", get_forward_context=lambda: runtime.context)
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
    provide("vllm.distributed.eplb", eplb_state=SimpleNamespace(EplbLayerState=object, EplbState=object))
    provide("vllm.distributed.eplb.policy", AbstractEplbPolicy=object)
    provide("vllm.model_executor.layers.fused_moe", FusedMoEConfig=SimpleNamespace)
    provide("vllm.model_executor.models.utils", sequence_parallel_chunk=None)
    provide("vllm.utils.torch_utils", direct_register_custom_op=lambda **kw: None)
    provide("vllm_ascend.device.hardware_profile", MoECommPolicy=object, get_current_hardware_profile=None)
    provide("vllm_ascend.ascend_forward_context", _EXTRA_CTX=runtime)
    provide("vllm_ascend.lora.fused_moe", prepare_lora_indices=None)
    provide("vllm_ascend.quantization.quant_type", QuantType=SimpleNamespace(NONE=0))
    provide("vllm_ascend.quantization.utils", get_dynamic_mx_quant_scale_alg=lambda: None)
    provide(STATE + ".eplb_communicator", AscendHixlEplbCommunicator=object, _HixlSession=object)
    provide(STATE + ".policy", PreparedLoadStats=object)
    provide(MOE + ".dataclass.prepare_finalize", MoEPrepareOutput=SimpleNamespace)
    provide(MOE + ".moe_utils", _pad_and_split_tokens=None, _pad_tokens_with_cat=None)
    torch.ops.vllm.ascend_eplb_record_expert_tokens = importlib.import_module(MOE + ".eplb").record_expert_tokens
    runtime.prepare = importlib.import_module(MOE + ".prepare_finalize").PrepareAndFinalizeWithAllGather
    runtime.layer = importlib.import_module(STATE + ".eplb_state").AscendEplbLayerState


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
    config = SimpleNamespace(is_sequence_parallel=sp, dp_size=dp, dp_group=rt.group, pcp_size=1)
    layers = [rt.layer() for _ in range(5 if hidden else 48)]
    prepares = [rt.prepare(config) for _ in layers]
    unpadded = [torch.tensor(0), torch.tensor(0)]
    enabled = torch.tensor(True)
    recorded = torch.tensor(-1, dtype=torch.int32)
    for layer in layers:
        layer.num_unpadded_tokens_tensors = unpadded
        layer.should_record_tensor = enabled
        layer.allgather_record_tensor = recorded
        layer.expert_load_view = torch.arange(EXPERTS, dtype=torch.int32)
        layer._set_local_expert_range(layer.expert_load_view)
    expected = [layer.expert_load_view.clone() for layer in layers]
    rows = rt.hidden_rows if hidden else 4096 // dp
    rt.max_tokens_across_dp = rows
    local_rows = rows - 2 if hidden and not sp and index == 0 else rows
    for prepare in prepares:
        prepare.num_tokens = local_rows

    # Reuse layers and buffers as a real worker does. Each forward has fresh
    # context, even when the controller is bypassed for graph capture or draft.
    for phase in (["dbo", "context", "draft", "remote", "idle", "dbo"] if hidden else ["prefill"]):
        recorded.fill_(-1)
        rt.context = SimpleNamespace(additional_kwargs={"max_tokens_across_dp": rows}, is_padding=None)
        rt.group.calls[:] = [0, 0]
        rt.group.masks = []
        slots = 2 if phase == "dbo" else 1
        for slot in range(slots):
            count = rows * TP if sp else local_rows
            active = count if not hidden else count - (1 if slot == 0 else count // 2)
            unpadded[slot].fill_(active)
            base = torch.arange(count) < active
            if phase in {"context", "draft"}:
                base = torch.arange(count) % 3 == 1
                rt.context.is_padding = ~base if phase == "context" else base
            for layer in layers:
                layer.allgather_source_is_padding = ~base if phase == "draft" else None
            enabled.fill_(phase not in {"idle", "remote"})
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

        sticky = False
        generator = torch.Generator().manual_seed(rt.seed)
        for i, (layer, prepare) in enumerate(zip(layers, prepares, strict=True)):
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
                layer.record_load(
                    torch.zeros(width, dtype=torch.int64), 1, topk_ids=ids,
                    num_source_tokens=local_rows, is_sequence_parallel=sp,
                    all_gather_mask=prepare.all_gather_eplb_mask,
                )
                if not torch.equal(ids, before) or not torch.equal(layer.expert_load_view, expected[i]):
                    raise ValueError("route mutation or wrong per-layer physical-expert load")
                if recorded.item() != int(sticky):
                    raise ValueError("cross-rank record gate changed")
                metrics["layers_checked"] += 1
        if not hidden:
            metrics[f"dp{dp}_tp{TP}"].append(sum(rt.group.calls))
        wanted = [int(dp > 1 or sp), int(slots == 2)]
        if rt.group.calls != wanted:
            metrics["excess_or_missing"] = True

    # Non-AllGather dispatch uses the operator counts, including prefix sums.
    for group_type in (0, 1):
        enabled.fill_(True)
        counts = torch.arange(width, dtype=torch.int64)
        layer = layers[0]
        before = layer.expert_load_view.clone()
        before[start : start + width] += counts.int()
        layer.record_load(
            counts if group_type else counts.cumsum(0), group_type,
            topk_ids=torch.empty(0, 8, dtype=torch.int32), num_source_tokens=0,
        )
        if not torch.equal(before, layer.expert_load_view):
            raise ValueError("ordinary expert accounting changed")


def verify(metrics):
    rt = SimpleNamespace(seed=secrets.randbits(63), hidden_rows=12 + secrets.randbelow(15))
    imports(rt)
    for dp in (1, 2):
        for rank in range(dp * TP):
            replay(rt, metrics, dp, rank)
    for rank in range(4):
        replay(rt, metrics, 2, rank, hidden=True)
    for rank in range(2):
        replay(rt, metrics, 1, rank, hidden=True, sp=True)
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
