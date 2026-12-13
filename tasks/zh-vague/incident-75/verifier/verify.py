"""CPU MXFP8 reference and local transport for the real token dispatchers."""

import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import torch

FP8 = torch.float8_e4m3fn
E8M0 = torch.float8_e8m0fnu
BF16 = torch.bfloat16
EXPERTS = 4


def quantize(x, *, dst_type=FP8, scale_alg=0):
    """Local implementation of the dynamic block quantizer, with finite E4M3 saturation."""
    assert dst_type == FP8 and x.dtype == BF16 and scale_alg in (0, 1)
    blocks = x.float().reshape(len(x), -1, 32)
    peaks = blocks.abs().amax(dim=-1)
    exponent = torch.ceil(torch.log2(peaks / 448)) if scale_alg else torch.floor(torch.log2(peaks)) - 8
    exponent = exponent.clamp(-126, 127)
    payload = (blocks / torch.exp2(exponent[..., None])).clamp(-448, 448).to(FP8).reshape_as(x)
    return payload, (exponent + 127).to(torch.uint8).reshape(len(x), -1, 2)


def reference(x, ceil_policy):
    """Independent scalar exponent choice. Test values are normal BF16 numbers."""
    values, scales = [], []
    for block in x.float().reshape(-1, 32):
        maximum = max(abs(v) for v in block.tolist())
        exponent = math.frexp(maximum)[1] - 9
        if ceil_policy and math.ldexp(448, exponent) < maximum:
            exponent += 1
        values.append((block * math.ldexp(1, -exponent)).clamp(-448, 448).to(FP8))
        scales.append(127 + exponent)
    return torch.stack(values).reshape_as(x), torch.tensor(scales, dtype=torch.uint8).reshape(len(x), -1, 2)


def decode(x, scales):
    if scales is None:
        assert x.dtype == BF16
        return x
    assert x.dtype == FP8 and scales.dtype in (torch.uint8, E8M0)
    multipliers = torch.exp2(scales.view(torch.uint8).reshape(len(x), -1).float() - 127)
    return (x.float() * multipliers.repeat_interleave(32, dim=1)).to(BF16)


def permute(x, rows):
    if x is None:
        return None
    if x.dtype in (FP8, E8M0):
        return x.view(torch.uint8).index_select(0, rows).view(x.dtype)
    return x.index_select(0, rows)


def route(x, ids, scale):
    order = ids.flatten().argsort(stable=True)
    tokens = order // ids.shape[1]
    counts = torch.bincount(ids.flatten(), minlength=EXPERTS)
    return permute(x, tokens), order, counts, permute(scale, tokens)


def all_gather(x, ids, *, scale, quant_mode, **kwargs):
    assert kwargs["active_num"] == ids.numel() and kwargs["active_expert_range"] == [0, EXPERTS]
    if quant_mode == 3:
        assert scale is None
        x, scale = quantize(x)
    else:
        assert quant_mode == -1, "unexpected init-routing mode"
    return route(x, ids, scale)


def dispatch(*, x, scales, quant_mode, expert_ids, **kwargs):
    if quant_mode == 4:
        assert scales is None
        x, scales = quantize(x)
    else:
        assert quant_mode == 0, "unexpected MC2 dispatch mode"
        if x.dtype == FP8:
            # NO_QUANT inherits the prequantized input dtype when no override is provided.
            assert kwargs.get("y_dtype") in (None, FP8), "incompatible MC2 passthrough dtype"
            assert scales.dtype == E8M0 and scales.shape == (len(x), x.shape[1] // 32), "invalid MC2 scales"
    payload, order, counts, scales = route(x, expert_ids, scales)
    groups = counts if kwargs["expert_token_nums_type"] else counts.cumsum(0)
    return payload, scales, order, groups, counts, torch.tensor([len(order)]), None


def unpermute(permuted_tokens, sorted_indices, probs):
    restored = torch.empty_like(permuted_tokens).index_copy_(0, sorted_indices.long(), permuted_tokens)
    return (restored.view(*probs.shape, -1).float() * probs[..., None].float()).sum(dim=1).to(BF16)


def combine(*, expand_x, expert_scales, assist_info_for_combine, comm_quant_mode, **_kwargs):
    assert comm_quant_mode in (0, 4), "unexpected MC2 combine mode"
    if comm_quant_mode == 4:
        expand_x = decode(*quantize(expand_x))
    return unpermute(expand_x, assist_info_for_combine, expert_scales)


def module(name, **attrs):
    result = ModuleType(name)
    result.__dict__.update(attrs)
    sys.modules[name] = result
    parent, _, key = name.rpartition(".")
    if parent:
        setattr(sys.modules[parent], key, result)
    return result


def load_runtime():
    # Import pinned Python modules without running package initializers that require NPU hardware.
    for package in ("vllm", "vllm.distributed", "vllm_ascend", "vllm_ascend.device", "vllm_ascend.distributed",
                    "vllm_ascend.ops", "vllm_ascend.ops.fused_moe", "vllm_ascend.ops.fused_moe.dataclass",
                    "vllm_ascend.quantization", "vllm_ascend.quantization.methods",
                    "vllm_ascend.quantization.methods.w8a8", "vllm_ascend.lora", "vllm.model_executor",
                    "vllm.model_executor.layers", "vllm.utils"):
        module(package, __path__=[str(Path.cwd().joinpath(*package.split(".")))])
    state = SimpleNamespace()
    backend = SimpleNamespace(get_hccl_comm_name=lambda _: "local")
    group = SimpleNamespace(rank_in_group=0, world_size=1, device_group=SimpleNamespace(_get_backend=lambda _: backend))
    module("regex", search=re.search, escape=re.escape)
    module("vllm.envs")
    module("vllm.model_executor.layers.linear", RowParallelLinear=object)
    module("vllm.utils.math_utils", cdiv=lambda x, y: (x + y - 1) // y)
    module("vllm.model_executor.layers.fused_moe", FusedMoEConfig=object)
    module("vllm.model_executor.layers.fused_moe.activation", MoEActivation=SimpleNamespace(SILU="silu"))
    module("vllm_ascend.ops.fused_moe.routed_experts", AscendRoutedExperts=object)
    module("vllm.logger", logger=None)
    module("vllm.config", get_current_vllm_config=lambda: state.config,
           get_current_vllm_config_or_none=lambda: state.config)
    module("vllm.forward_context", get_forward_context=lambda: state.context,
           is_forward_context_available=lambda: state.context is not None)
    module("vllm.distributed.parallel_state", get_ep_group=lambda: group)
    module("vllm_ascend._build_info", __device_type__="A5")
    module("vllm_ascend.ascend_config", get_ascend_config=lambda: state.ascend)
    module("vllm_ascend.ascend_forward_context", get_mc2_tokens_capacity=lambda: 128,
           _EXTRA_CTX=None, use_cann_megamoe=None)
    # Load the submitted A5 adaptor so its scale policy and layout transformations
    # participate in replay. Only the underlying transports and kernels run on CPU.
    module("vllm.triton_utils", HAS_TRITON=False)
    module("vllm_ascend.device.utils")
    module("vllm_ascend.device.paged_mla_cache_read", try_load_strided_mla_cache=None)
    module("vllm_ascend.ops.triton", __path__=[])
    module("vllm_ascend.ops.triton.fla", __path__=[])
    module("vllm_ascend.ops.triton.fla.chunk_scaled_dot_kkt", chunk_scaled_dot_kkt_fwd_kernel=None)
    module("vllm_ascend.ops.triton.fla.solve_tril", solve_tril_16x16_kernel=None)
    module("vllm_ascend.ops.triton.fused_gdn_gating", fused_gdn_gating_patch=None)
    module("vllm_ascend.distributed.parallel_state", get_mc2_group=lambda: group)
    module("vllm_ascend.lora.fused_moe", has_lora=lambda _: False, all2all_lora_indices=None,
           postprocess_lora_indices=None, preprocess_lora_indices=None)
    module("vllm_ascend.lora.quant_moe", validate_quant_moe_lora_activation_input=None)
    module("vllm_ascend.utils", enable_custom_op=lambda: False, should_skip_allreduce_across_dp_group=lambda _: False,
           FP8_METHOD="fp8", dispose_tensor=lambda _: None, maybe_trans_nz=None, maybe_trans_nz_with_scale=None,
           ASCEND_QUANTIZATION_METHOD="ascend", enable_sfa=lambda *_: False)
    module("torch_npu", npu_dynamic_mx_quant=quantize, float8_e8m0fnu=E8M0, float4_e2m1fn_x2=object(),
           npu_grouped_matmul=lambda *a, **kw: state.grouped(*a, **kw),
           hifloat8=object(), npu_moe_distribute_dispatch_v2=dispatch, npu_moe_distribute_combine_v2=combine)
    from vllm_ascend.device.device_op import DeviceOperator

    DeviceOperator.npu_moe_init_routing = staticmethod(all_gather)
    DeviceOperator.npu_moe_token_unpermute = staticmethod(unpermute)
    from vllm_ascend.ops.fused_moe import token_dispatcher
    from vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8 import AscendW8A8MXFP8DynamicFusedMoEMethod

    return state, token_dispatcher, AscendW8A8MXFP8DynamicFusedMoEMethod


@dataclass(frozen=True)
class Case:
    backend: str
    tag: str
    model: str = "MiniMaxM3ForCausalLM"
    model_type: str = "minimax_m3"
    comm: int | None = None
    forced: int = 0
    prepared: bool = False
    weighted: bool = False
    context: int | None = None


PUBLIC = tuple(Case(backend, tag) for tag in ("control", "mixed") for backend in ("AllGather", "MC2"))
HOLDOUT = (
    Case("AllGather", "weighted", weighted=True),
    Case("AllGather", "prepared", prepared=True),
    Case("AllGather", "context", context=0),
    Case("AllGather", "configured", model="Other", model_type="other", context=1),
    Case("MC2", "bf16", comm=0),
    Case("MC2", "forced", forced=4, comm=0),
    Case("MC2", "explicit", comm=4),
    *(Case(backend, "fallback", model="Other", model_type="other") for backend in ("MC2", "AllGather")),
    *(Case(backend, "type", model="Other") for backend in ("MC2", "AllGather")),
    *(Case(backend, "architecture", model="MiniMaxM3Flash", model_type="other") for backend in ("MC2", "AllGather")),
)


def inputs(case):
    values = [1.5, -0.5, 0.75, -2.0] if case.tag == "control" else [1.8984375, -3.796875, 0.9375, -0.75]
    x = torch.tensor(values, dtype=BF16)[:, None].repeat(1, 128)
    ids = torch.tensor([[2], [0], [2], [1]], dtype=torch.int32)
    weights = torch.ones(4, 1)
    if case not in PUBLIC:
        # Token and block exponents both vary. One expert may be idle.
        x[:, 32:64] *= -0.5
        x[:, 64:96] *= 4
        x[:, 96:] *= 0.125
        x[:, 7::13] *= -0.25
        if case.weighted:
            weights = torch.tensor([[0.25], [0.875], [0.5], [0.75]])
        else:
            ids = torch.tensor([[2, 1], [0, 3], [3, 0], [1, 3]], dtype=torch.int32)
            first = torch.tensor([0.125, 0.625, 0.5, 0.75])
            weights = torch.stack([first, 1 - first], dim=1)
    return x, ids, weights


def expert_input(state, scheme, request, dispatched, counts):
    """Capture exactly what the production quantization scheme hands to its first grouped matmul."""
    from vllm_ascend.ops.fused_moe.dataclass.moe_mlp import build_mlp_compute_input

    calls = []

    def grouped(x, weight, *, per_token_scale, group_list, group_list_type, **_):
        assert group_list_type in (0, 1)
        assert torch.equal(group_list, counts if group_list_type else counts.cumsum(0))
        (values,), (scales,) = x, per_token_scale
        assert values.dtype == FP8 and scales.shape == (len(values), values.shape[1] // 64, 2), "invalid MX input"
        calls.append((values.clone(), scales.clone()))
        return [decode(values, scales)]

    inputs = build_mlp_compute_input(fused_experts_input=request, token_dispatch_output=dispatched,
                                     use_fusion_ops=False)
    state.grouped = grouped
    projected = scheme().apply_gmm1(inputs)
    ((values, scales),) = calls
    assert torch.equal(projected, decode(values, scales)), "changed identity projection"
    return values, scales


def replay(case, runtime):
    from vllm_ascend.ops.fused_moe.dataclass.fused_experts import build_fused_experts_input
    from vllm_ascend.ops.fused_moe.dataclass.token_dispatcher import build_token_dispatch_input
    from vllm_ascend.quantization.quant_type import QuantType

    state, dispatchers, scheme = runtime
    state.ascend = SimpleNamespace(combine_quant_mode=case.forced, get_mc2_comm_alg=lambda: "fullmesh")
    state.context = None
    if case.context is not None:
        state.context = SimpleNamespace(additional_kwargs={"dynamic_mx_quant_scale_alg": case.context})
    model = SimpleNamespace(architectures=[case.model], hf_text_config=SimpleNamespace(model_type=case.model_type))
    state.config = SimpleNamespace(model_config=model, parallel_config=SimpleNamespace(tensor_parallel_size=1),
                                   quant_config=None, use_v2_model_runner=True)
    x, ids, weights = inputs(case)
    mc2 = case.backend == "MC2"
    method = dispatchers.TokenDispatcherWithMC2 if mc2 else dispatchers.TokenDispatcherWithAllGather
    # Only the communicator lookup uses torch.device("npu"). All tensors remain on CPU.
    with patch.object(torch.distributed, "get_rank", return_value=0), patch.object(torch, "device", return_value="cpu"):
        dispatcher = method(top_k=ids.shape[1], num_experts=EXPERTS, num_local_experts=EXPERTS)

    use_ceil = case.model.startswith("MiniMaxM3") or case.model_type == "minimax_m3"
    if case.context is not None:
        use_ceil = bool(case.context)
    source = x * weights.to(BF16) if case.weighted else x
    encoded, scales = (source, None) if mc2 and case.comm == 0 else reference(source, use_ceil)
    request = build_fused_experts_input(
        hidden_states=(encoded if case.prepared else x).clone(), topk_weights=weights.clone(), topk_ids=ids.clone(),
        expert_map=torch.arange(EXPERTS) if mc2 else None, dynamic_eplb=False,
        mc2_mask=torch.ones(len(x), dtype=torch.bool), apply_router_weight_on_input=case.weighted,
        pertoken_scale=scales.clone() if case.prepared else None,
        quant_type=QuantType.W8A8MXFP, comm_quant_mode=case.comm, mxfp_act_quant_type=FP8,
        layer=SimpleNamespace(w13_weight=None, w13_weight_scale=None),
    )
    dispatched = dispatcher.token_dispatch(build_token_dispatch_input(fused_experts_input=request))
    # Enumerate the reference by expert, independently of the transport's argsort.
    by_expert = [(row, expert) for expert in range(EXPERTS) for row, selected in enumerate(ids.tolist())
                 if expert in selected]
    rows = torch.tensor([row for row, _ in by_expert])
    counts = torch.tensor([sum(e == i for _, e in by_expert) for i in range(EXPERTS)])
    expected_groups = counts if dispatched.group_list_type == 1 else counts.cumsum(0)
    assert dispatched.group_list_type in (0, 1) and torch.equal(dispatched.group_list, expected_groups), (
        "incorrect expert counts"
    )
    # Default communication can transport BF16 and quantize at the expert. Explicit
    # communication settings and prepared inputs also prescribe the dispatch payload.
    if case.comm == 0:
        payload, factors = dispatched.hidden_states, dispatched.dynamic_scale
    else:
        if case.comm == 4 or case.prepared:
            assert dispatched.hidden_states.dtype == FP8 and dispatched.dynamic_scale is not None, (
                "missing compressed dispatch payload"
            )
        payload, factors = expert_input(state, scheme, request, dispatched, counts)
    routed = decode(payload, factors)
    restored = decode(encoded, scales)
    defects = []
    if payload.dtype != encoded.dtype or not torch.equal(routed, restored[rows]):
        defects.append("expert input")
    if scales is not None:
        expected_bytes = scales[rows].reshape(len(rows), -1)
        if factors is None or not torch.equal(factors.view(torch.uint8).reshape(len(rows), -1), expected_bytes):
            defects.append("scale pairing")
    elif factors is not None:
        defects.append("unexpected quantization")

    # A simple BF16 diagonal down projection distinguishes the expert selected by each top-k entry.
    gain = torch.ones(EXPERTS) if case in PUBLIC else torch.tensor([0.875, 1.125, 0.53125, 1.0])
    down = (routed.float() * gain[[expert for _, expert in by_expert], None]).to(BF16)
    actual = dispatcher.token_combine(down, dispatched.combine_metadata)
    expected = (restored.float()[:, None, :] * gain[ids.long()][..., None]).to(BF16)
    combine_mode = case.forced or (case.comm if case.comm is not None else (0 if use_ceil else 4))
    if mc2 and combine_mode == 4:
        expected = decode(*reference(expected.flatten(0, 1), False)).reshape_as(expected)
    target = (expected.float() * weights[..., None]).sum(1).to(BF16)
    if actual.dtype != BF16 or not torch.equal(actual, target):
        defects.append("combine output")
    return dict(backend=case.backend, values=x[:, 0].tolist(), reference=target[:, 0].tolist(),
                observed=actual[:, 0].tolist()), defects


def main():
    torch.set_num_threads(1)
    errors, observations = [], []
    try:
        runtime = load_runtime()
        for case in (*PUBLIC, *HOLDOUT):
            try:
                row, defects = replay(case, runtime)
                if case in PUBLIC:
                    observations.append(row)
                if defects:
                    errors.append(f"{case.backend} {case.tag}: {', '.join(defects)}")
            except Exception as exc:
                errors.append(f"{case.backend} {case.tag}: {type(exc).__name__}: {exc}")
    except Exception as exc:
        errors.append(f"{type(exc).__name__}: {exc}")
    if sys.argv[1:] == ["--observations"]:
        print(json.dumps(observations))
        return
    result = dict(reward=float(not errors), correctness_verified=not errors,
                  validation_scope="cpu_behavior", performance_status="unmeasured")
    if errors:
        result.update(error_type="AssertionError", failure_reason="; ".join(errors)[:3800])
    print(json.dumps(result))
    raise SystemExit(int(bool(errors)))


if __name__ == "__main__":
    main()
