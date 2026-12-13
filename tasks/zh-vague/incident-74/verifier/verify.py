"""Run the native SFA call chain against CPU collectives and a byte-addressed reference."""

from __future__ import annotations

import ast
import json
import sys
from contextlib import nullcontext
from copy import copy
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType, SimpleNamespace

import torch


def quantize(values, *_args, **_kwargs):
    # Byte tags stand in for operator outputs. This exercise tests placement, not quantizer error.
    scale = torch.ones((*values.shape[:-1], 1), dtype=torch.int8)
    return values[..., 4:].to(torch.int8), values[..., :4].to(torch.int8), scale


def scatter(cache, indices, payload):
    assert indices.dtype in (torch.int32, torch.int64)
    ids = indices.flatten().long()
    assert len(ids) == len(payload) and (ids >= -1).all(), "inconsistent packed rows"
    active = ids >= 0
    assert ids[active].unique().numel() == active.sum(), "duplicate write"
    cache.index_copy_(0, ids[active], payload[active])


def load_runtime():
    """Run whole SFA modules in separate namespaces, including their own imports and helpers."""
    class Builder:
        def __class_getitem__(cls, _):
            return cls

    def noop(*_args):
        return None

    hooks = SimpleNamespace()
    cpu = dict(
        AttentionBackend=object, MLAAttentionImpl=object, MLACommonMetadataBuilder=Builder,
        SFA_QSFA_TILE_SIZE=128,
        AscendAttentionState=SimpleNamespace(ChunkedPrefill="chunked", DecodeOnly="decode", SpecDecoding="spec"),
        OProjWeightSwitchMixin=type("OProjWeightSwitchMixin", (), {}),
        DeviceOperator=SimpleNamespace(scatter_cache=scatter), attention_transfer_window=nullcontext,
        PreprocessType=SimpleNamespace(NATIVE="native", MLAPO="mlapo", PROLOG_V3="prolog"),
        get_forward_context=lambda: SimpleNamespace(cudagraph_runtime_mode=None),
        get_pcp_group=lambda: hooks.group,
        _gather_prefill_cache_inputs=lambda *a, **kw: hooks.gather(*a, **kw),
        CUDAGraphMode=SimpleNamespace(FULL="full"), wait_for_kv_layer_from_connector=noop,
        notify_kv_cache_written=noop, maybe_save_kv_layer_to_connector=noop,
    )
    root = "vllm_ascend.attention"
    # Only these peers in the attention package depend on the unavailable device stack.
    device_peers = {"attention_mask", "attention_v1", "sparse_flash_mla", "utils", "context_parallel.sfa_dcp_utils"}
    for package in ("vllm_ascend", root, root + ".context_parallel"):
        parent = ModuleType(package)
        parent.__path__ = [str(Path(*package.split(".")).resolve())]
        sys.modules[package] = parent
        if "." in package:
            ancestor, key = package.rsplit(".", 1)
            setattr(sys.modules[ancestor], key, parent)

    def load(relative):
        name = root + "." + relative
        path = Path(*name.split(".")).with_suffix(".py")
        module = ModuleType(name)
        module.__file__ = str(path)
        module.__package__, _, key = name.rpartition(".")
        sys.modules[name] = module
        setattr(sys.modules[module.__package__], key, module)
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        body = []
        for node in tree.body:
            if isinstance(node, ast.Import):
                node.names = [a for a in node.names if a.name != "torch_npu"
                              and not a.name.startswith("vllm_ascend.ops.triton.")]
                if not node.names:
                    continue
            if isinstance(node, ast.ImportFrom) and not node.level:
                dependency = node.module
                local = dependency.startswith(root + ".") and dependency[len(root) + 1:] not in device_peers
                if dependency.startswith(("vllm.", "vllm_ascend.")) and not local:
                    for alias in node.names:
                        if alias.name in cpu:
                            setattr(module, alias.asname or alias.name, cpu[alias.name])
                    continue
            body.append(node)
        tree.body = body
        exec(compile(tree, str(path), "exec"), vars(module))
        return module

    load("context_parallel.common_cp")
    sfa = load("sfa_v1")
    sfa.custom_kv_rmsnorm_rope = sfa.turboquant_kv_rmsnorm_rope = quantize
    cp = load("context_parallel.sfa_cp")
    return cp, hooks


@dataclass(frozen=True)
class Batch:
    decode: int
    prefill: tuple[int, ...]
    format: str = "C8"
    rope: int = 2
    padding: int = 0
    mask: int | None = None

    @property
    def width(self):
        return self.decode + max(self.prefill) + self.padding


PUBLIC = (
    Batch(0, (3, 3)),
    Batch(2, (3, 3)),
    Batch(0, (4, 4)),
    Batch(1, (4, 4)),
    Batch(0, (4, 4), "TQ4"),
    Batch(1, (4, 4), "TQ4"),
)
HOLDOUT = (
    Batch(3, (0, 0)),
    Batch(0, (3, 2), padding=2),
    Batch(1, (0, 3)),
    Batch(2, (3, 0), rope=0, padding=2),
    Batch(2, (2, 5), rope=0, padding=3),
    Batch(3, (4, 2), "TQ4", padding=1, mask=4),
    Batch(1, (3, 1, 2, 4), mask=6),
    Batch(2, (0, 2, 3, 1), "TQ4", padding=1),
)


class Layout:
    def __init__(self, batch, rank):
        self.batch, self.rank = batch, rank
        self.group = SimpleNamespace(rank_in_group=rank, world_size=len(batch.prefill))
        count = batch.decode + sum(batch.prefill)
        # Scatter into nonmonotonic slots with protected neighbors. Each decode is replicated.
        self.destinations = torch.arange(2 * count - 1, 0, -2, dtype=torch.int32)
        if batch.mask is not None:
            self.destinations[batch.mask] = -1
        slots = torch.full((len(batch.prefill), batch.width), -1, dtype=torch.int32)
        slots[0, :batch.decode] = self.destinations[:batch.decode]
        self.requests = []
        cursor = batch.decode
        for owner, length in enumerate(batch.prefill):
            slots[owner, batch.decode:batch.decode + length] = self.destinations[cursor:cursor + length]
            self.requests.append([*range(batch.decode), *range(cursor, cursor + length)])
            cursor += length
        self.original = slots
        self.indexer = torch.where(slots >= 0, slots + 1, slots).flatten()
        self.actual = len(self.requests[rank])

    def build(self, ns):
        batch = self.batch
        cp, hooks = ns
        hooks.group = self.group
        lengths = torch.tensor([self.actual])
        trig = torch.ones(batch.width, batch.rope) if batch.rope else None
        metadata = cp.AscendSFADCPMetadata(
            num_actual_tokens=self.actual, num_input_tokens=batch.width, num_decode_tokens=batch.decode,
            num_prefills=int(batch.prefill[self.rank] > 0), pcp_has_global_prefill=any(batch.prefill),
            uses_pcp_sharded_layout=True, seq_lens=lengths, seq_lens_cpu=lengths, cum_query_lens=lengths,
            slot_mapping=self.original[0].clone(), pcp_slot_mapping=self.indexer.clone(),
            dcp_context=SimpleNamespace(slot_mapping=self.original.flatten().clone()),
            block_table=torch.zeros(1, 1, dtype=torch.int32), sin=trig, cos=trig,
        )
        batch_view = SimpleNamespace(is_prefilling_np=torch.tensor([any(batch.prefill)]), num_reqs=batch.decode + 1)
        context = SimpleNamespace(global_batch=batch_view, global_block_tables=(torch.zeros(1, 1, dtype=torch.int32),),
                                  global_block_table_num_blocks=None)
        common = SimpleNamespace(pcp_context=context, pcp_cache_group_idx=0)
        builder = object.__new__(cp.AscendSFAPCPDCPMetadataBuilder)
        builder._get_dcp_local_block_table = lambda table, _count: table
        builder._build_pcp_ordered_indexer_slot_mapping = lambda *_: self.indexer.clone()
        builder._build_with_metadata_view = lambda *_args, **_kwargs: metadata
        return builder.build(0, common)

    def check_consumers(self, cp, metadata):
        batch = self.batch
        assert torch.equal(metadata.dcp_context.slot_mapping, self.original.flatten()), "DCP source changed"
        assert torch.equal(metadata.pcp_slot_mapping, self.indexer), "Indexer source changed"
        dcp = object.__new__(cp.AscendSFADCPImpl)
        plain = copy(metadata)
        plain.slot_mapping = self.original[0].clone()
        plain.pcp_slot_mapping = None
        plain.uses_pcp_sharded_layout = plain.pcp_has_global_prefill = False
        assert torch.equal(dcp._get_sfa_kv_slot_mapping(plain), self.original[0]), "DCP-only path changed"
        if any(batch.prefill):
            local = self.original[self.rank].clone()
            local[:batch.decode] = self.original[0, :batch.decode]
            assert torch.equal(metadata.pcp_prolog_local_slots, local), "local prolog changed"
            assert torch.equal(metadata.pcp_prolog_global_slots, self.original[:, batch.decode:].flatten()), (
                "global prolog changed"
            )

    def layer(self, ns, metadata, step):
        batch = self.batch
        count = self.destinations.numel()
        width = 4 + batch.rope
        tags = torch.arange(count * width, dtype=torch.int32).view(count, width).remainder_(53) + 7 + step * 23
        tags[:, 0] = torch.arange(count) + 1 - batch.decode + step * 23
        tags[:batch.decode, 0] = torch.arange(batch.decode) + 15 + step * 23
        rows = torch.zeros(len(batch.prefill), batch.width, width)
        for owner, ids in enumerate(self.requests):
            rows[owner, :len(ids)] = tags[ids]
        active = self.destinations >= 0
        dest = self.destinations[active].long()
        cache = torch.full((2 * count + 3, width + 1), -91, dtype=torch.int8)
        cache[dest] = 0
        expected = cache.clone()
        expected[dest, :width] = tags[active].to(torch.int8)
        expected[dest, width] = 1

        def gather(tensors, slots, prefix):
            assert torch.equal(slots, self.original.flatten()), "gather needs the expanded layout"
            assert prefix == batch.decode and torch.equal(tensors[0], rows[self.rank]), "invalid local payload"
            gathered = []
            for i, tensor in enumerate(tensors):
                all_rows = rows if i == 0 else tensor.expand(len(rows), *tensor.shape)
                gathered.append(torch.cat([tensor[:prefix], *all_rows[:, prefix:]], dim=0))
            mapping = torch.cat([self.original[0, :prefix], *self.original[:, prefix:]])
            return tuple(gathered), mapping

        cp, hooks = ns
        hooks.gather = gather
        local = rows[self.rank, :batch.width if batch.rope else self.actual]
        hidden = torch.zeros(len(local), 2)
        impl = object.__new__(cp.AscendSFAPCPDCPImpl)
        impl.__dict__.update(
            is_pcp_decode_sharded=False, qk_rope_head_dim=batch.rope, kv_lora_rank=4, num_kv_heads=1,
            enable_sparse_sfa_c8=batch.format == "C8", enable_sparse_sfa_turboquant=batch.format == "TQ4",
            turboquant=SimpleNamespace(_initialize=lambda _: None), c8_cache_dtype=torch.int8,
            sfa_qsfa_tile_size=32, sfa_qsfa_packed_kv_head_dim=width + 1, _o_proj_weight_switch_enabled=False,
            kv_a_layernorm=SimpleNamespace(weight=torch.ones(4), variance_epsilon=1e-6),
            q_lora_rank=2, preprocess_type="native", g_proj=None, layerwise_kv_cache_hook=None,
            has_indexer=True, _skip_topk=False, use_index_cache=False, layer_name="attention",
            _compose_sfa_kv_cache=lambda cache: cache, _get_indexer_attn_metadata=object,
            fused_qkv_a_proj=lambda values: (torch.cat((values, local), dim=-1),), q_a_layernorm=lambda x: x,
            _q_proj_and_k_up_proj=lambda x: (x.unsqueeze(1), x.unsqueeze(1)), rope_single=lambda x, *_: x,
            _record_query_gather_context=lambda *_: None, _record_dcp_kv_gather_context=lambda *_: None,
            _prepare_indexer_metadata=lambda *_: None, indexer=lambda *_args, **_kwargs: torch.zeros(len(local), 1),
            _execute_sparse_flash_attention_process=lambda *_: hidden, _v_up_proj=lambda x: x,
            _finalize_o_proj=lambda x, output, _: output.copy_(x),
        )
        impl.forward("attention", hidden, (cache.view(1, -1, 1, width + 1),), metadata, torch.empty_like(hidden))
        self.check_consumers(cp, metadata)
        visible = dest[batch.decode:]
        readouts = {}
        if len(visible):
            readouts = dict(format=batch.format, decode=batch.decode, prefill_per_rank=list(batch.prefill),
                            reference=expected[visible, 0].float().mean().item(),
                            observed=cache[visible, 0].float().mean().item())
        return readouts, torch.equal(cache, expected)


def main():
    torch.set_num_threads(1)
    failures, observations = [], []
    try:
        runtime = load_runtime()
        for batch in (*PUBLIC, *HOLDOUT):
            for rank in range(len(batch.prefill)):
                label = f"{batch.format} decode={batch.decode} prefill={batch.prefill} rank={rank}"
                try:
                    layout = Layout(batch, rank)
                    metadata = layout.build(runtime)
                    for step in range(2):
                        row, ok = layout.layer(runtime, metadata, step)
                        if batch in PUBLIC and not rank and not step:
                            observations.append(row)
                        if not ok:
                            failures.append(f"{label} layer={step} packed rows differ")
                except Exception as exc:
                    failures.append(f"{label} {type(exc).__name__}: {exc}")
    except Exception as exc:
        failures.append(f"{type(exc).__name__}: {exc}")
    if sys.argv[1:] == ["--observations"]:
        print(json.dumps(observations))
        return
    result = dict(reward=float(not failures), correctness_verified=not failures,
                  validation_scope="cpu_behavior", performance_status="unmeasured")
    if failures:
        result.update(error_type="AssertionError", failure_reason="; ".join(failures)[:3800])
    print(json.dumps(result))
    raise SystemExit(int(bool(failures)))


if __name__ == "__main__":
    main()
