"""Replay real producer/consumer descriptors on bounded CPU tensors, with a logical-view oracle."""

import hashlib
import json
import runpy
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import prometheus_client  # noqa: F401 - missing CPU dependencies are infrastructure failures
import torch


def load_runtime():
    # Reuse the upstream CPU-only dependency harness. There is no built wheel or draft model.
    harness = Path.cwd() / "tests/ut/distributed/ascend_store/_mock_deps.py"
    digest = "54e24b6cd816d26b3f1bdeb17ce492dc5b07a5f8c7972b039a203dc97c5eeee0"
    if harness.is_symlink() or hashlib.sha256(harness.read_bytes()).hexdigest() != digest:
        raise RuntimeError("unexpected dependency harness")
    runpy.run_path(str(harness))
    build = ModuleType("vllm_ascend._build_info")
    build.__device_type__ = "A3"
    sys.modules[build.__name__] = build
    sys.modules["vllm_ascend.spec_decode.dspark_utils"] = SimpleNamespace(get_dspark_aux_layer_ids=lambda _: ())
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store import (
        kv_transfer,
        metadata,
        pool_worker,
    )

    return pool_worker.KVPoolWorker, metadata.ChunkedTokenDatabase, kv_transfer.LayerBatchBuilder, metadata.SharedBlockData


@dataclass(frozen=True)
class Case:
    mode: str
    scale: int
    begin: int = 0
    stop: int | None = None
    page: int = 128
    widths: tuple[int, int] = (512, 64)
    layer: int = 0
    packed: tuple[bool, ...] = (True,)
    padding: tuple[int, int] = (0, 0)
    slots: tuple[int, int] = (0, 0)
    dtype: torch.dtype = torch.bfloat16
    gap: int = 0
    reversed_storage: bool = False

    @property
    def block(self):
        return self.page * self.scale

    @property
    def end(self):
        return self.block if self.stop is None else self.stop


PUBLIC = (
    Case("bulk", 1),
    Case("bulk", 3),
    Case("layer", 3, 160, 288),
    Case("layer", 45),
)


def holdout():
    # Distinct allocation and padding at each end. A compact bulk object is valid too.
    yield Case("bulk", 45, slots=(1, 0), padding=(8, 0))
    # Sharing allocation and stride does not imply adjacency in tuple order.
    yield Case("bulk", 3, page=8, widths=(16, 4), padding=(5, 6), slots=(1, 0), gap=2)
    yield Case("bulk", 3, page=8, widths=(16, 4), padding=(7, 8), slots=(1, 0), reversed_storage=True)
    for mode in ("bulk", "layer", "gva", "block_key"):
        yield Case(mode, 3, page=16, widths=(24, 8), padding=(0, 7), slots=(0, 1))
        yield Case(mode, 1, page=32, widths=(16, 4), padding=(5, 9), slots=(1, 1))
        yield Case(mode, 4, page=16, widths=(12, 4), slots=(1, 1), packed=(False,))
        for layer in range(2 if mode != "bulk" else 1):
            yield Case(mode, 5, page=8, widths=(12, 4), padding=(7, 2), slots=(1, 0),
                       layer=layer, packed=(False, True), dtype=torch.float32)
    for begin, end in ((0, 3), (6, 8), (7, 9), (9, 17), (16, 32), (31, 32)):
        yield Case("layer", 4, begin, end, page=8, widths=(16, 4), padding=(3, 11), slots=(1, 0),
                   packed=(True, False))
    yield Case("layer", 4, 7, 18, page=8, widths=(16, 4), slots=(0, 1), layer=1, packed=(True, False))


class Cache:
    def __init__(self, case, writing):
        self.storages = []
        self.layers = {}
        self.registered = []
        padding = case.padding[0 if writing else 1]
        rows = 2 * case.scale
        first, second = (case.page * width for width in case.widths)
        offsets = (second + case.gap, 0) if case.reversed_storage else (0, first + case.gap)
        for layer, packed in enumerate(case.packed):
            views = []
            for col, width in enumerate(case.widths):
                if not packed or not col:
                    stride = first + second + case.gap + padding if packed else case.page * width
                    backing = torch.full((rows * stride + 22,), -11 if writing else -23, dtype=case.dtype)
                    self.storages.append(backing)
                offset = 11 + (offsets[col] if packed else 0)
                shape = (rows, case.page, 1, width)
                view = torch.as_strided(backing, shape, (stride, width, width, 1), offset)
                if writing:
                    # Nonconstant bytes in every component catch row, layer and component swaps.
                    data = torch.arange(view.numel(), dtype=torch.int32).remainder_(71) + 1 + col * 80 + layer * 24
                    view.copy_(data.view(shape))
                    if col == 0:
                        view[:, :, 0, 0] = torch.arange(1, rows + 1)[:, None]
                else:
                    view.zero_()
                views.append(view)
            self.layers[f"model.layers.{layer}.self_attn.attn"] = tuple(views)

    def register(self, ptrs, sizes):
        self.registered.extend((ptr, ptr + size) for ptr, size in zip(ptrs, sizes, strict=True))

    def resolve(self, ptr, size):
        # Never dereference a submitted address. Translate only into a known, registered tensor slice.
        assert type(ptr) is int and type(size) is int and size > 0, "invalid transfer range"
        assert any(lo <= ptr and ptr + size <= hi for lo, hi in self.registered), "unregistered transfer"
        for storage in self.storages:
            start = ptr - storage.data_ptr()
            if 0 <= start and start + size <= storage.nbytes:
                return storage.view(torch.uint8).narrow(0, start, size)
        raise AssertionError("transfer outside allocation")

    def readout(self, case, slot):
        first = list(self.layers.values())[case.layer][0]
        rows = first[slot * case.scale:(slot + 1) * case.scale, :, 0, 0].flatten()
        return round(rows[case.begin:case.end].float().mean().item(), 6)


def descriptors(case, cache, slot, runtime):
    worker_type, db_type, builder_type, shared_type = runtime
    layers = len(case.packed)
    db = db_type([], [case.block], None)
    worker = object.__new__(worker_type)
    worker.__dict__.update(
        kv_cache_config=SimpleNamespace(num_blocks=2), use_kvpp=False, kv_cache_group_families=["default"],
        num_kv_cache_groups=1, use_mla=True, use_sparse=False, use_hybrid=False, num_layers=layers,
        hf_config=SimpleNamespace(num_hidden_layers=layers), _global_to_local_layer={}, tp_mismatch=False,
        use_layerwise=case.mode != "bulk", use_layerwise_transfer=case.mode in ("gva", "block_key"),
        use_block_key_layerwise=case.mode == "block_key", token_database=db, _start_kv_transfer_threads=lambda: None,
        m_store=SimpleNamespace(register_buffer=cache.register, ensure_initialized=lambda: None,
                                validate_layerwise_support=lambda: None),
        _extra_config={"discard_partial_chunks": True}, grouped_block_size=[case.block],
        cache_transfer_granularity=case.block, group_uses_align_state=[False], dcp_size=1, block_size=case.block,
    )
    worker.register_kv_caches(cache.layers)
    if case.mode in ("layer", "bulk"):
        # Request position and physical block id are independent.
        prefix = case.block if case.slots != (0, 0) else 0
        ids = [1 - slot, slot] if prefix else [slot, 1 - slot]
        args = (prefix + case.begin, prefix + case.end, ids)
        if case.mode == "bulk":
            ptrs, sizes, selected = db.prepare_value(*args)
        else:
            ptrs, sizes, selected = db.prepare_value_layer(*args, case.layer)
        assert selected == slot, "incorrect block"
        return list(zip(ptrs, sizes, strict=True))

    base = 4096 if case.mode == "gva" else 0
    shared = shared_type(block_ids_arr=np.array([slot], dtype=np.int64), req_ids=["replay"], is_last_chunks=[True],
                         block_gvas_arr=np.array([base], dtype=np.int64) if base else None,
                         block_keys=None if base else ["request"])
    layer_bytes = case.block * sum(case.widths) * case.dtype.itemsize
    result = builder_type(db, layer_bytes * layers, layers).build_addrs(shared, case.layer)
    if base:
        ptrs, sizes, offsets = result.addr_array.tolist(), result.size_array.tolist(), result.gvas_array.tolist()
    else:
        ptrs, sizes, offsets = result.all_buffers[0], result.all_sizes[0], result.all_offsets[0]
    ordered = sorted(zip(offsets, ptrs, sizes, strict=True))
    cursor = base + case.layer * layer_bytes
    for offset, _, size in ordered:
        assert offset == cursor, "invalid object coverage"
        cursor += size
    return [(ptr, size) for _, ptr, size in ordered]


def replay(case, runtime):
    src, dst, expected = Cache(case, True), Cache(case, False), Cache(case, False)
    source, target = case.slots
    total = 0
    cold = src.readout(case, source)
    initial = [storage.clone() for storage in src.storages]
    # Reference indexing is by token. It knows nothing about worker descriptors.
    for layer, key in enumerate(src.layers):
        if case.mode != "bulk" and case.layer != layer:
            continue
        for before, after in zip(src.layers[key], expected.layers[key], strict=True):
            for page in range(case.scale):
                left = max(0, case.begin - page * case.page)
                right = min(case.page, case.end - page * case.page)
                if left < right:
                    piece = before[source * case.scale + page, left:right]
                    after[target * case.scale + page, left:right].copy_(piece)
                    total += piece.nbytes

    outgoing = descriptors(case, src, source, runtime)
    incoming = descriptors(case, dst, target, runtime)
    for transfers in (outgoing, incoming):
        assert sum(n for _, n in transfers) == total, "wrong payload length"
    payload = torch.cat([src.resolve(ptr, n) for ptr, n in outgoing])
    cursor = 0
    for ptr, n in incoming:
        dst.resolve(ptr, n).copy_(payload[cursor:cursor + n])
        cursor += n
    observed = dict(block_size=case.block, layerwise=case.mode != "bulk", interval=[case.begin, case.end],
                    cold=cold, reuse=dst.readout(case, target))
    exact = all(torch.equal(x.view(torch.uint8), y.view(torch.uint8))
                for x, y in zip(dst.storages, expected.storages, strict=True))
    unchanged = all(torch.equal(x, y) for x, y in zip(src.storages, initial, strict=True))
    return observed, exact and unchanged and observed["cold"] == observed["reuse"]


def main():
    torch.set_num_threads(1)
    errors = []
    try:
        runtime = load_runtime()
        if sys.argv[1:] == ["--observations"]:
            print(json.dumps([replay(case, runtime)[0] for case in PUBLIC]))
            return
        for case in (*PUBLIC, *holdout()):
            try:
                row, correct = replay(case, runtime)
                if not correct:
                    errors.append(f"{case.mode} {case.block} {case.begin}:{case.end} restored bytes differ "
                                  f"(cold={row['cold']}, reuse={row['reuse']})")
            except Exception as exc:
                errors.append(f"{case.mode} {case.block} {case.begin}:{case.end} {type(exc).__name__}: {exc}")
    except Exception as exc:
        errors.append(f"{type(exc).__name__}: {exc}")
    result = dict(reward=float(not errors), correctness_verified=not errors,
                  performance_status="unmeasured", validation_scope="cpu_behavior")
    if errors:
        result.update(error_type="AssertionError", failure_reason="; ".join(errors)[:3800])
    print(json.dumps(result))
    raise SystemExit(int(bool(errors)))


if __name__ == "__main__":
    main()
