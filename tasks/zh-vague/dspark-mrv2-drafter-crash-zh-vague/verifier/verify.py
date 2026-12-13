# [Role] Independent CPU behavior oracle for the historical regression.
# [Invariants] Only executed tensor/state assertions establish success; helpers remain candidate code.
# [Timeouts & Locks] Parent verifier bounds the isolated process; no locks or background jobs.
# [Side-Effect Policy] Reads candidate sources; no NPU initialization or hardware performance claims.

"""Behavior oracle for the DSpark MRV2 drafter crash (vllm-ascend #14696).

Executes the workspace's DeepseekV4Model buffer allocation and the DSA DSpark
SWA index path on CPU with minimal collaborators. Sources without the target
classes fail before any runtime is needed; once they exist, a missing torch
runtime exits without a reward line and is recorded as infrastructure.
"""

import ast
import copy
import json
import os
import types
from pathlib import Path
from unittest.mock import patch

ROOT = Path(os.environ.get("MINDIE_BENCH_WORKSPACE", "."))
MODEL = "vllm_ascend/models/deepseek_v4/model.py"
DSA = "vllm_ascend/attention/dsa_v1.py"
REQUIRED = {MODEL: "DeepseekV4Model", DSA: "AscendDSAMetadataBuilder"}
BUILTIN_DECORATORS = {"staticmethod": staticmethod, "classmethod": classmethod, "property": property}


def parse(relative):
    path = ROOT / relative
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def find_class(tree, name):
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == name:
            return node
    raise AssertionError(f"{name} is not defined at module level")


def define(nodes, namespace, filename):
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    module = ast.Module(body=[future, *nodes], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), filename, "exec"), namespace)


def define_function(node, namespace, filename):
    """Define one function; a default that needs an absent collaborator leaves it undefined."""
    previous = namespace.get(node.name, define_function)
    try:
        define([node], namespace, filename)
        return namespace[node.name]
    except NameError:
        return None
    finally:
        if previous is define_function:
            namespace.pop(node.name, None)
        else:
            namespace[node.name] = previous


def candidate_namespace(values):
    """Give extracted classes real module globals (dataclass/typing resolve here)."""
    import sys
    module = types.ModuleType(f"_behavior_candidate_{len(sys.modules)}")
    module.__dict__.update(values)
    sys.modules[module.__name__] = module
    return module.__dict__


def literal_constant(node):
    """Retain immutable method tables without executing top-level initialization."""
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id == "frozenset" and not node.keywords and len(node.args) <= 1):
        return frozenset(ast.literal_eval(node.args[0])) if node.args else frozenset()
    return ast.literal_eval(node)


def load_support(tree, namespace, filename):
    """Load candidate helpers, including classes, without module imports/initialization.

    Unrelated hardware definitions may need unavailable bases/defaults; leave those
    deferred. An exercised dependency still raises visibly at the behavior boundary.
    AST selection is only an execution boundary and never a success criterion.
    """
    namespace.setdefault("__name__", "__main__")
    # CPU-safe imports used by extracted helpers retain their normal aliases.
    # Imported hardware/runtime collaborators remain the explicitly injected seam.
    allowed = {"collections", "contextlib", "dataclasses", "enum", "functools", "itertools",
               "math", "typing", "types", "numpy", "torch", "copy", "operator", "numbers"}
    for node in tree.body:
        if isinstance(node, ast.Import):
            aliases = [alias for alias in node.names
                       if alias.name.split(".")[0] in allowed
                       and (alias.asname or alias.name.split(".")[0]) not in namespace]
            selected = ast.Import(names=aliases) if aliases else None
        elif isinstance(node, ast.ImportFrom) and node.module and node.module.split(".")[0] in allowed:
            aliases = [alias for alias in node.names if (alias.asname or alias.name) not in namespace]
            selected = ast.ImportFrom(module=node.module, names=aliases, level=node.level) if aliases else None
        else:
            selected = None
        if selected is not None:
            module = ast.Module(body=[selected], type_ignores=[])
            exec(compile(ast.fix_missing_locations(module), filename, "exec"), namespace)
    pending = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name not in namespace:
                pending.append(node)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            try:
                value = literal_constant(node.value)
            except (ValueError, TypeError):
                continue
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if isinstance(target, ast.Name):
                    namespace.setdefault(target.id, value)
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    while pending:
        deferred = []
        for node in pending:
            try:
                module = ast.Module(body=[future, node], type_ignores=[])
                exec(compile(ast.fix_missing_locations(module), filename, "exec"), namespace)
            except (NameError, AttributeError):
                deferred.append(node)
        if len(deferred) == len(pending):
            break
        pending = deferred


def load_class(tree, name, namespace, filename):
    """Rebuild a class from its methods; only methods the oracle calls must be definable."""
    load_support(tree, namespace, filename)
    cls = type(name, (), {})
    for item in find_class(tree, name).body:
        if isinstance(item, (ast.Assign, ast.AnnAssign)) and item.value is not None:
            try:
                value = literal_constant(item.value)
            except (ValueError, TypeError):
                continue
            targets = item.targets if isinstance(item, ast.Assign) else [item.target]
            for target in targets:
                if isinstance(target, ast.Name):
                    setattr(cls, target.id, value)
            continue
        if not isinstance(item, ast.FunctionDef):
            continue
        method = copy.deepcopy(item)
        wrappers = [d.id for d in method.decorator_list if isinstance(d, ast.Name) and d.id in BUILTIN_DECORATORS]
        method.decorator_list = []
        function = define_function(method, namespace, filename)
        if function is not None:
            for wrapper in wrappers:
                function = BUILTIN_DECORATORS[wrapper](function)
            setattr(cls, item.name, function)
    return cls


def keys(node, context, helpers, expanded=frozenset()):
    """Trace ordinary helper calls and in-place construction of persistent groups."""
    found = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, context):
            found.add(("name", sub.id))
        if (isinstance(sub, ast.Attribute) and isinstance(sub.ctx, context)
                and isinstance(sub.value, ast.Name) and sub.value.id == "self"):
            found.add(("self", sub.attr))
        if context is ast.Store:
            target = None
            if isinstance(sub, ast.Subscript) and isinstance(sub.ctx, ast.Store):
                target = sub.value
            if (isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute)
                    and sub.func.attr in {"append", "extend", "insert"}):
                target = sub.func.value
            if isinstance(target, ast.Name):
                found.add(("name", target.id))
            elif (isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name)
                  and target.value.id == "self"):
                found.add(("self", target.attr))
        if not isinstance(sub, ast.Call):
            continue
        callee = ast.unparse(sub.func)
        if callee in expanded or callee not in helpers:
            continue
        helper = helpers[callee]
        parameters = helper.args.posonlyargs + helper.args.args
        if callee.startswith("self.") and parameters and parameters[0].arg in ("self", "cls"):
            parameters = parameters[1:]
        bindings = dict(zip((a.arg for a in parameters), sub.args))
        bindings.update((kw.arg, kw.value) for kw in sub.keywords if kw.arg)

        class BindArguments(ast.NodeTransformer):
            def visit_Name(self, name):
                return copy.deepcopy(bindings.get(name.id, name))

        body = BindArguments().visit(ast.Module(body=copy.deepcopy(helper.body), type_ignores=[]))
        found |= keys(body, context, helpers, expanded | {callee})
    return found


def init_slice(init, targets, provided, support):
    """Backward slice of __init__ statements that produce the target attributes."""
    helpers = {}
    for node in support.body:
        if isinstance(node, ast.FunctionDef):
            helpers[node.name] = node
        elif isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(item, ast.FunctionDef):
                    helpers[f"{node.name}.{item.name}"] = item
                    if init in node.body:
                        helpers[f"self.{item.name}"] = item
    hits = [index for index, stmt in enumerate(init.body) if keys(stmt, ast.Store, helpers) & targets]
    if not hits:
        raise AssertionError(f"__init__ never assigns {sorted(attr for _, attr in targets)}")
    needed, picked = set(targets), []
    for stmt in reversed(init.body[: hits[-1] + 1]):
        if keys(stmt, ast.Store, helpers) & needed:
            picked.append(stmt)
            needed |= keys(stmt, ast.Load, helpers) - provided
    function = copy.deepcopy(init)
    function.name, function.decorator_list, function.returns = "_init_slice", [], None
    function.body = picked[::-1]
    return function


class Speculative:
    def __init__(self, method, eagle, draft_model):
        self.method, self._eagle, self._draft_model = method, eagle, draft_model
        self.num_speculative_tokens = 3

    def use_eagle(self):
        return self._eagle

    def use_dspark(self):
        # The pinned V2 speculator checks the dedicated predicate before EAGLE.
        return self.method == "dspark"

    def use_dflash(self):
        return self.method == "dflash"

    def uses_draft_model(self):
        return self._draft_model


def check_target_residual(model, wrapper_cls, group, tokens, hc_mult, hidden, dtype):
    """Drive the candidate forward and draft getter with a deterministic final decoder layer."""
    import torch

    class Decoder:
        layer_idx = 0

        def __call__(self, *args, **kwargs):
            return self.result.clone(), None

    wrapper = wrapper_cls.__new__(wrapper_cls)
    wrapper.model = model
    layer = Decoder()
    model.start_layer, model.end_layer, model.layers = 0, 1, [layer]
    model.aux_hidden_state_layers = ()
    model.embed_tokens = lambda ids: torch.zeros(len(ids), hidden, dtype=dtype)
    model.hc_mult = hc_mult
    model.norm_eps = model.hc_eps = 1e-6
    model.hc_head_fn = torch.zeros(hc_mult, hc_mult * hidden)
    model.hc_head_scale, model.hc_head_base = torch.ones(1), torch.zeros(hc_mult)
    model.norm = torch.nn.Identity()
    context = types.SimpleNamespace(_EXTRA_CTX=types.SimpleNamespace(flash_comm_v1_enabled=False))
    with patch.dict("sys.modules", {"vllm_ascend.ascend_forward_context": context}):
        for step, count in enumerate((tokens, tokens // 2, tokens)):
            # Distinct exactly representable values on each pass expose stale buffers and missing rows.
            values = (torch.arange(count * hc_mult * hidden) % 61 + 64 * step).to(dtype)
            layer.result = values.reshape(count, hc_mult, hidden)
            incoming = None if group.is_first_rank else {"hidden_states": torch.zeros_like(layer.result)}
            model.forward(torch.arange(count), torch.arange(count), incoming)
            actual = wrapper.get_mtp_target_hidden_states()
            if (not isinstance(actual, torch.Tensor) or actual.dtype != dtype
                    or not torch.equal(actual[:count], values.reshape(count, -1))):
                raise AssertionError(f"target residual mismatch at step {step} for {count} tokens")


def check_mtp_hidden_buffer(trees):
    import torch

    tree = trees[MODEL]
    init = next(
        (item for item in find_class(tree, "DeepseekV4Model").body
         if isinstance(item, ast.FunctionDef) and item.name == "__init__"),
        None,
    )
    assert init is not None, "DeepseekV4Model has no __init__"
    namespace = candidate_namespace({"torch": torch, "nn": torch.nn})
    model_cls = load_class(tree, "DeepseekV4Model", namespace, MODEL)
    wrapper_cls = load_class(tree, "AscendDeepseekV4ForCausalLM", namespace, MODEL)
    provided = {("name", "self"), ("name", "vllm_config"), ("name", "prefix"), ("self", "device")}
    build_buffer = define_function(
        init_slice(init, {("self", "_mtp_hidden_buffer")}, provided, tree), namespace, MODEL
    )
    assert build_buffer is not None, "_mtp_hidden_buffer statements reference unavailable names"
    cases = [
        ("PP last rank + DSpark (use_eagle)", True, Speculative("dspark", True, False), True),
        ("PP last rank + draft model", True, Speculative("draft_model", False, True), True),
        ("PP last rank + MTP", True, Speculative("mtp", True, False), True),
        ("PP last rank + EAGLE3", True, Speculative("eagle3", True, False), True),
        ("PP last rank + EAGLE", True, Speculative("eagle", True, False), True),
        ("non-last PP rank + MTP", False, Speculative("mtp", True, False), False),
        ("non-last PP rank + draft model", False, Speculative("draft_model", False, True), False),
        ("non-last PP rank + DSpark", False, Speculative("dspark", True, False), False),
        ("PP last rank without speculative decoding", True, None, False),
        ("PP last rank + ngram (no target hidden states)", True, Speculative("ngram", False, False), False),
    ]
    failures = []
    for i, (label, last_rank, speculative, allocated) in enumerate(cases):
        dtype = torch.bfloat16 if i % 2 else torch.float32
        tokens, hc_mult, hidden = 5 + i, 2 if i % 2 else 4, 8
        stages = 1 if i == 3 else 3
        group = types.SimpleNamespace(
            is_last_rank=last_rank, is_first_rank=stages == 1 or (not last_rank and i % 2 == 0),
            world_size=stages, rank_in_group=stages - 1 if last_rank else i % 2,
        )
        namespace["get_pp_group"] = lambda group=group: group
        config = types.SimpleNamespace(
            model_config=types.SimpleNamespace(
                hf_config=types.SimpleNamespace(
                    hc_mult=hc_mult, hidden_size=hidden, vocab_size=32,
                    rms_norm_eps=1e-6, hc_eps=1e-6, num_hidden_layers=1,
                ),
                dtype=dtype,
            ),
            scheduler_config=types.SimpleNamespace(max_num_batched_tokens=tokens),
            speculative_config=speculative,
            quant_config=None,
        )
        model = model_cls.__new__(model_cls)
        model.device = torch.device("cpu")
        build_buffer(model, vllm_config=config, prefix="model")
        buffer = getattr(model, "_mtp_hidden_buffer", "missing")
        if allocated:
            ok = (
                isinstance(buffer, torch.Tensor)
                and buffer.ndim == 2 and buffer.shape[0] >= tokens
                and buffer.shape[1] == hc_mult * hidden and buffer.dtype == dtype
            )
            if ok:
                check_target_residual(model, wrapper_cls, group, tokens, hc_mult, hidden, dtype)
        else:
            ok = buffer is None
        if not ok:
            expected = f"tensor[{tokens}, {hc_mult * hidden}]" if allocated else "None"
            got = tuple(buffer.shape) if isinstance(buffer, torch.Tensor) else repr(buffer)
            failures.append(f"_mtp_hidden_buffer for {label}: expected {expected}, got {got}")
    return failures


def expected_swa_indices(block_table, seq_lens, query_lens, window, block_size, width):
    import torch

    rows = []
    for row, (seq_len, query_len) in enumerate(zip(seq_lens, query_lens)):
        start = max(seq_len - query_len - window, 0)
        visible = seq_len - start
        slots = [
            int(block_table[row][(start + col) // block_size]) * block_size + (start + col) % block_size
            if col < visible else -1
            for col in range(width)
        ]
        rows.extend([slots] * query_len)
    return torch.tensor(rows, dtype=torch.int32).unsqueeze(1)


class DecodeDeviceOperator:
    """Non-A5 decode helpers in the pinned device_op.py pass the builder tensors through."""

    @staticmethod
    def get_dsa_decode_cu_seqlens_ori_kv(
        decode_ratio_to_sas_metadata, cache_key, seq_lens, num_decodes, zero_i32, fallback_cu_seqlens
    ):
        return fallback_cu_seqlens

    @staticmethod
    def get_dsa_decode_cu_seqlens_cmp_kv(cmp_kv_tensor):
        return cmp_kv_tensor


def unexpected_compression(*args, **kwargs):
    raise AssertionError("unexpected compression in the DSpark SWA decode path")


def check_dspark_swa_indices(trees):
    import torch

    tree = trees[DSA]
    namespace = candidate_namespace({"torch": torch})
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and (function := define_function(node, namespace, DSA)):
            namespace[node.name] = function
    namespace.update(
        AscendDSAReqMetadata=types.SimpleNamespace,
        DeviceOperator=DecodeDeviceOperator,
        get_full_cos_and_sin_dsa=unexpected_compression,
    )
    builder_cls = load_class(tree, "AscendDSAMetadataBuilder", namespace, DSA)
    init = next(item for item in find_class(tree, "AscendDSAMetadataBuilder").body
                if isinstance(item, ast.FunctionDef) and item.name == "__init__")
    failures = []
    # Preserve the cache writes of the device builders without running the hardware kernels.
    def sas_metadata(metadata_cache, layer_name, *args, **kwargs):
        return metadata_cache.setdefault(layer_name, torch.empty(0, dtype=torch.int32))

    def qli_metadata(metadata_cache, *args, **kwargs):
        return metadata_cache.setdefault("qli", torch.empty(0, dtype=torch.int32))

    for window, draft, storage, first, changed in [
        (6, 3, 4, ([9, 14], [3, 3]), ([11, 16], [2, 1])),
        (9, 4, 8, ([4, 18, 12], [1, 4, 2]), ([9, 22, 15], [4, 2, 3])),
        (126, 4, 16, ([131, 9], [4, 1]), ([143, 15], [1, 4])),
    ]:
        config = types.SimpleNamespace(hf_config=types.SimpleNamespace(sliding_window=window))
        speculative = types.SimpleNamespace(num_speculative_tokens=draft)
        vllm_config = types.SimpleNamespace(model_config=config, speculative_config=speculative)
        spec = types.SimpleNamespace(storage_block_size=storage, block_size=4 * storage)
        builder = builder_cls.__new__(builder_cls)
        builder.__dict__.update(
            common_ratio_to_sas_metadata={}, num_prefills=0, compressor_ratio=1,
            _zero_i32=torch.zeros(1, dtype=torch.int32),
            cu_seqlens_ori_kv=torch.tensor([]), cu_seqlens_cmp_kv=torch.tensor([]),
            model_config=config, speculative_config=speculative, vllm_config=vllm_config,
            storage_block_size=storage, logical_block_size=spec.block_size, kv_cache_spec=spec,
            _build_sas_metadata=sas_metadata, _build_qli_metadata=qli_metadata,
        )
        # Begin cold, then independently change the page table and the request lengths.
        # Both SAS cache reuse and explicit invalidation must produce fresh SWA indices.
        common = types.SimpleNamespace(causal=False)
        for step, (lengths, queries) in enumerate((first, first, changed)):
            n, count = len(lengths), sum(queries)
            table = [[(17 * j + i + 9 * min(step, 1)) % 23 for j in range(12)] for i in range(n)]
            starts = torch.tensor([sum(queries[:i]) for i in range(n + 1)], dtype=torch.int32)
            builder.block_table = torch.tensor(table, dtype=torch.int32)
            builder.seq_lens = torch.tensor(lengths, dtype=torch.int32)
            builder.num_decodes = n
            builder.num_actual_tokens = builder.num_decode_tokens = count
            builder.start_pos_prefill = torch.zeros(n + 1, dtype=torch.int32)
            builder.slot_mapping = torch.arange(count, dtype=torch.int32)
            common.__dict__.update(
                num_reqs=n, num_actual_tokens=count, num_input_tokens=count,
                query_start_loc=starts, query_start_loc_cpu=starts.clone(),
                block_table_tensor=builder.block_table, seq_lens=builder.seq_lens,
                _seq_lens_cpu=builder.seq_lens.clone(), seq_lens_cpu=builder.seq_lens.clone(),
            )
            args = common, common._seq_lens_cpu, None, torch.zeros(count, 1), torch.zeros(count, 1)
            try:
                metadata = builder.build_req_metadata(*args)
            except AttributeError as exc:
                # An equivalent repair may initialize an alias on the builder.
                # Evaluate only the assignment actually needed on this decode path.
                if exc.obj is not builder or ("self", exc.name) not in keys(init, ast.Store, {}):
                    raise
                provided = {("self", key) for key in vars(builder)}
                selected = init_slice(init, {("self", exc.name)}, provided, tree)
                setup = define_function(selected, namespace, DSA)
                setup(builder, kv_cache_spec=spec, layer_names=[], vllm_config=vllm_config,
                      device=torch.device("cpu"))
                metadata = builder.build_req_metadata(*args)
            indices = getattr(metadata, "dspark_swa_indices", None)
            if (not isinstance(indices, torch.Tensor) or indices.dtype != torch.int32 or indices.ndim != 3
                    or indices.shape[:2] != (count, 1) or indices.shape[-1] < window + draft
                    or indices.shape[-1] % 128):
                failures.append("missing or incompatible DSpark index tensor")
                continue
            expected = expected_swa_indices(table, lengths, queries, window, storage, indices.shape[-1])
            if not torch.equal(indices, expected):
                failures.append(f"DSpark storage slots differ on step {step} with page size {storage}")
    return failures


def main():
    failures, trees = [], {}
    error_types = []
    for relative, class_name in REQUIRED.items():
        try:
            trees[relative] = parse(relative)
            find_class(trees[relative], class_name)
        except (OSError, SyntaxError, AssertionError) as exc:
            error_types.append(type(exc).__name__)
            failures.append(f"{relative}: {type(exc).__name__}: {exc}")
    if not failures:
        import torch

        torch.set_num_threads(1)

        for check in (check_mtp_hidden_buffer, check_dspark_swa_indices):
            try:
                failures.extend(check(trees))
            except Exception as exc:  # noqa: BLE001 - any source defect is a judged failure.
                error_types.append(type(exc).__name__)
                failures.append(f"{check.__name__}: {type(exc).__name__}: {exc}")
    if failures:
        print(json.dumps({"reward": 0.0, "validation_scope": "cpu_behavior", "correctness_verified": False,
                          "performance_status": "unmeasured", "error_type": error_types[0] if error_types else "AssertionError",
                          "failure_reason": "; ".join(failures)[:4096]}))
        raise SystemExit(1)
    print(json.dumps({"reward": 1.0, "correctness_verified": True, "validation_scope": "cpu_behavior",
                      "performance_status": "unmeasured", "native_kernel_bound": None,
                      "measured_npu_speedup": None, "speedup_ratio": None}))


if __name__ == "__main__":
    main()
