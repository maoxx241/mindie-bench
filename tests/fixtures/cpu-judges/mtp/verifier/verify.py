# [Role] Independent CPU behavior oracle for the historical regression.
# [Invariants] Only executed tensor/state assertions establish success; helpers remain candidate code.
# [Timeouts & Locks] Parent verifier bounds the isolated process; no locks or background jobs.
# [Side-Effect Policy] Reads candidate sources; no NPU initialization or hardware performance claims.

"""Behavior oracle for MTP draft slot-mapping capacity (vllm-ascend #14024).

Construct the candidate BlockTable and execute real CPU slot addressing on each
rank. Feed whole tensor storage into the draft groups used during graph warmup.
Legal capacities can differ when one side keeps alignment slack. No particular
helper name, formula or exact allocation length establishes correctness.
"""

import ast
import copy
import json
import os
import types
from pathlib import Path

ROOT = Path(os.environ.get("MINDIE_BENCH_WORKSPACE", "."))
BLOCK_TABLE = "vllm_ascend/worker/block_table.py"
PROPOSER = "vllm_ascend/spec_decode/llm_base_proposer.py"
REQUIRED = {BLOCK_TABLE: "BlockTable", PROPOSER: "AscendSpecDecodeBaseProposer"}
BUILTIN_DECORATORS = {"staticmethod": staticmethod, "classmethod": classmethod, "property": property}
BLOCK = 16


def parse(relative):
    path = ROOT / relative
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def find_class(tree, name):
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == name:
            return node
    raise AssertionError(f"{name} is not defined at module level")


def define_function(node, namespace, filename):
    """Define one function; a default that needs an absent collaborator leaves it undefined."""
    previous = namespace.get(node.name, define_function)
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    try:
        module = ast.fix_missing_locations(ast.Module(body=[future, node], type_ignores=[]))
        exec(compile(module, filename, "exec"), namespace)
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
                value = ast.literal_eval(node.value)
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
                value = ast.literal_eval(item.value)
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


def block_table_factory(tree, dcp_world_size, rank):
    import numpy as np
    import torch

    class CpuGpuBuffer:
        def __init__(self, *size, dtype, device, pin_memory):
            self.cpu = torch.zeros(*size, dtype=dtype)
            self.gpu = torch.zeros(*size, dtype=dtype)
            self.np = self.cpu.numpy()

        def copy_to_gpu(self, n=None):
            if n is None:
                return self.gpu.copy_(self.cpu)
            self.gpu[:n].copy_(self.cpu[:n])
            return self.gpu[:n]

    namespace = candidate_namespace({
        "np": np, "torch": torch, "CpuGpuBuffer": CpuGpuBuffer, "PAD_SLOT_ID": -1,
        "cdiv": lambda a, b: -(-a // b),
        "get_dcp_group": lambda: types.SimpleNamespace(world_size=dcp_world_size, rank_in_group=rank),
        "get_decode_context_model_parallel_world_size": lambda: dcp_world_size,
        "UniformTypeKVCacheSpecs": type("UniformTypeKVCacheSpecs", (), {}),
        "MambaSpec": type("MambaSpec", (), {}),
    })
    cls = load_class(tree, "BlockTable", namespace, BLOCK_TABLE)
    namespace["BlockTable"] = cls
    return cls, namespace


def proposer_factory(tree, block_globals, world_size):
    """Allow either a local calculation or a shared helper exported by the block table."""
    import torch

    name = "AscendSpecDecodeBaseProposer"
    init = next(node for node in find_class(tree, name).body
                if isinstance(node, ast.FunctionDef) and node.name == "__init__")
    namespace = candidate_namespace({
        "torch": torch,
        "get_dcp_group": block_globals["get_dcp_group"],
        "get_decode_context_model_parallel_world_size": lambda: world_size,
        "cdiv": block_globals["cdiv"],
    })
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module in (
            "vllm_ascend.worker.block_table", "worker.block_table"
        ):
            for symbol in node.names:
                if symbol.name in block_globals:
                    namespace[symbol.asname or symbol.name] = block_globals[symbol.name]
        if isinstance(node, ast.ImportFrom) and node.module in ("vllm_ascend.worker", "worker"):
            for symbol in node.names:
                if symbol.name == "block_table":
                    namespace[symbol.asname or symbol.name] = types.SimpleNamespace(**block_globals)
        if isinstance(node, ast.Import):
            for symbol in node.names:
                if symbol.name == "vllm_ascend.worker.block_table" and symbol.asname:
                    namespace[symbol.asname] = types.SimpleNamespace(**block_globals)
    cls = load_class(tree, name, namespace, PROPOSER)
    namespace[name] = cls
    targets = {("self", "slot_mapping_group"), ("self", "seq_lens_group"), ("self", "query_start_loc_group")}
    provided = {
        ("name", "self"), ("name", "vllm_config"), ("name", "device"), ("name", "runner"),
        ("name", "pass_hidden_states_to_model"), ("self", "runner"), ("self", "num_speculative_tokens"),
        ("self", "vllm_config"), ("self", "speculative_config"), ("self", "device"), ("self", "dcp_size"),
    }
    allocate = define_function(init_slice(init, targets, provided, tree), namespace, PROPOSER)
    assert allocate is not None, "proposer buffer statements reference unavailable names"
    return cls, allocate


def check_mapping(table, count, reqs, world, rank, interleave):
    """Check indices as well as admission. Include a transition between physical pages."""
    import numpy as np
    import torch

    indices, positions, expected = [], [], []
    for r in range(reqs):
        pages = [r + 3, 2 * reqs + 1 - r, 3 * reqs + r + 2]
        table.add_row(pages, r)
        size = count // reqs + (r < count % reqs)
        start = BLOCK * world - 3 + r % 3
        for pos in range(start, start + size):
            indices.append(r)
            positions.append(pos)
            page, offset = divmod(pos, BLOCK * world)
            stripe, inner = divmod(offset, interleave)
            local, owner = divmod(stripe, world)
            expected.append(pages[page] * BLOCK + local * interleave + inner if owner == rank else -1)
    table.commit_block_table(reqs)
    table.slot_mapping.cpu.fill_(-33)
    table.compute_slot_mapping_draft(np.asarray(indices, dtype=np.int64), np.asarray(positions, dtype=np.int64))
    reference = torch.tensor(expected, dtype=torch.int32)
    torch.testing.assert_close(table.slot_mapping.cpu[:count], reference, atol=0, rtol=0)
    if world == 1:
        torch.testing.assert_close(table.slot_mapping.gpu[:count], reference, atol=0, rtol=0)


def check_draft_groups(cls, allocate, table, tokens, requests, steps, world):
    import torch

    class BatchTables(list):
        @property
        def block_tables(self):
            return self

    device = torch.device("cpu")
    spec = types.SimpleNamespace(num_speculative_tokens=steps, method="mtp")
    runner = types.SimpleNamespace(
        max_num_tokens=tokens, max_num_reqs=requests, pin_memory=False, dcp_size=world,
        input_batch=types.SimpleNamespace(block_table=BatchTables([table])),
    )
    config = types.SimpleNamespace(
        scheduler_config=types.SimpleNamespace(max_num_batched_tokens=tokens, max_num_seqs=requests),
        speculative_config=spec, parallel_config=types.SimpleNamespace(decode_context_parallel_size=world),
    )
    runner.vllm_config = config
    proposer = cls.__new__(cls)
    proposer.__dict__.update(runner=runner, num_speculative_tokens=steps, device=device, dcp_size=world,
                             speculative_config=spec, vllm_config=config, max_num_tokens=tokens)
    allocate(proposer, vllm_config=config, device=device, pass_hidden_states_to_model=True, runner=runner)
    mapping = table.slot_mapping.gpu
    mapping.copy_(torch.arange(mapping.numel(), dtype=mapping.dtype))
    # Reproduce full-width source copies and independent persistent state for every step.
    # The metadata groups retain the existing graph padding even when drafting is short.
    expected = []
    for kind, minimum in (("slot_mapping_group", mapping.numel()),
                          ("seq_lens_group", tokens + 2 * requests),
                          ("query_start_loc_group", tokens + 2 * requests)):
        group = getattr(proposer, kind)
        assert len(group) == steps, f"{kind} needs one buffer per draft step"
        for i in range(steps):
            slot = group[i]
            assert isinstance(slot, torch.Tensor) and slot.ndim == 1 and slot.dtype == torch.int32
            assert slot.numel() >= minimum, f"{kind}[{i}] holds {slot.numel()}, needs at least {minimum}"
            if kind == "slot_mapping_group":
                slot[:minimum].copy_(mapping)
                slot[minimum:].fill_(-1)
                torch.testing.assert_close(slot[:minimum], mapping, atol=0, rtol=0)
            marker = len(expected) + 1
            slot.fill_(marker)
            expected.append((slot, marker))
    for slot, marker in expected:
        assert (slot == marker).all(), "draft groups overwrite other live metadata"


def exercise(trees):
    import torch

    failures = []
    # Non-DCP paths consume the normal scheduler budget. DCP expands each request
    # with the remaining draft steps before computing addresses on its own rank.
    probes = (
        (1, 20, 4, 0), (1, 20, 4, 1), (1, 20, 4, 5),
        (2, 17, 3, 2), (2, 17, 3, 7), (4, 92, 6, 4), (4, 8192, 4, 5),
    )
    for world in (1, 2, 4):
        for rank in range(world):
            cls, block_globals = block_table_factory(trees[BLOCK_TABLE], world, rank)
            if rank == 0:
                proposer, allocate = proposer_factory(trees[PROPOSER], block_globals, world)
            for size, tokens, reqs, steps in probes:
                if size != world:
                    continue
                interleave = 2 if world == 2 else 1
                required = tokens + (max(steps - 1, 0) * reqs if world > 1 else 0)
                try:
                    table = cls(
                        block_size=BLOCK, max_num_reqs=reqs, max_num_blocks_per_req=8,
                        max_num_batched_tokens=tokens, pin_memory=False, device="cpu", kernel_sizes=[BLOCK],
                        num_speculative_tokens=steps, cp_kv_cache_interleave_size=interleave,
                    )
                    for target in (table.slot_mapping.cpu, table.slot_mapping.gpu):
                        assert target.dtype == torch.int32 and target.ndim == 1
                        assert target.numel() >= required, f"slot mapping holds {target.numel()}, needs {required}"
                    if tokens < 8192:
                        check_mapping(table, required, reqs, world, rank, interleave)
                    if steps and rank == 0:
                        check_draft_groups(proposer, allocate, table, tokens, reqs, steps, world)
                except Exception as exc:
                    failures.append(f"DCP{world} rank {rank}, MTP{steps}, batch {tokens}x{reqs}: "
                                    f"{type(exc).__name__}: {exc}")
    return failures


def main():
    failures, trees = [], {}
    for relative, name in REQUIRED.items():
        try:
            trees[relative] = parse(relative)
            find_class(trees[relative], name)
        except (OSError, SyntaxError, AssertionError) as exc:
            failures.append(f"{relative}: {type(exc).__name__}: {exc}")
    if not failures:
        import numpy  # noqa: F401 - absent runtime must crash as infrastructure.
        import torch

        torch.set_num_threads(1)
        try:
            failures.extend(exercise(trees))
        except Exception as exc:
            failures.append(f"{type(exc).__name__}: {exc}")
    if failures:
        print(json.dumps({"reward": 0.0, "validation_scope": "cpu_behavior", "correctness_verified": False,
                          "performance_status": "unmeasured", "error_type": "AssertionError",
                          "failure_reason": "; ".join(failures)[:4096]}))
        raise SystemExit(1)
    print(json.dumps({"reward": 1.0, "correctness_verified": True, "validation_scope": "cpu_behavior",
                      "performance_status": "unmeasured", "native_kernel_bound": None,
                      "measured_npu_speedup": None, "speedup_ratio": None}))


if __name__ == "__main__":
    main()
