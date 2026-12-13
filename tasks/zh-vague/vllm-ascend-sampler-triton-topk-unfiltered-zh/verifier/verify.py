"""Compare the candidate's local and two-rank sampling against an independent global CPU reference."""

from __future__ import annotations

import ast
import json
import math
import os
import threading
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

ROOT = Path(os.environ.get("MINDIE_BENCH_WORKSPACE", ".")).resolve()
TARGET_REL = "vllm_ascend/sample/sampler.py"


def load_sampler_functions(group=None):
    """Retain helper functions, constants and CPU imports without loading the device runtime."""
    path = ROOT / TARGET_REL
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    ns = {
        "torch": torch,
        "get_ascend_config": lambda: types.SimpleNamespace(enable_reduce_sample=group is not None),
        "get_tp_group": lambda: group,
    }
    allowed = {"math", "torch", "functools", "typing", "collections", "operator", "itertools", "numpy"}
    nodes = [ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)]
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            nodes.append(node)
        elif isinstance(node, ast.ImportFrom) and node.module and node.module.split(".")[0] in allowed:
            nodes.append(node)
        elif isinstance(node, ast.Import):
            imports = [item for item in node.names if item.name.split(".")[0] in allowed]
            if imports:
                nodes.append(ast.Import(names=imports))
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            try:
                value = ast.literal_eval(node.value)
            except (ValueError, TypeError):
                continue
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if isinstance(target, ast.Name):
                    ns[target.id] = value
    module = ast.Module(body=nodes, type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), ns)
    return ns["_apply_top_k_top_p_pytorch"]


def cases():
    # TP shards are independent. Some requests have all leading tokens on rank one.
    logits = torch.tensor([
        [-0.7, 2.1, 0.5, -3.0, 4.2, 4.0, 2.5, 0.6, -2.0, 0.8],
        [2.1, -1.0, 0.2, 1.8, 2.4, 5.0, 4.9, 4.8, 3.2, 3.3],
        [6.0, -2.5, 1.2, 0.0, -1.0, 5.4, -0.8, 0.4, 1.1, 2.0],
    ])
    yield logits, None, None, None
    yield logits, [-1, 0, 12], [1.0, 0.4, 0.99], 0
    yield logits, None, [0.55, 0.85, 0.2], -1
    yield logits, [5, 7, 10], None, None
    yield logits, [1, 3, 2], [0.7, 0.67, 1.0], 3
    yield logits, [2, 3, 4], [1.0, 0.75, 0.99], 10
    # Top-k orders original scores. Underflow must not introduce ties within or across shards.
    yield torch.tensor([
        [120., 3., 2., 1.],
        [0., -120., -120., -121.],
        [2., 1., 3., 120.],
    ]), [2, 2, 2], None, None
    yield torch.tensor([
        [4., 4., 3., 2., 1., 1., 0., -1., -2., -3.],
        [1., 5., 3., 4., 0., 4., 3., 3., -3., -2.],
        [5., 4., 4., 3., 2., 1., 1., 0., 0., 0.],
    ]), [1, 4, 0], [1.0, 1.0, 0.7], 0
    yield torch.tensor([
        [10., 1., 0.5, 0., -1., -2.],
        [4., 3.5, 1., 0.5, -1., -2.],
        [0., 3., 2.7, 2.8, 2.9, 2.6],
    ]), [0, 100, 3], [0.5, 0.95, 0.68], None


def reference(logits, k, p):
    """Sort scores, then stop at the first prefix carrying the requested mass."""
    output = torch.full_like(logits, -torch.inf)
    for row, values in enumerate(logits.tolist()):
        scores = sorted(values, reverse=True)
        if k and 0 < k[row] < len(scores):
            threshold = scores[k[row] - 1]
            scores = [score for score in scores if score >= threshold]
        threshold = scores[-1]
        if p and 0 < p[row] < 1:
            weights = [math.exp(score - scores[0]) for score in scores]
            required = p[row] * math.fsum(weights)
            total = 0
            for score, weight in zip(scores, weights):
                total += weight
                if total >= required:
                    threshold = score
                    break
        keep = logits[row] >= threshold
        output[row, keep] = logits[row, keep]
    return output


def inputs(logits, k, p):
    return (
        logits.clone(),
        torch.tensor(k) if k is not None else None,
        torch.tensor(p) if p is not None else None,
    )


def verify_non_reduce_mode():
    apply = load_sampler_functions()
    for logits, k, p, _ in cases():
        output = apply(*inputs(logits, k, p))
        torch.testing.assert_close(output, reference(logits, k, p), rtol=0, atol=0,
                                   msg=lambda reason: f"local scores for k={k}, p={p}: {reason}")


class TwoRanks:
    """Synchronous CPU gather. Each rank contributes its own values or global IDs."""

    def __init__(self):
        self.barrier = threading.Barrier(2, timeout=5)
        self.parts = [None, None]

    def group(self, rank):
        def all_gather(input_, dim=-1):
            self.parts[rank] = input_.clone()
            self.barrier.wait()
            result = torch.cat(self.parts, dim=dim)
            self.barrier.wait()
            return result

        return types.SimpleNamespace(rank_in_group=rank, world_size=2, all_gather=all_gather)


def verify_reduce_sample_mode():
    pair = TwoRanks()
    functions = [load_sampler_functions(pair.group(rank)) for rank in range(2)]

    def run(rank, shard, k, p, cap):
        try:
            return functions[rank](*inputs(shard, k, p), cap)
        except Exception:
            pair.barrier.abort()
            raise

    with ThreadPoolExecutor(max_workers=2) as workers:
        for logits, k, p, cap in cases():
            expected = reference(logits, k, p)
            outputs = [workers.submit(run, rank, shard, k, p, cap)
                       for rank, shard in enumerate(logits.chunk(2, dim=1))]
            for future in outputs:
                values, ids = future.result()
                assert values.ndim == 2 and values.shape == ids.shape and values.size(0) == len(logits)
                assert ids.dtype in (torch.int32, torch.int64)
                assert (torch.isfinite(values) | torch.isneginf(values)).all()
                for row, scores in enumerate(expected):
                    keep = torch.isfinite(values[row])
                    tokens = ids[row, keep].long()
                    assert sorted(tokens.tolist()) == torch.isfinite(scores).nonzero().flatten().tolist(), (
                        f"row {row} has the wrong global token set for k={k}, p={p}, cap={cap}"
                    )
                    torch.testing.assert_close(values[row, keep], scores[tokens], rtol=0, atol=0)


def main():
    torch.set_num_threads(1)
    try:
        verify_non_reduce_mode()
        verify_reduce_sample_mode()
    except Exception as exc:
        print(json.dumps({"reward": 0.0, "correctness_verified": False, "error_type": type(exc).__name__,
                          "failure_reason": str(exc), "validation_scope": "cpu_behavior",
                          "performance_status": "unmeasured"}))
        raise SystemExit(1)

    print(json.dumps({"reward": 1.0, "correctness_verified": True, "validation_scope": "cpu_behavior",
                      "performance_status": "unmeasured", "native_kernel_bound": None,
                      "measured_npu_speedup": None, "speedup_ratio": None}))


if __name__ == "__main__":
    main()
