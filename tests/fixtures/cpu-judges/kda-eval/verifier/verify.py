"""External L2 KDA judge. Reference tensors stay in the controller process."""

import itertools
import json
import os
import subprocess
import sys
from pathlib import Path

import torch

ALLOWED_FILES = {"vllm_ascend/ops/triton/kda/kda.py"}

# Candidate stdout is data only. Never import candidate code into the judge
# or deserialize a pickle supplied by the candidate.
WORKER = """
import json, runpy, sys, torch

def unpack(value):
    if not isinstance(value, dict):
        return value
    dtype = getattr(torch, value["dtype"])
    return torch.tensor(value["data"], dtype=dtype).reshape(value["shape"])

func = runpy.run_path(sys.argv[1])[sys.argv[2]]
results = []
for case in json.load(sys.stdin):
    inputs = {k: unpack(v) for k, v in case.items()}
    before = {k: v.clone() for k, v in inputs.items() if isinstance(v, torch.Tensor)}
    tensors = func(**inputs)
    if any(not torch.equal(v, inputs[k]) for k, v in before.items()):
        raise ValueError("mutated inputs")
    results.append([[str(t.dtype), list(t.shape), t.detach().float().flatten().tolist()] for t in tensors])
print(json.dumps(results, allow_nan=False))
"""


def pack(value):
    if isinstance(value, torch.Tensor):
        return dict(dtype=str(value.dtype).split(".")[-1], shape=list(value.shape), data=value.flatten().tolist())
    raise TypeError(type(value).__name__)


def matches(raw, expected: torch.Tensor) -> bool:
    if not isinstance(raw, list) or len(raw) != 3:
        return False
    dtype, shape, values = raw
    if type(shape) is not list or any(type(i) is not int for i in shape):
        return False
    if dtype != str(expected.dtype) or shape != list(expected.shape) or not isinstance(values, list):
        return False
    if len(values) != expected.numel() or not all(type(v) in (int, float) for v in values):
        return False
    try:
        result = torch.tensor(values, dtype=torch.float64)
    except OverflowError:
        return False
    if not torch.isfinite(result).all():
        return False
    return torch.allclose(result, expected.double().flatten(), atol=1e-5, rtol=1e-5)


def evaluate(inputs, references) -> set[str]:
    root = Path(os.environ["MINDIE_BENCH_WORKSPACE"]).resolve(strict=True)
    source = root / next(iter(ALLOWED_FILES))
    if not source.is_file() or source.is_symlink() or not source.resolve().is_relative_to(root):
        return {"missing source"}
    process = subprocess.run(
        [sys.executable, "-I", "-B", "-c", WORKER, str(source), ENTRY],
        cwd=root, env={key: os.environ[key] for key in (
            "PATH", "HOME", "TMPDIR", "TORCH_DEVICE_BACKEND_AUTOLOAD", "OMP_NUM_THREADS", "MKL_NUM_THREADS"
        ) if key in os.environ},
        input=json.dumps(inputs, default=pack).encode(), capture_output=True, timeout=120,
    )
    if process.returncode != 0 or len(process.stdout) > 8_388_608:
        return {"candidate execution"}
    try:
        results = json.loads(process.stdout)
    except (ValueError, RecursionError):
        return {"invalid tensor response"}
    if not isinstance(results, list) or len(results) != len(inputs):
        return {"incorrect batch count"}
    failures = set()
    for result, reference in zip(results, references, strict=True):
        if not isinstance(result, list) or len(result) != len(reference):
            return {"incorrect tensor count"}
        for field, raw, expected in zip(FIELDS, result, reference, strict=True):
            if not matches(raw, expected):
                failures.add(field)
    return failures


def verdict(inputs, targets):
    failures = evaluate(inputs, targets)
    print(json.dumps({"cases": len(inputs), "mismatches": sorted(failures)}))
    result = {"reward": float(not failures), "validation_scope": "cpu_tensor_correctness",
              "verification_status": "failed" if failures else "completed"}
    if failures:
        result["failure_reason"] = "KDA mismatch: " + ", ".join(sorted(failures))
    print(json.dumps(result))
    return int(bool(failures))


ENTRY = "chunk_kda_varlen_mixed_continuation"
FIELDS = ("attention output", "physical cache")


def reference(case):
    lengths = case["cu_seqlens"].diff().tolist()
    q, k, v, g, beta = [
        case[name][0].double() if case["q"].ndim == 4 else case[name].double()
        for name in ("q", "k", "v", "g", "beta")
    ]
    slots = case["continuation_slot_map"]
    owners = range(len(lengths)) if slots is None else slots.tolist()
    scale = q.shape[-1] ** -0.5 if case["scale"] is None else case["scale"]
    cache = case["initial_state"]
    if cache is None:
        cache = torch.zeros(len(lengths), q.shape[1], v.shape[-1], q.shape[-1])
    cache = cache.double().clone()
    out = torch.empty_like(v)
    # No chunk decomposition. Consume the physical slot stream token by token.
    stream = itertools.chain.from_iterable(itertools.repeat(slot, n) for slot, n in zip(owners, lengths))
    for t, slot in enumerate(stream):
        h = cache[slot] * g[t].exp()[:, None, :]
        residual = v[t] - (h * k[t][:, None, :]).sum(-1)
        cache[slot] = h + (residual * beta[t][:, None])[:, :, None] * k[t][:, None, :]
        out[t] = (cache[slot] * q[t][:, None, :]).sum(-1) * scale
    return out.float().reshape_as(case["v"]), cache.float()


def batches():
    gen = torch.Generator().manual_seed(88352)
    for lengths, slots, nslots, size, packed, scale in [
        ([17, 1, 1, 0, 5, 1, 1], [3, 1, 3, 3, 1, 3, 3], 6, 8, True, 0.19),
        ([0, 7, 3, 1, 1], [2, 2, 1, 2, 1], 3, 3, False, None),
        ([9, 1, 5], None, 0, 4, True, None),
        ([1, 1, 1, 1], [0, 1, 1, 0], 2, 1, False, 0.7),
        ([0, 0, 0], [2, 0, 1], 5, 16, True, None),
        ([14], [2], 4, 4, False, 0.31),
    ]:
        shape = ((1,) if packed else ()) + (sum(lengths), 3)
        yield dict(
            q=torch.randn(*shape, 11, generator=gen) * 0.3,
            k=torch.randn(*shape, 11, generator=gen) * 0.2,
            v=torch.randn(*shape, 7, generator=gen) * 0.4,
            g=-torch.rand(*shape, 11, generator=gen) * 0.5,
            beta=torch.rand(*shape, generator=gen),
            cu_seqlens=torch.tensor(list(itertools.accumulate(lengths, initial=0)), dtype=torch.int32),
            initial_state=torch.randn(nslots, 3, 7, 11, generator=gen) * 0.2 if nslots else None,
            continuation_slot_map=torch.tensor(slots, dtype=torch.int32) if slots is not None else None,
            chunk_size=size, scale=scale,
        )


def main():
    inputs = list(batches())
    # Same request, different sequence and chunk boundaries.
    inputs.append(dict(inputs[-1], chunk_size=5, cu_seqlens=torch.tensor([0, 5, 6, 14], dtype=torch.int32),
                       continuation_slot_map=torch.tensor([2, 2, 2], dtype=torch.int32)))
    targets = [reference(case) for case in inputs]
    if any(not torch.equal(a, b) for a, b in zip(targets[-1], targets[-2])):
        raise RuntimeError("reference changed on request split")
    if sys.argv[1:] == ["--control"]:
        cache = targets[0][1]
        if not torch.equal(cache[0], inputs[0]["initial_state"][0]):
            raise RuntimeError("inactive slot changed")
        raw = [str(cache.dtype), list(cache.shape), inputs[0]["initial_state"].flatten().tolist()]
        if matches(raw, cache):
            raise RuntimeError("stale cache accepted")
        print("KDA eval control OK")
        return 0
    return verdict(inputs, targets)


if __name__ == "__main__":
    raise SystemExit(main())
