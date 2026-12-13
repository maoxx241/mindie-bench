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


ENTRY = "chunk_kda_varlen_prefill_recurrence"
FIELDS = ("residuals", "incoming checkpoints", "terminal states")


def reference(case):
    k, v, g, beta = [case[key].squeeze(0) if case["k"].ndim == 4 else case[key]
                     for key in ("k", "v", "g", "beta")]
    offsets = case["cu_seqlens"].tolist()
    shape = (len(offsets) - 1, k.shape[1], v.shape[-1], k.shape[-1])
    states = torch.zeros(shape, dtype=torch.float64)
    if case["initial_state"] is not None:
        states.copy_(case["initial_state"])
    residuals = torch.zeros_like(v)
    checkpoints = []
    for row, (start, stop) in enumerate(itertools.pairwise(offsets)):
        for t in range(start, stop):
            if (t - start) % case["chunk_size"] == 0:
                checkpoints.append(states[row].clone())
            states[row].mul_(g[t].double().exp()[:, None, :])
            key = k[t].double().unsqueeze(-1)
            update = beta[t].double()[:, None] * (v[t].double() - (states[row] @ key).squeeze(-1))
            residuals[t] = update
            states[row].add_(update[..., None] @ key.transpose(-1, -2))
    saved = torch.stack(checkpoints).float() if checkpoints else states[:0].float()
    return residuals.reshape_as(case["v"]), saved, states.float()


def batches():
    gen = torch.Generator().manual_seed(73918)
    for lengths, size, heads, dim, value_dim, packed, cold in [
        ([19, 37, 11], 16, 4, 16, 16, True, False),
        ([0, 5, 0, 1, 9, 0], 4, 2, 7, 5, False, False),
        ([4, 8, 4], 4, 2, 5, 7, True, True),
        ([1, 1, 1], 1, 3, 3, 9, False, True),
        ([15, 1, 17], 8, 1, 4, 6, True, False),
        ([0, 0], 16, 2, 5, 9, True, False),
    ]:
        shape = ((1,) if packed else ()) + (sum(lengths), heads)
        yield dict(
            k=torch.randn(*shape, dim, generator=gen) * 0.18,
            v=torch.randn(*shape, value_dim, generator=gen) * 0.5,
            g=-torch.rand(*shape, dim, generator=gen) * 0.4,
            beta=torch.rand(*shape, generator=gen),
            cu_seqlens=torch.tensor(list(itertools.accumulate(lengths, initial=0)), dtype=torch.int32),
            initial_state=None if cold else torch.randn(len(lengths), heads, value_dim, dim, generator=gen) * 0.2,
            chunk_size=size,
        )


def main():
    inputs = list(batches())
    # Change all following requests without disturbing the first request.
    altered = {key: val.clone() if isinstance(val, torch.Tensor) else val for key, val in inputs[0].items()}
    first = int(altered["cu_seqlens"][1])
    altered["v"][:, first:].mul_(-7)
    altered["g"][:, first:].sub_(1)
    inputs.append(altered)
    targets = [reference(case) for case in inputs]
    if not torch.equal(targets[0][2][0], targets[-1][2][0]):
        raise RuntimeError("reference leaked a following request")
    if sys.argv[1:] == ["--control"]:
        incoming = targets[0][1]
        if not torch.equal(incoming[0], inputs[0]["initial_state"][0]) or len(incoming) != 6:
            raise RuntimeError("checkpoint origin control")
        wrong = [str(incoming.dtype), list(incoming.shape), incoming.roll(1, 0).flatten().tolist()]
        if matches(wrong, incoming):
            raise RuntimeError("shifted checkpoint accepted")
        print("KDA seed control OK")
        return 0
    return verdict(inputs, targets)


if __name__ == "__main__":
    raise SystemExit(main())
