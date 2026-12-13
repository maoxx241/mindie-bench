"""Reproduce the dense FP32 calibration on a trusted CPU worker.

[Role] Compare both public tensors and the private oracle with an independent upstream implementation.
[Invariants] Run only the CPU golden function from the digest-bound upstream test. No candidate code.
[Timeouts & Locks] Five visible probes, twelve regressions and 1024 deterministic comparisons.
[Side-Effect Policy] No network, device allocations, checkout writes or sampling of production seeds.
"""

import argparse
import ast
import hashlib
import json
import random
import runpy
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REFERENCE_SHA = "2cfef3ba7a40c10ec7bd4df2ccdc293d1e57a0d435da238929a42765bd30d60c"


def pinned_golden(path, torch):
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != REFERENCE_SHA:
        raise ValueError("wrong upstream reference")
    tree = ast.parse(source)
    tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "golden"]
    if len(tree.body) != 1:
        raise ValueError("missing golden helper")
    namespace = {"torch": torch}
    exec(compile(tree, "test_flash_attn_precision.py", "exec"), namespace)
    return namespace["golden"]


def serial(batch, call, torch, golden):
    """Adapt the single-size upstream helper to each live request in a mixed batch."""
    q = torch.tensor(batch["query"], dtype=torch.float32, device="cpu")
    dim = q.size(-1)
    k, v = (torch.tensor(batch[name], dtype=q.dtype, device=q.device)[..., :dim]
            for name in ("key_cache", "value_cache"))
    if batch["layout_kv"] == "PA_BNBD":
        k, v = k.transpose(1, 2), v.transpose(1, 2)
    table = torch.tensor(batch["block_table"], dtype=torch.int32, device=q.device)
    rows = []
    for i, end in enumerate(call["query_start_loc_gpu"][1:]):
        cursor = len(rows)
        if end <= cursor:
            continue
        # golden applies dim**-0.5, so absorb any extra model-specific multiplier into Q.
        tokens = q[cursor:end] * (dim**0.5 * batch["softmax_scale"])
        dense = golden(tokens, k, v, table[i:i + 1], [call["seq_lens_gpu"][i]],
                       batch["sliding_window"], end - cursor, batch["causal"])
        rows.extend(dense.tolist())
    return rows


def check(reference):
    import torch

    torch.set_num_threads(1)
    golden = pinned_golden(reference, torch)
    judge = runpy.run_path(str(ROOT / "judge.py"))
    observed = json.loads((ROOT / "public/traffic.json").read_bytes())
    samples = random.Random(81291).sample(range(1 << 31), 1024)
    fixed = judge["cases"]()
    batches = [r["input"] for r in observed] + fixed + [judge["_trace"](i) for i in samples]
    worst = 0.0
    for i, batch in enumerate(batches):
        answers = [serial(batch, call, torch, golden) for call in batch["calls"]]
        if not judge["verify"](batch, answers):
            raise ValueError(f"dense reference mismatch on sample {i}")
        expected = [judge["_dense"](batch, call) for call in batch["calls"]]
        dense = torch.tensor(answers, dtype=torch.float64, device="cpu")
        difference = dense - torch.tensor(expected, dtype=dense.dtype, device=dense.device)
        worst = max(worst, difference.abs().max().item())
        if i < len(observed):
            recorded = torch.tensor(observed[i]["serial"], dtype=dense.dtype, device=dense.device)
            torch.testing.assert_close(dense, recorded, rtol=0, atol=1e-5)
    return dict(public=len(observed), fixed=len(fixed), generated=len(samples), max_abs=worst)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, required=True)
    print(json.dumps(check(parser.parse_args().reference)))
