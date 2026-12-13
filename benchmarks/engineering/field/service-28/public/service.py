"""A3 inference replay. Use the saved traffic window or a JSON batch with --stdin."""

import json
import sys
from pathlib import Path

from solution import solve

# The serving model appends q tokens to an existing context. kv includes the append.
KERNEL = "torch_npu.npu_fused_infer_attention_score"
PROFILE = {
    "dtype": "bf16",
    "head_dim": 128,
    "mask": "2048x2048 upper triangle, strictly above diagonal",
    "sparse_modes": [2, 3],
    "layouts": ["BSND", "TND"],
    "page_sizes": [16, 32, 64],
    "page_table": "contiguous int32 [batch, pool.columns]",
}
KV_INPUTS = {"host_list": "Python list", "device_tensor": "NPU tensor"}
ENGINES = {
    "torch.ops.npu": "eager",
    "npugraph_ex": "operator replay",
    "torchair": "GE, reuse graph with dynamic KV lengths",
    "ge_graph": "GE, reuse graph with dynamic KV lengths",
}


def cpu_probe(batch, bases):
    # Diagnostic model with Q = K = 0, V[t] = base + t. Causal attention weights are uniform.
    outputs = []
    for row, base in zip(batch["requests"], bases):
        values = [base + i for i in range(row["kv"])]
        first = row["kv"] - row["q"]
        if first < 0:
            return None
        outputs.append([sum(values[: i + 1]) / (i + 1) for i in range(first, len(values))])
    return outputs


def launch(batch):
    args = solve(batch)
    if args is None:
        return {"route": "reject invalid request metadata"}
    pool = batch["pool"]
    return {
        "route": KERNEL,
        "execution": ENGINES[batch["backend"]],
        "layout": batch["layout"],
        "block_size": pool["block_size"] if pool else None,
        "kv_binding": KV_INPUTS[args["kv_carrier"]],
        "arguments": args,
    }


def replay(event):
    batch = event["input"]
    return {
        "id": event["id"],
        "current_launch": launch(batch),
        "cpu_reference": cpu_probe(batch, event["bases"]),
        "recorded_device_trace": event.get("capture"),
    }


if __name__ == "__main__":
    batches = (
        json.load(sys.stdin)
        if "--stdin" in sys.argv
        else json.loads(Path(__file__).with_name("traffic.json").read_text(encoding="utf-8"))
    )
    for event in batches:
        print(json.dumps(replay(event), ensure_ascii=False))
