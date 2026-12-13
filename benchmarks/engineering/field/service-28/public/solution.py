"""Construct launch arguments for the model's attention layer."""

from itertools import accumulate


def solve(payload):
    rows, pool = payload["requests"], payload["pool"]
    q = [row["q"] for row in rows]
    kv = [row["kv"] for row in rows]
    if payload["heads"] % payload["kv_heads"] or any(a > b for a, b in zip(q, kv)):
        return None
    table = None
    if pool:
        table = [(r["blocks"] + [-1] * pool["columns"])[: pool["columns"]] for r in rows]
    return {
        "actual_seq_lengths": list(accumulate(q)) if payload["layout"] == "TND" else q,
        "actual_seq_lengths_kv": kv,
        "kv_carrier": "host_list",
        "sparse_mode": 2,
        "block_table": table,
    }
