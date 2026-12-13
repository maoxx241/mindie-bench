"""Construct FIA metadata from the request lengths and active page prefixes."""

from itertools import accumulate


def solve(p):
    if p["heads"] % p["kv_heads"]:
        return None
    rows, pool = p["requests"], p["pool"]
    q, k = [r["q"] for r in rows], [r["kv"] for r in rows]
    if any(a > b for a, b in zip(q, k)):
        return None
    table = None
    if pool:
        table = []
        for r in rows:
            needed = (r["kv"] + pool["block_size"] - 1) // pool["block_size"]
            ids = r["blocks"][:needed]
            if len(ids) != needed or needed > pool["columns"]:
                return None
            if any(not 0 <= value < pool["num_blocks"] for value in ids):
                return None
            table.append(ids + [0] * (pool["columns"] - needed))
    if p["layout"] == "TND":
        q = list(accumulate(q))
        if not pool:
            k = list(accumulate(k))
    return dict(
        actual_seq_lengths=q,
        actual_seq_lengths_kv=k,
        kv_carrier="host_list" if p["backend"] in ("torch.ops.npu", "npugraph_ex") else "device_tensor",
        sparse_mode=3,
        block_table=table,
    )
