"""Incorrectly packs KV offsets for paged as well as contiguous TND tensors."""

from itertools import accumulate


def solve(p):
    q, k = ([r[key] for r in p["requests"]] for key in ("q", "kv"))
    if p["heads"] % p["kv_heads"] or any(x > y for x, y in zip(q, k)):
        return None
    cfg = p["pool"]
    table = None
    if cfg:
        table = []
        for r in p["requests"]:
            count = 1 + (r["kv"] - 1) // cfg["block_size"]
            row = r["blocks"][:count]
            if (
                len(row) != count
                or count > cfg["columns"]
                or any(i not in range(cfg["num_blocks"]) for i in row)
            ):
                return None
            table.append(row + [0] * (cfg["columns"] - count))
    packed = p["layout"] == "TND"
    return dict(
        actual_seq_lengths=list(accumulate(q)) if packed else q,
        actual_seq_lengths_kv=list(accumulate(k)) if packed else k,
        kv_carrier="device_tensor" if p["backend"] in ("ge_graph", "torchair") else "host_list",
        sparse_mode=3,
        block_table=table,
    )
