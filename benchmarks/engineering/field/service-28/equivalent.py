"""Emit a legal table with replicated tail pages and choose a mask from the request history."""


def solve(p):
    out = {
        "actual_seq_lengths": [],
        "actual_seq_lengths_kv": [],
        "sparse_mode": 2,
        "kv_carrier": "device_tensor" if p["backend"] in {"torchair", "ge_graph"} else "host_list",
    }
    if (p["heads"] // p["kv_heads"]) * p["kv_heads"] != p["heads"]:
        return None
    cfg = p["pool"]
    out["block_table"] = [] if cfg else None
    total_q = total_k = 0
    for r in p["requests"]:
        history = r["kv"] - r["q"]
        if history < 0:
            return None
        if history:
            out["sparse_mode"] = 3
        total_q += r["q"]
        total_k += r["kv"]
        packed = p["layout"] != "BSND"
        out["actual_seq_lengths"].append(total_q if packed else r["q"])
        out["actual_seq_lengths_kv"].append(total_k if packed and not cfg else r["kv"])
        if cfg:
            row = []
            left = r["kv"]
            for page in r["blocks"]:
                if left <= 0:
                    break
                if page not in range(cfg["num_blocks"]):
                    return None
                row.append(page)
                left -= cfg["block_size"]
            if left > 0 or len(row) > cfg["columns"]:
                return None
            row.extend([row[-1]] * (cfg["columns"] - len(row)))
            out["block_table"].append(row)
    return out
