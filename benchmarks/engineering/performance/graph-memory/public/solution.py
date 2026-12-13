def solve(payload):
    maximum = payload["max_batch"]
    width = payload["block_tokens"]
    graph = min((g for g in payload["graphs"] if g["size"] >= maximum), key=lambda g: g["size"])
    length = max(row[1] for step in payload["steps"] for row in step["requests"])
    per_request = (length + width - 1) // width
    cap = maximum
    peak = []
    for i, device in enumerate(payload["devices"]):
        fixed = device["fixed_bytes"] + sum(graph[name][i] for name in (
            "pool_bytes", "private_bytes", "workspace_bytes"
        ))
        peak.append(fixed + per_request * maximum * device["block_bytes"])
        cap = min(cap, (device["limit_bytes"] - fixed) // max(1, per_request * device["block_bytes"]))
    latency = max(graph["replay_us"])
    if latency > payload["sla_us"]:
        cap = 0
    return {
        "batch": max(cap, 0), "safe_ranges": [[1, cap]] if cap > 0 else [],
        "at_limit": {
            "order": [graph["size"]], "kv_blocks": per_request * maximum,
            "p95_us": latency, "peak_bytes": peak, "peak_stage": ["replay"] * len(peak),
        },
    }
