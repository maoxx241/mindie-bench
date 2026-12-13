def solve(payload):
    p = payload
    graphs = sorted(p["graphs"], key=lambda g: g["size"])
    safe = []
    for b in range(1, p["max_batch"] + 1):
        graph = next(g for g in graphs if g["size"] >= b)
        longest = max(
            n + p["lookahead"] for step in p["steps"] for _, n, *_ in step["requests"][:b]
        )
        pages = b * -(-longest // p["block_tokens"])
        time = max(graph["replay_us"]) + (0 if p["async"] else max(s["submit_us"] for s in p["steps"]))
        peaks = []
        for i, card in enumerate(p["devices"]):
            quantum = card["quantum_bytes"]
            overhead = sum(-(-graph[k][i] // quantum) * quantum
                           for k in ("pool_bytes", "private_bytes", "workspace_bytes"))
            if p["async"]:
                overhead += -(-graph["workspace_bytes"][i] // quantum) * quantum
            peaks.append(card["fixed_bytes"] + pages * card["block_bytes"] + overhead)
        if time <= p["sla_us"] and all(n <= d["limit_bytes"] for n, d in zip(peaks, p["devices"])):
            safe.append(b)
    cap = max(safe, default=0)
    return dict(
        batch=cap, safe_ranges=[[1, cap]] if cap else [],
        at_limit=dict(order=[graph["size"]], kv_blocks=pages, p95_us=time,
                      peak_bytes=peaks, peak_stage=["replay"] * len(peaks)),
    )
