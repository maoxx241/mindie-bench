def solve(payload):
    p = payload
    width = p["block_tokens"]
    safe = []
    for b in range(1, p["max_batch"] + 1):
        live = {}
        times, order = [], {}
        maximum = 0
        for t, step in enumerate(p["steps"]):
            requests = step["requests"][:b]
            if requests:
                choices = [g for g in p["graphs"] if g["size"] >= len(requests)]
                graph = min(choices, key=lambda g: g["size"])
                order[graph["size"]] = graph
                host, chip = step["submit_us"], max(graph["replay_us"])
                times.append(max(host, chip) if p["async"] else host + chip)
            end = t + (p["release_lag"] if p["async"] else 0)
            for name, length, key, shared in requests:
                total = -(-(length + p["lookahead"]) // width)
                for n in range(total):
                    identity = ("p", key, n) if n < shared // width else ("r", name, n)
                    live[identity] = end
            maximum = max(maximum, sum(expires >= t for expires in live.values()))
        times.sort()
        percentile = times[-1 - len(times) // 20]
        amounts = []
        for r, device in enumerate(p["devices"]):
            total = device["fixed_bytes"] + maximum * device["block_bytes"]
            page = device["quantum_bytes"]
            work, heaps = 0, {}
            for g in order.values():
                total += -(-g["private_bytes"][r] // page) * page
                work = max(work, -(-g["workspace_bytes"][r] // page) * page)
                pool = g["pool"]
                heaps[pool] = max(heaps.get(pool, 0), -(-g["pool_bytes"][r] // page) * page)
            amounts.append(total + sum(heaps.values()) + work * (1 + int(p["async"])))
        if percentile <= p["sla_us"] and all(v <= d["limit_bytes"] for d, v in zip(p["devices"], amounts)):
            if safe and safe[-1][-1] + 1 == b:
                safe[-1][-1] = b
            else:
                safe.append([b, b])
    return dict(
        batch=safe[-1][1] if safe else 0, safe_ranges=safe,
        at_limit=dict(order=list(order), kv_blocks=maximum, p95_us=percentile,
                      peak_bytes=amounts, peak_stage=["replay"] * len(amounts)),
    )
