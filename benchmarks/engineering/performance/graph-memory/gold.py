from bisect import bisect_left
from collections import defaultdict, deque


def _blocks(p, batch):
    lag = p["release_lag"] if p["async"] else 0
    width = p["block_tokens"]
    history = deque(maxlen=lag + 1)
    peak = 0
    for step in p["steps"]:
        history.append(step["requests"][:batch])
        private, shared = defaultdict(int), defaultdict(int)
        for requests in history:
            for rid, length, key, common in requests:
                full = common // width
                pages = (length + p["lookahead"] + width - 1) // width
                shared[key] = max(shared[key], full)
                private[rid] = max(private[rid], pages - full)
        peak = max(peak, sum(private.values()) + sum(shared.values()))
    return peak


def _peaks(p, order, blocks):
    peaks, phases = [], []
    for rank, device in enumerate(p["devices"]):
        alignment = device["quantum_bytes"]

        def size(graph, name):
            amount = graph[name][rank]
            return -(-amount // alignment) * alignment

        used = device["fixed_bytes"] + device["block_bytes"] * blocks
        pools = defaultdict(int)
        high, stage, scratch = -1, "", 0
        for graph in order:
            pool = graph["pool"]
            reserve = size(graph, "pool_bytes")
            used += size(graph, "private_bytes") + max(0, reserve - pools[pool])
            pools[pool] = max(reserve, pools[pool])
            now = used + size(graph, "temp_bytes")
            if now > high:
                high, stage = now, f"capture/{graph['size']}"
            scratch = max(scratch, size(graph, "workspace_bytes"))
        now = used + scratch * (2 if p["async"] else 1)
        if now > high:
            high, stage = now, "replay"
        peaks.append(high)
        phases.append(stage)
    return peaks, phases


def solve(payload):
    p = payload
    graphs = {g["size"]: g for g in p["graphs"]}
    sizes = sorted(graphs)
    spans = []
    for batch in range(1, p["max_batch"] + 1):
        blocks = _blocks(p, batch)
        times, order = [], {}
        for step in p["steps"]:
            count = min(batch, len(step["requests"]))
            if count:
                bucket = sizes[bisect_left(sizes, count)]
                order[bucket] = graphs[bucket]
                latency = max(graphs[bucket]["replay_us"])
                host = step["submit_us"]
                times.append(max(latency, host) if p["async"] else latency + host)
        p95 = sorted(times)[(95 * len(times) - 1) // 100]
        peaks, phases = _peaks(p, order.values(), blocks)
        if p95 <= p["sla_us"] and all(
            peak <= device["limit_bytes"] for peak, device in zip(peaks, p["devices"])
        ):
            if spans and spans[-1][1] == batch - 1:
                spans[-1][1] = batch
            else:
                spans.append([batch, batch])
    return {
        "safe_ranges": spans, "batch": spans[-1][1] if spans else 0,
        "at_limit": dict(order=list(order), kv_blocks=blocks, p95_us=p95,
                         peak_bytes=peaks, peak_stage=phases),
    }
