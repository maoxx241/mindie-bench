from collections import Counter, defaultdict
from itertools import groupby


def _inspect(p, cap):
    steps, width = p["steps"], p["block_tokens"]
    lag = p["release_lag"] if p["async"] else 0
    expiries = defaultdict(list)
    reservations = defaultdict(Counter)
    graphs = sorted(p["graphs"], key=lambda g: g["size"])
    ordered, times = [], []
    peak_pages = 0
    for i, step in enumerate(steps):
        for key, length in expiries.pop(i, ()):
            reservations[key][length] -= 1
            if not reservations[key][length]:
                del reservations[key][length]
            if not reservations[key]:
                del reservations[key]
        requests = step["requests"][:cap]
        if not requests:
            continue
        graph = next(g for g in graphs if g["size"] >= len(requests))
        if graph not in ordered:
            ordered.append(graph)
        proc = max(graph["replay_us"])
        combine = max if p["async"] else sum
        times.append(combine([proc, step["submit_us"]]))
        for name, length, group, shared in requests:
            prefix = shared // width
            exclusive = -(-(length + p["lookahead"]) // width) - prefix
            for key, amount in (((0, name), exclusive), ((1, group), prefix)):
                reservations[key][amount] += 1
                expiries[i + lag + 1].append((key, amount))
        peak_pages = max(peak_pages, sum(max(lengths) for lengths in reservations.values()))

    stats = dict(order=[g["size"] for g in ordered], kv_blocks=peak_pages,
                 p95_us=sorted(times, reverse=True)[len(times) // 20], peak_bytes=[], peak_stage=[])
    for i, device in enumerate(p["devices"]):
        page = device["quantum_bytes"]

        def rounded(n):
            return n + (-n % page)

        timeline = {}
        owners = {}
        for index, graph in enumerate(ordered):
            owners[("private", index)] = rounded(graph["private_bytes"][i])
            pool = ("pool", graph["pool"])
            owners[pool] = max(owners.get(pool, 0), rounded(graph["pool_bytes"][i]))
            timeline[f"capture/{graph['size']}"] = sum(owners.values()) + rounded(graph["temp_bytes"][i])
        buffer = max(rounded(g["workspace_bytes"][i]) for g in ordered)
        timeline["replay"] = sum(owners.values()) + buffer + (buffer if p["async"] else 0)
        stage = max(timeline, key=timeline.get)
        stats["peak_stage"].append(stage)
        stats["peak_bytes"].append(
            timeline[stage] + device["fixed_bytes"] + device["block_bytes"] * peak_pages
        )
    return stats


def solve(payload):
    good = []
    for n in range(1, payload["max_batch"] + 1):
        detail = _inspect(payload, n)
        if any(card["limit_bytes"] < v for card, v in zip(payload["devices"], detail["peak_bytes"])):
            continue
        if detail["p95_us"] <= payload["sla_us"]:
            good.append(n)
    groups = groupby(enumerate(good), lambda pair: pair[1] - pair[0])
    ranges = []
    for _, sequence in groups:
        members = [n for _, n in sequence]
        ranges.append([min(members), max(members)])
    return dict(batch=max(good, default=0), safe_ranges=ranges, at_limit=detail)
