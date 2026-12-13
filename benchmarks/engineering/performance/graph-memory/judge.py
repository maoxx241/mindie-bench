"""Profile fixtures and small, independent block-identity and phase enumeration."""

from random import Random


def _trace(seed: int) -> dict:
    rng = Random(seed)
    cards = rng.randint(1, 4)
    cap = rng.randint(3, 9)
    width = rng.choice([4, 8, 16])
    sizes = sorted({1, cap + rng.randrange(3), *rng.choices(range(2, cap), k=3)})
    profiles = []
    for size in sizes:
        def sample(n):
            return [rng.randrange(n) for _ in range(cards)]
        profiles.append(dict(
            size=size, pool=rng.choice(["global", "shared", "shared"]),
            pool_bytes=sample(450), private_bytes=sample(70), temp_bytes=sample(500),
            workspace_bytes=sample(180), replay_us=sample(100),
        ))
    rng.shuffle(profiles)
    devices = [
        dict(fixed_bytes=rng.randrange(150), block_bytes=rng.randint(3, 16),
             limit_bytes=rng.randrange(900, 2350), quantum_bytes=rng.choice([1, 8, 64]))
        for _ in range(cards)
    ]
    catalog = [(f"s{i}", rng.choice(["s1", "other", None]), rng.randrange(3 * width))
               for i in range(cap + 3)]
    steps = []
    for i in range(rng.randint(4, 24)):
        requests = []
        for name, prefix, common in rng.sample(catalog, cap if not i else rng.randrange(cap + 1)):
            n = rng.randint(1, 5 * width)
            requests.append([name, common + n, prefix, common if prefix else 0])
        steps.append(dict(requests=requests, submit_us=rng.randrange(40)))
    if seed % 3:
        rng.shuffle(steps)
    return {
        "devices": devices, "graphs": profiles, "max_batch": cap,
        "block_tokens": width, "lookahead": rng.randrange(width + 1),
        "async": bool(seed % 2), "release_lag": rng.randrange(4),
        "sla_us": rng.randrange(62, 131), "steps": steps,
    }


def _graph(size, latency=12, pool="p", reserve=35, private=3, scratch=0, workspace=10):
    return dict(size=size, pool=pool, replay_us=[latency], pool_bytes=[reserve],
                private_bytes=[private], temp_bytes=[scratch], workspace_bytes=[workspace])


def _step(count, start=0, submit=4):
    return dict(requests=[
        [f"id{i}", 17 + i, "id0", 15 if i % 2 else 16] for i in range(start, start + count)
    ], submit_us=submit)


def _base(**overrides):
    return {
        "max_batch": 4, "block_tokens": 8, "lookahead": 1, "release_lag": 1, "async": True,
        "steps": [_step(4)], "sla_us": 15,
        "graphs": [_graph(3), _graph(2, 19), _graph(4, scratch=150), _graph(1)],
        "devices": [dict(fixed_bytes=100, block_bytes=8, quantum_bytes=16, limit_bytes=320)],
        **overrides,
    }


def cases() -> list[dict]:
    probes = [
        _base(), _base(**{"async": False}), _base(sla_us=19), _base(sla_us=11),
        _base(steps=[_step(4), _step(0), _step(4, 4)], release_lag=2),
        _base(steps=[_step(4), _step(0), _step(4, 4)], release_lag=1),
        _base(steps=[_step(4), _step(2), _step(1), _step(3)]),
        _base(steps=[_step(1), _step(2), _step(3), _step(4)]),
        _base(steps=[_step(4), _step(1)], graphs=[_graph(1, pool="p1"), _graph(4, pool="p2")]),
        _base(steps=[_step(4), _step(1)], graphs=[_graph(1), _graph(4)]),
        _base(steps=[_step(4, submit=120)] + [_step(0), _step(4)] * 19),
        _base(steps=[_step(4, submit=120)] + [_step(0), _step(4)] * 18),
        _base(graphs=[_graph(4, scratch=32)]),
        _base(graphs=[_graph(4, scratch=0, workspace=0)]),
        _base(graphs=[_graph(4, reserve=2**55 + 1)]),
        _base(graphs=[_graph(4)], devices=[
            dict(fixed_bytes=100, block_bytes=8, quantum_bytes=16, limit_bytes=260)
        ]),
        _base(graphs=[_graph(4)], devices=[
            dict(fixed_bytes=100, block_bytes=8, quantum_bytes=16, limit_bytes=259)
        ]),
        _base(graphs=[_graph(4)], steps=[_step(4), _step(4, 4)], release_lag=1,
              sla_us=16, **{"async": False}),
        _base(graphs=[_graph(4)], steps=[_step(4), _step(4, 4)], release_lag=1, sla_us=16),
        _base(graphs=[_graph(4, private=0, workspace=0, scratch=16),
                      _graph(1, private=16, workspace=0, scratch=0)], steps=[_step(4), _step(1)]),
        _base(graphs=[_graph(4, workspace=1, private=0, reserve=0)], steps=[_step(4)]),
        _base(graphs=[_graph(4)], steps=[
            dict(requests=[["a", 8, None, 0], ["b", 8, None, 0], ["c", 8, None, 0], ["d", 8, None, 0]],
                 submit_us=1),
            dict(requests=[["d", 16, None, 0], ["a", 16, None, 0]], submit_us=1),
        ]),
    ]
    return probes + [_trace(85101 + i) for i in range(18)]


def _expected_at(p, cap):
    recorded = []
    allocations = []
    captures = []
    lag = p["release_lag"] if p["async"] else 0
    for step in p["steps"]:
        pages = set()
        requests = step["requests"][:cap]
        for name, length, prefix, common in requests:
            positions = length + p["lookahead"]
            for index, first in enumerate(range(0, positions, p["block_tokens"])):
                if first + p["block_tokens"] <= common:
                    pages.add(("prefix", prefix, index))
                else:
                    pages.add(("request", name, index))
        allocations.append(pages)
        if requests:
            choices = {g["size"]: g for g in p["graphs"] if g["size"] >= len(requests)}
            graph = choices[min(choices)]
            if graph not in captures:
                captures.append(graph)
            submit = step["submit_us"]
            recorded.append(max(max(submit, t) if p["async"] else submit + t for t in graph["replay_us"]))
    live = max(len(set().union(*allocations[max(0, k - lag): k + 1])) for k in range(len(allocations)))
    percentile = min(t for t in recorded if 100 * sum(x <= t for x in recorded) >= 95 * len(recorded))
    peaks, stages = [], []
    for i, device in enumerate(p["devices"]):
        page = device["quantum_bytes"]

        def size(g, key):
            full, tail = divmod(g[key][i], page)
            return page * (full + int(tail > 0))

        def persistent(prefix):
            pools = {graph["pool"] for graph in prefix}
            total = sum(size(graph, "private_bytes") for graph in prefix)
            for tag in pools:
                total += max(size(graph, "pool_bytes") for graph in prefix if graph["pool"] == tag)
            return total

        curve = []
        for k, g in enumerate(captures):
            curve.append((persistent(captures[:k + 1]) + size(g, "temp_bytes"), f"capture/{g['size']}"))
        slot = max(size(g, "workspace_bytes") for g in captures)
        curve.append((persistent(captures) + (2 if p["async"] else 1) * slot, "replay"))
        high = max(value for value, _ in curve)
        phases = [name for value, name in curve if value == high]
        peaks.append(high + device["fixed_bytes"] + device["block_bytes"] * live)
        stages.append(phases[0])
    return dict(order=[g["size"] for g in captures], kv_blocks=live,
                p95_us=percentile, peak_bytes=peaks, peak_stage=stages)


def _expected(p):
    eligible = set()
    for limit in range(1, p["max_batch"] + 1):
        audit = _expected_at(p, limit)
        margins = [d["limit_bytes"] - peak for d, peak in zip(p["devices"], audit["peak_bytes"])]
        if min(margins) >= 0 and audit["p95_us"] <= p["sla_us"]:
            eligible.add(limit)
    starts = sorted(i for i in eligible if i - 1 not in eligible)
    ends = sorted(i for i in eligible if i + 1 not in eligible)
    return dict(safe_ranges=[list(pair) for pair in zip(starts, ends)],
                batch=max(eligible, default=0), at_limit=audit)
def _same(expected, actual):
    if type(expected) is not type(actual):
        return False
    if isinstance(expected, dict):
        return expected.keys() == actual.keys() and all(_same(v, actual[k]) for k, v in expected.items())
    if isinstance(expected, list):
        return len(expected) == len(actual) and all(_same(a, b) for a, b in zip(expected, actual))
    return expected == actual


def verify(payload: dict, prediction: object) -> bool:
    return _same(_expected(payload), prediction)
