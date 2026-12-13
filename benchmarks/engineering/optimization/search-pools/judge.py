"""Trusted enumeration of deployment choices with exact post-merge network and HBM limits."""

from collections import defaultdict
from fractions import Fraction
from heapq import heappop, heappush
from random import Random


def _point(name, dies, output, *, prep=2, builds=("g",), traffic=()):
    n = len(dies)
    runs = [dict(tokens=t, extra_bytes=[60] * n, p95_us=10,
                 traffic=list(traffic[i]) if i < len(traffic) else []) for i, t in enumerate(output)]
    return dict(name=name, dies=dies, prepare_s=prep, builds=list(builds),
                resident_bytes=[40] * n, capture_bytes=[60] * n, runs=runs)


def _pool(name, *choices):
    return dict(name=name, points=list(choices))


def _data(*pools, budget=6, links=None, baseline=(100, 100), hbm=(100, 100, 100)):
    return dict(pools=list(pools), budget_s=budget, build_s={"g": 2, "h": 2, "cached": 0},
                loads=[dict(baseline_tokens=v, sla_us=10) for v in baseline],
                hbm_bytes=list(hbm), links=links or [[6, 6, 10]])


def _combo(shift=5, shared=True, budget=6):
    a = _point("one", [0], [120, 100], traffic=[[[0, 0, 5, 6, 1]]])
    b = _point("one", [1], [100, 120], builds=("g",) if shared else ("h",),
               traffic=[[[0, shift, 9, 2, 6]]])
    wide = _point("two", [1, 0], [500, 210])
    return _data(_pool("west", a, wide), _pool("east", b), budget=budget)


def _wire(*rows, shift=0, caps=None):
    packets = [[0, a + shift, b + shift, tx, rx] for a, b, tx, rx in rows]
    flow = _point("compiled", [2], [100, 100], traffic=[packets, [[0, 1, 2, 6, 1]]])
    return _data(_pool("source", flow), links=caps)


def _compete(*options, baseline=(100, 100)):
    cfgs = [_point(f"cfg-{i}", [0], scores, prep=sec) for i, (scores, sec) in enumerate(options)]
    return _data(_pool("bank", *cfgs), baseline=baseline)


def _memory(field):
    config = _point("capture", [2, 0], [55, 80])
    config["resident_bytes"][0] += 20
    if field == "capture":
        config["capture_bytes"][0] += 1
    if field == "replay":
        config["runs"][1]["extra_bytes"][1] += 1
    if field == "sla":
        config["runs"][1]["p95_us"] += 1
    return _data(_pool("a", config), hbm=(100, 90, 120))


def _trace(seed: int) -> dict:
    rng = Random(seed)
    n = rng.randint(2, 4)
    pools = []
    groups = rng.randint(3, 5)
    hbm = [rng.randint(80, 160) for _ in range(6)]
    bounds = [[rng.randint(6, 11), rng.randint(6, 11), rng.randint(10, 15)] for _ in range(2)]
    names = rng.sample(range(300), groups)
    for i, name in enumerate(names):
        cfgs = []
        for j in range(rng.randint(2, 3)):
            reference = i == j == 0
            dies = rng.sample(range(len(hbm)), 1 if reference else rng.choice((1, 1, 2)))
            permanent = [rng.randint(10, 50) for _ in dies]
            temp = [hbm[d] - v for d, v in zip(dies, permanent)]
            cfg = _point(str(j), dies, [rng.randrange(90, 301) for _ in range(n)],
                         builds=rng.sample(("g", "h", "cached"), rng.randint(0, 2)),
                         prep=rng.randint(0, 3))
            cfg["resident_bytes"] = permanent
            cfg["capture_bytes"] = [rng.randint(1, m) for m in temp]
            if not reference and rng.randrange(15) == 0:
                cfg["capture_bytes"][0] = temp[0] + 1
            for k, run in enumerate(cfg["runs"]):
                run["p95_us"] = rng.randint(5, 10)
                run["extra_bytes"] = [rng.randrange(m + 1) for m in temp]
                if not reference and rng.randrange(26) == 0:
                    run["extra_bytes"][-1] = temp[-1] + 1
                if not reference and rng.randrange(23) == 0:
                    run["p95_us"] = 11
                epoch = (1 << 58) + k * 400
                for _ in range(1 if reference else rng.randrange(4)):
                    begin = epoch + rng.randrange(9)
                    run["traffic"].append([rng.randrange(2), begin, begin + rng.randint(1, 8),
                                           rng.randrange(6), rng.randrange(6)])
            cfgs.append(cfg)
        pools.append(_pool(f"rack-{name}", *cfgs))
    rng.shuffle(pools)
    return _data(*pools, budget=rng.randint(7, 13), links=bounds,
                 baseline=[rng.randint(50, 400) for _ in range(n)], hbm=hbm)


def cases() -> list[dict]:
    exact = 2**55
    fixture = _point("cached", [1], [0, 1], prep=0, builds=("cached",))
    return [
        _combo(), _combo(4), _combo(0), _combo(5, False), _combo(budget=5), _combo(budget=0),
        _memory("all-fit"), _memory("capture"), _memory("replay"), _memory("sla"),
        _data(_pool("cache", fixture), budget=0, links=[[6, 10, 14], [11, 12, 23]]),
        _wire((0, 4, 4, 2), (3, 7, 2, 4)),
        _wire((1, 2, 4, 0), (1, 2, 4, 0)),
        _wire((3, 6, 0, 4), (4, 5, 1, 3)),
        _wire((4, 5, 1, 4), (4, 5, 1, 4)),
        _wire((4, 7, 1, 5), (0, 4, 6, 0), shift=exact),
        _wire((4, 7, 1, 5), (0, 5, 6, 0), shift=exact),
        _wire((1, 3, 3, 0), (1, 3, 2, 2), (1, 2, 1, 2)),
        _compete(([110, 150], 2), ([150, 110], 2), ([110, 149], 1)),
        _compete(([200, 100], 2), ([200, 100], 1), ([199, 100], 0)),
        _compete(([110, 120], 2), ([110, 120], 2)),
        _compete(([exact, 5], 1), ([exact + 1, 2], 2), baseline=(exact, 1)),
        _compete(([40, 60], 1), ([80, 45], 2), baseline=(200, 300)),
        *(_trace(7100 + i) for i in range(24)),
    ]


def _resources(p, selection):
    # Collect measurements by physical Die and by workload/link before checking limits.
    assigned = {}
    artifacts = set()
    seconds = 0
    totals = [0 for _ in p["loads"]]
    traffic = defaultdict(list)
    for point in selection.values():
        seconds += point["prepare_s"]
        artifacts.update(point["builds"])
        for local, device in enumerate(point["dies"]):
            if device in assigned:
                return None
            permanent = point["resident_bytes"][local]
            loads = [run["extra_bytes"][local] for run in point["runs"]]
            assigned[device] = permanent + max([point["capture_bytes"][local], *loads])
        for j, run in enumerate(point["runs"]):
            if run["p95_us"] > p["loads"][j]["sla_us"]:
                return None
            totals[j] += run["tokens"]
            for link, start, end, tx, rx in run["traffic"]:
                traffic[j, link].append((start, end, tx, rx))
    seconds += sum(p["build_s"][k] for k in artifacts)
    if seconds > p["budget_s"] or any(n > p["hbm_bytes"][d] for d, n in assigned.items()):
        return None

    peaks = [[0, 0, 0] for _ in p["links"]]
    for (_, link), windows in traffic.items():
        active = []
        tx = rx = 0
        for start, end, send, recv in sorted(windows):
            while active and active[0][0] <= start:
                _, out, inbound = heappop(active)
                tx -= out
                rx -= inbound
            tx += send
            rx += recv
            heappush(active, (end, send, recv))
            peaks[link] = list(map(max, peaks[link], (tx, rx, tx + rx)))
    if any(value > limit for peak, cap in zip(peaks, p["links"]) for value, limit in zip(peak, cap)):
        return None
    ratios = [Fraction(volume, load["baseline_tokens"]) for volume, load in zip(totals, p["loads"])]
    low = min(ratios)
    return dict(
        choices=[[worker, cfg["name"]] for worker, cfg in sorted(selection.items())],
        ratio=[low.numerator, low.denominator], limiting=[idx for idx, v in enumerate(ratios) if v == low],
        cost_s=seconds, tokens=totals, peaks=peaks,
    )


def _answers(payload):
    # No greedy pruning. Equal named choices remain distinct even when profiles match.
    states = [({}, None)]
    for pool in payload["pools"]:
        expansions = []
        for prefix, _ in states:
            for choice in pool["points"]:
                selection = {**prefix, pool["name"]: choice}
                row = _resources(payload, selection)
                if row is not None:
                    expansions.append((selection, row))
        states.extend(expansions)
    admitted = len(states) - 1
    if not admitted:
        return [dict(feasible=0, best_count=0, plan=None)]
    winners = [plan for _, plan in states[1:]]
    for metric, goal in ((lambda x: Fraction(*x["ratio"]), max), (lambda x: sum(x["tokens"]), max),
                         (lambda x: x["cost_s"], min)):
        optimum = goal(map(metric, winners))
        winners = [row for row in winners if metric(row) == optimum]
    return [dict(feasible=admitted, best_count=len(winners), plan=plan) for plan in winners]


def _expected(payload):
    return _answers(payload)[0]


def _same(expected, actual):
    if type(expected) is not type(actual):
        return False
    if isinstance(expected, dict):
        return expected.keys() == actual.keys() and all(_same(v, actual[k]) for k, v in expected.items())
    if isinstance(expected, list):
        return len(expected) == len(actual) and all(_same(a, b) for a, b in zip(expected, actual))
    return expected == actual


def verify(payload: dict, prediction: object) -> bool:
    return any(_same(answer, prediction) for answer in _answers(payload))
