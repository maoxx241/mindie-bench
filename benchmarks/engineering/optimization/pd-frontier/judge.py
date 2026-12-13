"""Trusted interval oracle for synthetic PD delivery traces, without device execution."""

from copy import deepcopy
from fractions import Fraction
from random import Random


def _request(key, packets, die=0, ready=0, ok=True):
    return dict(id=key, die=die, packets=packets, ready_us=ready, kv_ok=ok)


def _block(*rows, at=0):
    return dict(requests=list(rows), opened_us=at)


def _point(name, *blocks, lease=(0,)):
    return dict(name=name, leased=list(lease), blocks=list(blocks))


def _set(plan, *candidates, first=20, tpot=12):
    return dict(card_of=[5, 5, 2, 2, 9, 9], plan=plan, candidates=list(candidates),
                first_limit_us=first, tpot_limit_us=tpot)


def _trace(seed: int) -> dict:
    rng = Random(seed)
    count = rng.randint(1, 4)
    plan = []
    for _ in range(count):
        rows = {}
        for i in range(rng.randint(1, 9)):
            p = rng.randint(0, 3)
            rows[f"job-{i}"] = [p, p + rng.randint(1, 23)]
        plan.append(rows)
    candidates = []
    for i in range(rng.randint(4, 7)):
        lease = rng.sample(range(6), rng.randint(1, 5))
        blocks = []
        stride, launch = rng.randint(1, 12), rng.randint(2, 25)
        for contracts in plan:
            at = rng.randrange(2**58, 2**59)
            jobs = []
            for key, (prefix, total) in contracts.items():
                ready = at + rng.randint(0, 50)
                packets = []
                base = rng.randint(0, prefix)
                while base < total:
                    n = rng.randint(1, min(6, total - base))
                    tick = ready + launch + stride * (base + n - prefix - 1) + rng.randint(0, 12)
                    packets.append([base, n, rng.randrange(10), max(ready + 1, tick)])
                    base += n
                for _ in range(rng.randrange(4)):
                    a = rng.randrange(total)
                    packets.append([a, rng.randint(1, total - a), rng.randrange(8), ready + rng.randint(1, 350)])
                rng.shuffle(packets)
                jobs.append(_request(key, packets, rng.choice(lease), ready))
            rng.shuffle(jobs)
            blocks.append(_block(*jobs, at=at))
        candidates.append(_point(f"cfg-{i}", *blocks, lease=lease))
    bad = candidates[-1]["blocks"][-1]
    target = bad["requests"][0]
    defect = seed % 8
    if defect == 0:
        target["kv_ok"] = False
    elif defect == 1:
        target["ready_us"] = bad["opened_us"] - 1
    elif defect == 2:
        bad["requests"].append(deepcopy(target))
    elif defect == 3:
        target["packets"].clear()
    elif defect == 4:
        target["packets"].append([plan[-1][target["id"]][1], 1, 0, target["ready_us"] + 500])
    elif defect == 5:
        target["die"] = min(set(range(6)) - set(candidates[-1]["leased"]))
    elif defect == 6:
        target["id"] = "other"
    else:
        candidates[-1]["blocks"].pop()
    rng.shuffle(candidates)
    return _set(plan, *candidates, first=rng.randint(3, 61), tpot=rng.randint(1, 22))


def _single(name, first, end, *, ready=0, lease=(0,)):
    job = _request("q", [[2, 1, 3, first + ready], [3, 2, 0, end + ready]], lease[0], ready)
    return _point(name, _block(job), lease=lease)


def _resend():
    a = _request("a", [[3, 2, 7, 103], [0, 1, 0, 102], [1, 2, 3, 106], [2, 3, 0, 301]], ready=101)
    b = _request("b", [[0, 1, 0, 110], [1, 2, 0, 113]], die=1, ready=108)
    return _set([{"b": [0, 3], "a": [1, 5]}],
                _point("test", _block(a, b, at=100), lease=(0, 1, 3)), first=5, tpot=2)


def _tail(n):
    rows = [_request(str(i), [[0, 1, 2, 4], [1, 1, 0, 11]]) for i in range(n - 1)]
    rows.append(_request(str(n - 1), [[0, 1, 0, 33], [1, 1, 0, 333]]))
    return _set([{str(i): [0, 2] for i in range(n)}], _point("tail", _block(*rows)), first=4, tpot=7)


def cases() -> list[dict]:
    plan = [{"q": [2, 5]}]
    early = _request("q", [[2, 3, 0, 27], [2, 1, 0, 3]], ready=7)
    missing = _request("q", [[2, 1, 1, 4], [4, 1, 1, 5], [2, 1, 1, 9]])
    valid = _request("q", [[1, 4, 20, 5]])
    tick = 2**55
    return [
        _set(plan, _single("plain", 2, 8)),
        _set(plan, _single("z", 2, 8), _single("a", 2, 8), _single("b", 3, 10)),
        _set(plan, _single("same", 1, 5, ready=5), _single("extra", 1, 5, lease=(1, 2))),
        _set(plan, _single("slow", 5, 7), _single("quick", 1, 9), first=3, tpot=4),
        _set(plan, _single("slow", 5, 7), _single("quick", 1, 9), first=3, tpot=3),
        _set(plan, _single("two-dies", 1, 3, lease=(0, 1)), _single("unused", 1, 3, lease=(0, 2))),
        _set(plan, _point("lost", _block(missing)), _point("bad-clock", _block(early))),
        _set(plan, _point("double", _block(valid, valid)), _point("extra", _block(valid), _block(valid))),
        _set(plan, _point("late-start", _block(valid, at=1)), _point("other-die", _block(valid), lease=(1,))),
        _set(plan, _point("fallback", _block(dict(valid, kv_ok=False))), _point("ok", _block(valid))),
        _set(plan, _point("beyond", _block(_request("q", [[2, 3, 0, 7], [5, 1, 0, 90]])))),
        _set(plan, _single("a", 2, 6, ready=tick + 1), _single("b", 2, 6, ready=tick)),
        _set([{"q": [0, 1]}], _point("one", _block(_request("q", [[0, 1, 9, 2]]))), tpot=0),
        _set([{"q": [1, 2]}, {"q": [2, 5]}],
             _point("drain", _block(_request("q", [[0, 2, 9, 91]], ready=80), at=70), _block(valid))),
        _set([{"q": [1, 1048576]}],
             _point("long", _block(_request("q", [[1, 1023, 0, 5], [1000, 1047576, 7, 200000]])))),
        _resend(), _tail(19), _tail(20), _tail(21),
        *(_trace(58931 + i) for i in range(20)),
    ]


def _summarize(payload, config):
    blocks = config["blocks"]
    if len(payload["plan"]) != len(blocks):
        return None
    physical = {payload["card_of"][die] for die in config["leased"]}
    volume, wall = 0, 0
    waits, gaps = [], []
    for block, spec in zip(blocks, payload["plan"]):
        events = block["requests"]
        jobs = {job["id"]: job for job in events}
        if jobs.keys() != spec.keys() or len(events) != len(spec):
            return None
        completions = []
        for key, (p, n) in spec.items():
            job = jobs[key]
            ready = job["ready_us"]
            if not job["kv_ok"] or job["die"] not in config["leased"] or ready < block["opened_us"]:
                return None
            # All positions in an elementary span have identical covering packets.
            cuts = {p, n}
            arrivals = []
            for a, count, _, tick in job["packets"]:
                b = a + count
                if tick < ready or b > n:
                    return None
                if b > p:
                    arrivals.append((a, b, tick))
                    cuts.update([max(p, a), b])
            times = []
            for pos in sorted(cuts)[:-1]:
                first = min((t for a, b, t in arrivals if a <= pos < b), default=None)
                if first is None:
                    return None
                times.append(first)
            volume += n - p
            completions.append(max(times))
            waits.append(times[0] - ready)
            gaps.append(Fraction(max(times) - times[0], n - p - 1) if n - p > 1 else Fraction(0))
        wall += max(completions) - block["opened_us"]
    index = len(waits) - len(waits) // 20 - 1
    return dict(tokens=volume, cards=len(physical), wall_us=wall, p95_first_us=sorted(waits)[index],
                p95_tpot_us=sorted(gaps)[index], tps=Fraction(volume * 1_000_000, wall * len(physical)))


def _expected(payload):
    profiles, invalid = {}, []
    for item in payload["candidates"]:
        summary = _summarize(payload, item)
        if summary is None:
            invalid.append(item["name"])
        else:
            profiles[item["name"]] = summary
    frontier = set(profiles)
    for source in profiles.values():
        for name, target in profiles.items():
            if (source["tps"] >= target["tps"] and source["p95_first_us"] <= target["p95_first_us"]
                    and source["p95_tpot_us"] <= target["p95_tpot_us"]
                    and any(source[k] != target[k] for k in ("tps", "p95_first_us", "p95_tpot_us"))):
                frontier.discard(name)
    feasible = [name for name, row in profiles.items() if row["p95_first_us"] <= payload["first_limit_us"]
                and row["p95_tpot_us"] <= payload["tpot_limit_us"]]
    for metric, best in (("tps", max), ("p95_tpot_us", min), ("p95_first_us", min), ("cards", min)):
        if feasible:
            goal = best(profiles[name][metric] for name in feasible)
            feasible = [name for name in feasible if profiles[name][metric] == goal]
    for row in profiles.values():
        for key in ("tps", "p95_tpot_us"):
            row[key] = [row[key].numerator, row[key].denominator]
    return dict(profiles=profiles, invalid=sorted(invalid), frontier=sorted(frontier),
                selected=min(feasible, default=None))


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
