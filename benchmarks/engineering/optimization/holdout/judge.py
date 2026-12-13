"""ABBA release oracle. Select receipts by frozen slot, then analyze complete paired cycles."""

from copy import deepcopy
from fractions import Fraction
from math import factorial
from random import Random


def _steady(cycles=5, a=120, b=100, floor=200, aa=None):
    samples = [f"q-{i}" for i in range(2 * cycles)]
    names = ["base", "sealed"]
    events = []
    for i, sample in enumerate(samples):
        for leg in range(2):
            side = (leg + i) % 2
            events.append(dict(pair=i, leg=leg, attempt=0, version=names[side], sample=sample, state="ok",
                               times_us=[[a, b][side], 100, 100, 100, 100]))
    return dict(events=events, versions=names, samples=samples,
                min_gain_bp=floor, aa_us=aa or [[100, 101], [201, 200]])


def _slot(p, pair, role):
    return next(row for row in p["events"]
                if row["pair"] == pair and row["version"] == p["versions"][role])


def _state(row, value):
    row["state"] = value
    if value != "ok":
        row.pop("times_us", None)
    return row


def _retry(p, i, arm, final="ok"):
    original = _slot(p, i, arm)
    second = _state(dict(original, attempt=1), final)
    _state(original, "infra")
    p["events"].append(second)
    return second


def _edges(index, below, above):
    p = _steady()
    for i in range(len(p["samples"])):
        row = _slot(p, i, int(index > 2))
        row["times_us"][index] = below if i < 5 else above
    return p


def _trace(seed: int) -> dict:
    rng = Random(seed)
    p = _steady(cycles=rng.randint(2, 13), floor=rng.randint(0, 600))
    p["aa_us"] = [[10000 + rng.randrange(900), 10000] for _ in range(rng.randint(1, 5))]
    for pair in range(len(p["samples"])):
        a, b = _slot(p, pair, 0), _slot(p, pair, 1)
        sample = f"ctx-{rng.randrange(10000)}-{pair}"
        a["sample"] = b["sample"] = p["samples"][pair] = sample
        speed = rng.choice((70, 85, 90, 105, 115) if seed % 3 else (61, 75, 86))
        sizes = [rng.randrange(100, 100_000) for _ in range(5)]
        a["times_us"] = [x * 100 for x in sizes]
        b["times_us"] = [sizes[0] * speed] + [x * rng.randrange(91, 112) for x in sizes[1:]]
    slots = rng.sample(range(len(p["samples"])), 3)
    for pair in slots[:2]:
        if rng.randrange(3):
            _retry(p, pair, rng.randrange(2))
    fault = seed % 11
    entry = _slot(p, slots[2], 1)
    if fault == 0:
        entry["version"] = "another-candidate"
    elif fault == 1:
        entry["sample"] = p["samples"][slots[0]]
    elif fault == 2:
        _state(entry, rng.choice(("wrong", "timeout")))
    elif fault == 3:
        _retry(p, slots[2], 1, rng.choice(("unknown", "wrong", "infra")))
    elif fault == 4:
        p["events"].append(dict(entry, attempt=1))
    p["events"].append(deepcopy(rng.choice(p["events"])))
    rng.shuffle(p["events"])
    return p


def _masked():
    p = _steady(8)
    for i in (14, 15):
        _slot(p, i, 1)["times_us"][0] = 3000
    return p


def _corrupt(kind):
    p = _steady()
    events = p["events"]
    target = _slot(p, 1, 1)
    if kind == "missing":
        events.remove(target)
    elif kind == "version":
        target["version"] = p["versions"][0]
    elif kind == "sample":
        target["sample"] = p["samples"][-1]
    elif kind == "retry":
        _retry(p, 1, 1)
        _retry(p, 2, 0)
        events.reverse()
    elif kind == "duplicate":
        events.extend([deepcopy(target), deepcopy(events[0])])
    elif kind == "conflict":
        events.append(dict(target, times_us=[2, 5, 7, 9, 11]))
    elif kind == "second":
        _retry(p, 1, 1, "infra")
    elif kind == "third":
        final = _retry(p, 1, 1)
        events.append(dict(final, attempt=2))
    elif kind == "late":
        events.append(dict(target, attempt=1))
    elif kind == "orphan":
        target["attempt"] = 1
    elif kind == "mixed":
        _retry(p, 2, 1, "wrong")
        _state(_slot(p, 0, 0), "timeout")
        _state(target, "unknown")
    elif kind == "failed":
        _retry(p, 3, 1, "wrong")
        _state(target, "timeout")
    elif kind == "source":
        _state(_slot(p, 3, 0), "wrong")
    elif kind == "stale":
        _retry(p, 1, 1)
        target["version"] = "other"
    elif kind == "recovered":
        events.append(dict(target, attempt=1))
        _state(target, "wrong")
    return p


def cases() -> list[dict]:
    border = 2**56
    cancellation = _steady(6)
    for i in range(1, 12, 2):
        _slot(cancellation, i, 0)["times_us"][0] = 80
    return [
        _steady(), _steady(4), _steady(1), _steady(16, a=90), _steady(7, a=100),
        _steady(a=102), _steady(a=110, aa=[[110, 100]]), _steady(a=110, aa=[[100, 111]]),
        _steady(a=120, floor=2500), _steady(a=101, b=103, floor=0, aa=[[1, 1]]),
        _steady(a=border + 1, b=border, floor=0, aa=[[1, 1]]),
        _edges(1, 94, 96), _edges(2, 80, 109), _edges(3, 109, 111), _edges(4, 110, 111),
        cancellation, _masked(),
        *(_corrupt(reason) for reason in [
            "missing", "version", "sample", "retry", "duplicate", "conflict", "second", "third",
            "late", "orphan", "mixed", "failed", "source", "stale", "recovered",
        ]),
        *(_trace(i) for i in range(5500, 5522)),
    ]


def _receipt(payload, i, j, role):
    rows = [row for row in payload["events"] if row["pair"] == i and row["leg"] == j]
    if any(row["version"] != payload["versions"][role] or row["sample"] != payload["samples"][i]
           for row in rows):
        return False, None
    records = {(row["attempt"], row["state"], tuple(row.get("times_us", []))) for row in rows}
    if len(records) == 1:
        final = records.pop()
        if final[0] == 0:
            return False, final
    if len(records) == 2 and (0, "infra", ()) in records:
        final = max(records)
        if final[0] == 1:
            return True, final
    return False, None


def _tail(hits, other):
    count = hits + other
    miss = sum(factorial(count) // (factorial(k) * factorial(count - k)) for k in range(hits))
    return 1 - Fraction(miss, 2**count)


def _expected(payload):
    result = dict(decision="blocked", invalid=[], failed=[], retried=[], metrics=None)
    pairs = []
    for pair in range(len(payload["samples"])):
        both = [None, None]
        for leg in (0, 1):
            role = (0, 1, 1, 0)[(2 * pair + leg) % 4]
            retry, row = _receipt(payload, pair, leg, role)
            if retry:
                result["retried"].append([pair, leg])
            if row is not None and row[1] == "ok":
                both[role] = row[2]
            elif row is not None and role and row[1] in ("wrong", "timeout"):
                result["failed"].append([pair, leg])
            else:
                result["invalid"].append([pair, leg])
        pairs.append(both)
    if result["invalid"]:
        return result
    if result["failed"]:
        result["decision"] = "reject"
        return result

    epsilon = Fraction(payload["min_gain_bp"], 10000)
    for a, b in payload["aa_us"]:
        epsilon = max(epsilon, Fraction(abs(a - b), min(a, b)))
    threshold = epsilon + 1
    aa, bb, total = 0, 0, [0, 0]
    wins = losses = 0
    measures = {name: [] for name in ("mixed", "single", "ttft", "tpot")}
    for i, (base, candidate) in enumerate(pairs):
        aa += base[0]
        bb += candidate[0]
        if i % 2 == 1:
            wins += aa > bb * threshold
            losses += bb > aa * threshold
            total[0] += aa
            total[1] += bb
            aa, bb = 0, 0
        for name, x, y in zip(measures, base[1:], candidate[1:]):
            speed = Fraction(x, y)
            measures[name].append(1 / speed if name in ("ttft", "tpot") else speed)
    middle = len(pairs) // 2
    guards = {key: sum(sorted(vec)[middle - 1:middle + 1]) / 2 for key, vec in measures.items()}
    bad = any(guards[key] * 100 < 95 for key in ("single", "mixed"))
    bad |= any(guards[key] * 100 > 110 for key in ("ttft", "tpot"))
    pooled = Fraction(*total)
    up, down = _tail(wins, losses), _tail(losses, wins)
    result["decision"] = "keep"
    if pooled > threshold and 20 * up <= 1:
        result["decision"] = "adopt"
    if bad or (1 / pooled > threshold and 20 * down <= 1):
        result["decision"] = "reject"
    stats = dict(threshold=threshold, pooled=pooled, p_up=up, p_down=down, **guards)
    result["metrics"] = {key: [value.numerator, value.denominator] for key, value in stats.items()}
    result["metrics"].update(wins=wins, losses=losses, ties=middle - wins - losses)
    return result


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
