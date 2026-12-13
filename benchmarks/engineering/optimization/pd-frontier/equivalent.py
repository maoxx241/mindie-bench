from fractions import Fraction
from heapq import heappop, heappush


def _measure(req, prefix, output):
    idle = req["ready_us"]
    changes = {prefix: [], output: []}
    for begin, length, _, at in req["packets"]:
        stop = begin + length
        if stop > output or at < idle:
            raise ValueError
        if stop > prefix:
            changes.setdefault(max(prefix, begin), []).append((at, stop))
            changes.setdefault(stop, [])
    clock = []
    heap = []
    for point in sorted(changes)[:-1]:
        for item in changes[point]:
            heappush(heap, item)
        while heap and heap[0][1] <= point:
            heappop(heap)
        if not heap:
            raise ValueError
        clock.append(heap[0][0])
    return clock[0] - idle, Fraction(max(clock) - clock[0], max(1, output - prefix - 1)), max(clock)


def _point(spec, candidate):
    n = len(set(map(spec["card_of"].__getitem__, candidate["leased"])))
    gaps, waits, durations, volume = [], [], [], []
    if len(candidate["blocks"]) != len(spec["plan"]):
        raise ValueError
    for block, wanted in zip(candidate["blocks"], spec["plan"]):
        rows = block["requests"]
        if sorted(row["id"] for row in rows) != sorted(wanted):
            raise ValueError
        ends = []
        for x in rows:
            if not x["kv_ok"] or x["die"] not in candidate["leased"] or x["ready_us"] < block["opened_us"]:
                raise ValueError
            p, total = wanted[x["id"]]
            first, gap, finish = _measure(x, p, total)
            waits.append(first)
            gaps.append(gap)
            ends.append(finish)
            volume.append(total - p)
        durations.append(max(ends) - block["opened_us"])
    q = len(waits) // 20
    tokens = sum(volume)
    wall = sum(durations)
    rate = Fraction(tokens * 10**6, wall * n)
    first = sorted(waits, reverse=True)[q]
    gap = sorted(gaps, reverse=True)[q]
    return (rate, -gap, -first), {
        "tokens": tokens, "cards": n, "wall_us": wall,
        "tps": [rate.numerator, rate.denominator], "p95_first_us": first,
        "p95_tpot_us": [gap.numerator, gap.denominator],
    }


def solve(payload):
    valid, stats, invalid = {}, {}, []
    for candidate in payload["candidates"]:
        name = candidate["name"]
        try:
            valid[name], stats[name] = _point(payload, candidate)
        except ValueError:
            invalid.append(name)
    front, best = [], None
    for name in sorted(valid):
        x = valid[name]
        if not any(y > x and min(b - a for a, b in zip(x, y)) >= 0 for y in valid.values()):
            front.append(name)
        if -x[1] <= payload["tpot_limit_us"] and -x[2] <= payload["first_limit_us"]:
            if best is None or (x, -stats[name]["cards"]) > (valid[best], -stats[best]["cards"]):
                best = name
    return {"profiles": stats, "invalid": sorted(invalid), "frontier": front, "selected": best}
