from fractions import Fraction


def _measure(plan, candidate):
    if len(plan) != len(candidate["blocks"]):
        return None
    waits, gaps, n, wall = [], [], 0, 0
    for records, block in zip(plan, candidate["blocks"]):
        if sorted(x["id"] for x in block["requests"]) != sorted(records):
            return None
        end = block["opened_us"]
        for x in block["requests"]:
            if x["die"] not in candidate["leased"] or not x["kv_ok"] or x["ready_us"] < block["opened_us"]:
                return None
            p, total = records[x["id"]]
            first = last = None
            cursor = p
            for a, size, _, t in sorted(x["packets"]):
                if a > cursor or a + size > total or t < x["ready_us"]:
                    return None
                cursor = max(cursor, a + size)
                if a <= p < a + size:
                    first = min(first, t) if first is not None else t
                last = max(last, t) if last is not None else t
            if cursor != total:
                return None
            waits.append(first - x["ready_us"])
            gaps.append(Fraction(last - first, max(1, total - p - 1)))
            n += total - p
            end = max(end, last)
        wall += end - block["opened_us"]
    idx = (len(gaps) * 95 + 99) // 100 - 1
    return n, wall, sorted(waits)[idx], sorted(gaps)[idx]


def solve(payload):
    invalid, profiles, points, allowed = [], {}, {}, []
    for cfg in payload["candidates"]:
        name = cfg["name"]
        report = _measure(payload["plan"], cfg)
        if report is None:
            invalid.append(name)
            continue
        n, wall, first, gap = report
        cards = len({payload["card_of"][d] for d in cfg["leased"]})
        rate = Fraction(n * 1_000_000, cards * wall)
        profiles[name] = dict(tokens=n, wall_us=wall, cards=cards, p95_first_us=first,
                              p95_tpot_us=[gap.numerator, gap.denominator], tps=[rate.numerator, rate.denominator])
        points[name] = (-rate, gap, first)
        if first <= payload["first_limit_us"] and gap <= payload["tpot_limit_us"]:
            allowed.append((-rate, gap, first, cards, name))
    front = [k for k, v in points.items() if not any(
        b != v and all(x <= y for x, y in zip(b, v)) for b in points.values()
    )]
    return dict(invalid=sorted(invalid), frontier=sorted(front),
                selected=min(allowed)[-1] if allowed else None, profiles=profiles)
