from fractions import Fraction


def _delivery(job, start, length):
    contiguous = start
    pending = []
    first = finished = None
    for a, size, _, tick in sorted(job["packets"], key=lambda row: row[-1]):
        if a + size > length or tick < job["ready_us"]:
            return None
        if a + size <= contiguous:
            continue
        pending.append((a, a + size))
        kept = []
        for lo, hi in sorted(pending):
            if lo > contiguous:
                kept.append((lo, hi))
            else:
                contiguous = max(contiguous, hi)
        pending = kept
        if first is None and contiguous > start:
            first = tick
        if finished is None and contiguous == length:
            finished = tick
    if finished is None:
        return None
    return first, finished


def _profile(payload, candidate):
    if len(payload["plan"]) != len(candidate["blocks"]):
        return None
    lease = set(candidate["leased"])
    cards = len({payload["card_of"][d] for d in lease})
    tokens = wall = 0
    first, tpot = [], []
    for plan, block in zip(payload["plan"], candidate["blocks"]):
        missing = set(plan)
        done = block["opened_us"]
        for job in block["requests"]:
            name = job["id"]
            if name not in missing or job["die"] not in lease or not job["kv_ok"]:
                return None
            if job["ready_us"] < block["opened_us"]:
                return None
            missing.remove(name)
            start, stop = plan[name]
            delivery = _delivery(job, start, stop)
            if delivery is None:
                return None
            head, tail = delivery
            count = stop - start
            first.append(head - job["ready_us"])
            tpot.append(Fraction(tail - head, max(1, count - 1)))
            done = max(done, tail)
            tokens += count
        if missing:
            return None
        wall += done - block["opened_us"]
    rank = (95 * len(first) - 1) // 100
    return dict(tokens=tokens, cards=cards, wall_us=wall, p95_first_us=sorted(first)[rank],
                p95_tpot_us=sorted(tpot)[rank], tps=Fraction(1_000_000 * tokens, wall * cards))


def solve(payload):
    invalid, profiles, scores, eligible = [], {}, {}, []
    for item in payload["candidates"]:
        name = item["name"]
        row = _profile(payload, item)
        if row is None:
            invalid.append(name)
            continue
        point = (-row["tps"], row["p95_tpot_us"], row["p95_first_us"])
        scores[name] = point
        if point[1] <= payload["tpot_limit_us"] and point[2] <= payload["first_limit_us"]:
            eligible.append((*point, row["cards"], name))
        for key in ("tps", "p95_tpot_us"):
            row[key] = [row[key].numerator, row[key].denominator]
        profiles[name] = row
    frontier = []
    for name, point in scores.items():
        if not any(x != point and all(a <= b for a, b in zip(x, point)) for x in scores.values()):
            frontier.append(name)
    selected = min(eligible)[-1] if eligible else None
    return dict(invalid=sorted(invalid), frontier=sorted(frontier), selected=selected, profiles=profiles)
