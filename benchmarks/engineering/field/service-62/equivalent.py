"""Expand gateway cohorts and price the delivered work of each deployable offer."""

from collections import Counter
from math import gcd


def _map(p, workers):
    divide = gcd(p["model"]["num_attention_heads"], p["model"]["num_key_value_heads"])
    groups = sorted(workers, key=lambda w: w["role"])
    pd = [w["role"] for w in groups] == ["D", "P"]
    device_map = {
        (name, chip): (name, card, free - p["reserve_mib"])
        for name, desc in p["nodes"].items() for chip, card, free in desc["devices"]
    }
    seen, bills, shapes = set(), set(), []
    fits = True
    for worker in groups:
        stages = worker["stages"]
        if not stages or p["model"]["num_hidden_layers"] % len(stages):
            return None
        if len({name for name, _ in stages}) != len(stages):
            return None
        degree = len(stages[0][1])
        if not degree or divide % degree:
            return None
        shapes.append((degree, len(stages)))
        for h, placement in stages:
            if len(placement) != degree:
                return None
            for addr, size in placement:
                key = (h, addr)
                if key not in device_map or key in seen:
                    return None
                seen.add(key)
                host, board, limit = device_map[key]
                bills.add((host, board))
                fits &= size <= limit
    if pd:
        d, src = shapes[0][0], shapes[1][0]
        if d > src or max(n for _, n in shapes) > 1 or len(set(h for h, _ in seen)) < 2:
            return None
        return bills, fits, [list(range(i * src // d, (i + 1) * src // d)) for i in range(d)]
    if len(set(shapes)) != 1 or any(g["role"] != "all" for g in groups):
        return None
    return bills, fits, None


def _evaluate(p, q, accepted):
    mapped = _map(p, q["workers"])
    if not mapped:
        return "placement"
    boards, fits, pulls = mapped
    if not fits:
        return "capacity"
    if set(q["runs"]) != set(p["loads"]):
        return "trace"
    valid_link = (None if q["pulls"] is None else list(map(sorted, q["pulls"]))) == pulls
    records, misses = {}, []
    volume = span = 0
    for name, run in q["runs"].items():
        load = p["loads"][name]
        expected = {tag: n for tag, (n, _, _) in load["classes"].items()}
        samples = [row for row in run["rows"] for _ in range(row[1])]
        duration = run["wall_ms"]
        if Counter(row[0] for row in samples) != expected:
            return "trace"
        compliant = []
        for tag, _, size, t0, t1, exact, link in samples:
            n, prompt, expected_length = load["classes"][tag]
            if size != expected_length or not exact or t0 < 0 or t1 < t0 or t1 > duration:
                return "trace"
            if size == 1 and t0 != t1:
                return "trace"
            if pulls is None:
                valid_link &= link is None
            else:
                valid_link &= link is not None and link[2] == 0 and link[0] + 1 == prompt and link[1] > 0
            if t0 <= load["ttft_ms"] and t1 <= t0 + load["tpot_ms"] * (size - 1):
                compliant.append(size)
        earned = sum(compliant)
        records[name] = [len(compliant), earned, duration]
        if len(compliant) < (len(samples) * load["min_permille"] + 999) // 1000:
            misses.append("slo")
        if duration * load["min_tps"] > 1000 * earned:
            misses.append("rate")
        volume += earned * load["repeats"]
        span += duration * load["repeats"]
    if not valid_link:
        return "connector"
    if misses:
        return min(misses)
    price = sum(p["nodes"][node]["hourly_cents"] for node, _ in boards)
    deal = dict(id=q["id"], runs=records, hourly_cents=price, boards=list(map(list, sorted(boards, reverse=True))))
    accepted.append((span * price, volume, deal))
    return "ready"


def solve(p):
    options = []
    audit = {q["id"]: _evaluate(p, q, options) for q in p["quotes"]}
    best = None
    for rent, units, details in reversed(options):
        if best is None or (rent * best[1], details["hourly_cents"]) < (
            best[0] * units, best[2]["hourly_cents"]
        ):
            best = rent, units, details
    return {"audit": audit, "choice": best[2] if best else None}
