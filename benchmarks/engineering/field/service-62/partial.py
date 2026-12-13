"""Gate leases, request coverage and costs, trusting a successful gateway response for PD."""

from collections import defaultdict
from fractions import Fraction


def _check(p, q):
    booked, occupied = set(), set()
    meshes = {}
    low = False
    for worker in q["workers"]:
        signature = tuple(len(mapping) for _, mapping in worker["stages"])
        role = worker["role"]
        if len(set(signature)) != 1 or signature != meshes.setdefault(role, signature):
            return "placement", None
        for node, mapping in worker["stages"]:
            if p["model"]["num_key_value_heads"] % len(mapping):
                return "placement", None
            indexed = {d: (board, free) for d, board, free in p["nodes"][node]["devices"]}
            for d, mib in mapping:
                if d not in indexed or (node, d) in occupied:
                    return "placement", None
                occupied.add((node, d))
                board, free = indexed[d]
                booked.add((node, board))
                low |= free - mib < p["reserve_mib"]
    if "P" in meshes and (meshes["P"] < meshes["D"] or len({h for h, _ in booked}) < 2):
        return "placement", None
    if low:
        return "capacity", None
    if sorted(q["runs"]) != sorted(p["loads"]):
        return "trace", None
    reason, summary, tokens, elapsed = "ready", {}, 0, 0
    for tag, target in p["loads"].items():
        capture = q["runs"][tag]
        dt = capture["wall_ms"]
        seen = defaultdict(int)
        ok = outputs = 0
        for label, cnt, out, first, last, matched, _ in capture["rows"]:
            if not matched or out != target["classes"][label][2] or last > dt:
                return "trace", None
            seen[label] += cnt
            if first <= target["ttft_ms"] and (out - 1) * target["tpot_ms"] >= last - first:
                ok += cnt
                outputs += cnt * out
        if seen != {k: v[0] for k, v in target["classes"].items()}:
            return "trace", None
        if ok * 1000 < target["min_permille"] * sum(seen.values()):
            reason = "slo"
        if outputs * 1000 < target["min_tps"] * dt:
            reason = "rate"
        tokens += outputs * target["repeats"]
        elapsed += dt * target["repeats"]
        summary[tag] = [ok, outputs, dt]
    if reason != "ready":
        return reason, None
    rent = sum(p["nodes"][host]["hourly_cents"] for host, _ in booked)
    offer = dict(id=q["id"], boards=list(map(list, booked)), hourly_cents=rent, runs=summary)
    return reason, (Fraction(rent * elapsed, tokens), rent, offer)


def solve(p):
    statuses, choices = {}, []
    for launch in p["quotes"]:
        reason, bid = _check(p, launch)
        statuses[launch["id"]] = reason
        if bid is not None:
            choices.append(bid)
    return dict(audit=statuses, choice=min(choices, key=lambda c: c[:2])[2] if choices else None)
