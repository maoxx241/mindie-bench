from collections import defaultdict
from fractions import Fraction


def _safe(p, cfg):
    for i, die in enumerate(cfg["dies"]):
        spare = p["hbm_bytes"][die] - cfg["resident_bytes"][i]
        if cfg["capture_bytes"][i] > spare or any(x["extra_bytes"][i] > spare for x in cfg["runs"]):
            return False
    return all(run["p95_us"] <= load["sla_us"] for run, load in zip(cfg["runs"], p["loads"]))


def _peaks(p, current):
    events = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for _, point in current:
        for load, run in enumerate(point["runs"]):
            for link, a, b, tx, rx in run["traffic"]:
                changes = events[load, link]
                for pos, sign in ((a, 1), (b, -1)):
                    changes[pos][0] += tx * sign
                    changes[pos][1] += rx * sign
    peaks = [[0, 0, 0] for _ in p["links"]]
    for (_, link), changes in events.items():
        tx = rx = 0
        for t in sorted(changes):
            tx += changes[t][0]
            rx += changes[t][1]
            for k, value in enumerate([tx, rx, tx + rx]):
                if value > p["links"][link][k]:
                    return None
                peaks[link][k] = max(peaks[link][k], value)
    return peaks


def solve(payload):
    p = payload
    options = sorted((pool["name"], [cfg for cfg in pool["points"] if _safe(p, cfg)]) for pool in p["pools"])
    result = dict(feasible=0, best_count=0, plan=None)
    score = None
    current = []

    def search(i, reserved, built, cost):
        nonlocal score
        if i < len(options):
            search(i + 1, reserved, built, cost)
            name, points = options[i]
            for cfg in points:
                if reserved.intersection(cfg["dies"]):
                    continue
                need = set(cfg["builds"]) - built
                next_cost = cost + cfg["prepare_s"] + sum(p["build_s"][k] for k in need)
                if next_cost <= p["budget_s"]:
                    current.append((name, cfg))
                    search(i + 1, reserved.union(cfg["dies"]), built | need, next_cost)
                    current.pop()
            return
        if not current:
            return
        peaks = _peaks(p, current)
        if peaks is None:
            return
        result["feasible"] += 1
        tokens = [sum(cfg["runs"][j]["tokens"] for _, cfg in current) for j in range(len(p["loads"]))]
        ratios = [Fraction(n, load["baseline_tokens"]) for n, load in zip(tokens, p["loads"])]
        low = min(ratios)
        value = low, sum(tokens), -cost
        if value == score:
            result["best_count"] += 1
        if score is None or value > score:
            score = value
            result["best_count"] = 1
            result["plan"] = dict(choices=[[k, x["name"]] for k, x in current], tokens=tokens,
                                  ratio=[low.numerator, low.denominator], cost_s=cost, peaks=peaks,
                                  limiting=[j for j, x in enumerate(ratios) if x == low])

    search(0, set(), set(), 0)
    return result
