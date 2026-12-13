from fractions import Fraction
from itertools import product


def _valid(p, point):
    for i, d in enumerate(point["dies"]):
        extra = max([point["capture_bytes"][i]] + [run["extra_bytes"][i] for run in point["runs"]])
        if extra + point["resident_bytes"][i] > p["hbm_bytes"][d]:
            return False
    return all(run["p95_us"] <= item["sla_us"] for run, item in zip(point["runs"], p["loads"]))


def _peak(p, items):
    peaks = [[0] * 3 for _ in p["links"]]
    for group in zip(*(point["runs"] for point in items)):
        events = []
        for run in group:
            for k, a, b, x, y in run["traffic"]:
                events.extend([(a, 1, k, x, y), (b, -1, k, x, y)])
        levels = [[0] * 3 for _ in p["links"]]
        for _, sign, k, x, y in sorted(events):
            for axis, n in enumerate((x, y, x + y)):
                levels[k][axis] += sign * n
                if levels[k][axis] > p["links"][k][axis]:
                    return None
                peaks[k][axis] = max(peaks[k][axis], levels[k][axis])
    return peaks


def solve(payload):
    result = dict(plan=None, feasible=0, best_count=0)
    high = None
    choices = []
    for pool in payload["pools"]:
        choices.append([None] + [c for c in pool["points"] if _valid(payload, c)])
    for trial in product(*choices):
        active = [x for x in trial if x]
        dies = [d for x in active for d in x["dies"]]
        if not active or len(dies) != len(set(dies)):
            continue
        cost = sum(x["prepare_s"] + sum(payload["build_s"][k] for k in x["builds"]) for x in active)
        if cost > payload["budget_s"]:
            continue
        peaks = _peak(payload, active)
        if peaks is None:
            continue
        result["feasible"] += 1
        token = [sum(v["tokens"] for v in group) for group in zip(*(c["runs"] for c in active))]
        gains = [Fraction(t, load["baseline_tokens"]) for t, load in zip(token, payload["loads"])]
        low = min(gains)
        score = (low, sum(token), -cost)
        if score == high:
            result["best_count"] += 1
        if high is None or score > high:
            high = score
            result["best_count"] = 1
            selected = sorted([r["name"], x["name"]] for r, x in zip(payload["pools"], trial) if x)
            result["plan"] = dict(choices=selected, tokens=token, ratio=[low.numerator, low.denominator],
                                  limiting=[i for i, v in enumerate(gains) if v == low],
                                  cost_s=cost, peaks=peaks)
    return result
