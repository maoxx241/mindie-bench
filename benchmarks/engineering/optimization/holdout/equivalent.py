from fractions import Fraction as F
from itertools import groupby


def _leg(rows, model, sample):
    unique = []
    for row in rows:
        if row not in unique:
            unique.append(row)
    if any(e["version"] != model or e["sample"] != sample for e in unique):
        return None, False
    if [x["attempt"] for x in unique] == [0]:
        return unique[0], False
    if [x["attempt"] for x in unique] == [0, 1] and unique[0]["state"] == "infra":
        return unique[-1], True
    return None, False


def _probability(n, k):
    weights = [F(1)]
    for _ in range(n):
        weights = [(x + y) / 2 for x, y in zip([0, *weights], [*weights, 0])]
    return sum(weights[k:])


def solve(payload):
    entries = sorted(payload["events"], key=lambda x: (x["pair"], x["leg"], x["attempt"]))
    records = {key: list(rows) for key, rows in groupby(entries, key=lambda x: (x["pair"], x["leg"]))}
    result = dict(invalid=[], failed=[], retried=[], decision="blocked", metrics=None)
    groups = [[], []]
    for index, query in enumerate(payload["samples"]):
        for pos in (0, 1):
            uid = [index, pos]
            side = pos if index % 2 == 0 else 1 - pos
            leg, retry = _leg(records.get(tuple(uid), []), payload["versions"][side], query)
            if retry:
                result["retried"].append(uid)
            if leg and leg["state"] == "ok":
                groups[side].append(leg["times_us"])
            elif side == 1 and leg and leg["state"] in ("wrong", "timeout"):
                result["failed"].append(uid)
            else:
                result["invalid"].append(uid)
    if result["invalid"] or result["failed"]:
        if not result["invalid"]:
            result["decision"] = "reject"
        return result
    a, b = (list(zip(*group)) for group in groups)
    bound = F(10_000 + payload["min_gain_bp"], 10_000)
    for x, y in payload["aa_us"]:
        bound = max(bound, F(x, y), F(y, x))
    shots = []
    for i in range(1, len(a[0]), 2):
        x, y = a[0][i - 1] + a[0][i], b[0][i - 1] + b[0][i]
        shots.append(1 if x > bound * y else -1 if y > bound * x else 0)
    up, down, ties = shots.count(1), shots.count(-1), shots.count(0)
    gain = F(sum(a[0]), sum(b[0]))
    values = {"pooled": gain, "threshold": bound,
              "p_up": _probability(up + down, up), "p_down": _probability(up + down, down)}
    for i, key in enumerate(["mixed", "single", "ttft", "tpot"], start=1):
        p, q = (a[i], b[i]) if i < 3 else (b[i], a[i])
        vec = sorted(map(F, p, q))
        halfway = len(vec) // 2
        values[key] = (vec[halfway - 1] + vec[halfway]) / 2
    result["metrics"] = {k: [v.numerator, v.denominator] for k, v in values.items()}
    result["metrics"].update(wins=up, losses=down, ties=ties)
    denied = min(values["mixed"], values["single"]) * 20 < 19 or max(values["ttft"], values["tpot"]) * 10 > 11
    if denied or (gain * bound < 1 and values["p_down"] * 20 <= 1):
        result["decision"] = "reject"
    elif gain > bound and values["p_up"] * 20 <= 1:
        result["decision"] = "adopt"
    else:
        result["decision"] = "keep"
    return result
