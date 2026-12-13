from fractions import Fraction
from math import comb
from statistics import median


def solve(payload):
    slots = {}
    bad, failed, retried = set(), [], []
    for row in payload["events"]:
        k = row["pair"], row["leg"]
        i, j = k
        if row["version"] != payload["versions"][i % 2 ^ j] or row["sample"] != payload["samples"][i]:
            bad.add(k)
        slot = slots.setdefault(k, {})
        if slot.setdefault(row["attempt"], row) != row:
            bad.add(k)
    rows = [[], []]
    for i in range(len(payload["samples"])):
        for j in range(2):
            k = i, j
            arm = i % 2 ^ j
            slot = slots.get(k, {})
            if k in bad or not (set(slot) == {0} or set(slot) == {0, 1} and slot[0]["state"] == "infra"):
                bad.add(k)
                continue
            if 1 in slot:
                retried.append([i, j])
            row = slot[max(slot)]
            if row["state"] == "ok":
                rows[arm].append(row["times_us"])
            elif arm and row["state"] in ("wrong", "timeout"):
                failed.append([i, j])
            else:
                bad.add(k)
    report = dict(decision="blocked" if bad else "reject", failed=failed,
                  retried=retried, invalid=[list(x) for x in sorted(bad)], metrics=None)
    if bad or failed:
        return report
    ratios = [[Fraction(x, y) for x, y in zip(a, b)] for a, b in zip(*rows)]
    cutoff = max([Fraction(max(c), min(c)) for c in payload["aa_us"]]
                 + [Fraction(10000 + payload["min_gain_bp"], 10000)])
    wins = sum(r[0] > cutoff for r in ratios)
    losses = sum(r[0] * cutoff < 1 for r in ratios)
    n = wins + losses

    def tail(k):
        return Fraction(sum(comb(n, i) for i in range(k, n + 1)), 2**n)

    speed = Fraction(*(sum(x[0] for x in group) for group in rows))
    data = dict(threshold=cutoff, pooled=speed, p_up=tail(wins), p_down=tail(losses))
    for index, key in enumerate(["mixed", "single", "ttft", "tpot"], 1):
        data[key] = median(r[index] if index < 3 else 1 / r[index] for r in ratios)
    report["metrics"] = {k: [x.numerator, x.denominator] for k, x in data.items()}
    report["metrics"].update(wins=wins, losses=losses, ties=len(ratios) - n)
    if min(data["mixed"], data["single"]) * 20 < 19 or max(data["ttft"], data["tpot"]) * 10 > 11:
        return report
    if tail(losses) * 20 <= 1 and speed * cutoff < 1:
        return report
    report["decision"] = "adopt" if tail(wins) * 20 <= 1 and speed > cutoff else "keep"
    return report
