from collections import defaultdict
from fractions import Fraction
from math import comb
from statistics import median


def _metrics(p, pairs):
    threshold = max([1 + Fraction(p["min_gain_bp"], 10000)]
                    + [Fraction(max(x), min(x)) for x in p["aa_us"]])

    def throughput(rows):
        return Fraction(sum(a[0] for a, b in rows), sum(b[0] for a, b in rows))

    pooled = throughput(pairs)
    factors = [throughput(pairs[i:i + 2]) for i in range(0, len(pairs), 2)]
    wins = sum(x > threshold for x in factors)
    losses = sum(1 / x > threshold for x in factors)
    n = wins + losses

    def tail(k):
        return Fraction(sum(comb(n, j) for j in range(k, n + 1)), 1 << n)

    up, down = tail(wins), tail(losses)
    ratios = [median(Fraction(a[i], b[i]) if i < 3 else Fraction(b[i], a[i]) for a, b in pairs)
              for i in range(1, 5)]
    values = dict(threshold=threshold, pooled=pooled, p_up=up, p_down=down,
                  mixed=ratios[0], single=ratios[1], ttft=ratios[2], tpot=ratios[3])
    metrics = {k: [v.numerator, v.denominator] for k, v in values.items()}
    metrics.update(wins=wins, ties=len(factors) - n, losses=losses)
    if min(ratios[:2]) < Fraction(19, 20) or max(ratios[2:]) > Fraction(11, 10):
        return "reject", metrics
    if 1 / pooled > threshold and down <= Fraction(1, 20):
        return "reject", metrics
    if pooled > threshold and up <= Fraction(1, 20):
        return "adopt", metrics
    return "keep", metrics


def solve(payload):
    ledger = defaultdict(dict)
    conflicts = set()
    for row in payload["events"]:
        k = row["pair"], row["leg"]
        index = row["attempt"]
        if ledger[k].setdefault(index, row) != row:
            conflicts.add(k)
    pairs = []
    bad, failed, retried = [], [], []
    for i, sample in enumerate(payload["samples"]):
        pair = [None, None]
        pairs.append(pair)
        for j in range(2):
            target = [i, j]
            arm = (i + j) % 2
            work = ledger[i, j]
            if (i, j) in conflicts or 0 not in work or any(
                e["version"] != payload["versions"][arm] or e["sample"] != sample for e in work.values()
            ):
                bad.append(target)
                continue
            if len(work) > 1:
                if set(work) != {0, 1} or work[0]["state"] != "infra":
                    bad.append(target)
                    continue
                retried.append(target)
            last = work[len(work) - 1]
            if last["state"] == "ok":
                pair[arm] = last["times_us"]
            elif arm == 1 and last["state"] in ("timeout", "wrong"):
                failed.append(target)
            else:
                bad.append(target)
    if bad or failed:
        decision, metrics = ("blocked" if bad else "reject"), None
    else:
        decision, metrics = _metrics(payload, pairs)
    return dict(decision=decision, metrics=metrics, invalid=bad, failed=failed, retried=retried)
