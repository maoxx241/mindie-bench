from fractions import Fraction as F
from statistics import median


def solve(payload):
    by_sample = {}
    for event in sorted(payload["events"], key=lambda x: x["attempt"]):
        if event["state"] == "ok":
            by_sample[event["sample"], event["version"]] = event["times_us"]
    pairs = []
    for key in payload["samples"]:
        if all((key, v) in by_sample for v in payload["versions"]):
            pairs.append([by_sample[key, v] for v in payload["versions"]])
    result = dict(invalid=[], failed=[], retried=[], metrics=None, decision="blocked")
    if not pairs:
        return result
    limit = F(10000 + payload["min_gain_bp"], 10000)
    gains = [F(base[0], cand[0]) for base, cand in pairs]
    gap = median(gains)
    wins = sum(r > limit for r in gains)
    losses = sum(r < 1 for r in gains)
    stats = dict(threshold=limit, pooled=gap, p_up=F(losses, len(pairs)), p_down=F(wins, len(pairs)))
    for i, name in enumerate(["mixed", "single", "ttft", "tpot"], start=1):
        stats[name] = F(sum(a[i] for a, b in pairs), sum(b[i] for a, b in pairs))
    result["metrics"] = {key: [v.numerator, v.denominator] for key, v in stats.items()}
    result["metrics"].update(wins=wins, losses=losses, ties=len(gains) - wins - losses)
    result["decision"] = "adopt" if gap >= limit and wins > losses else "keep"
    return result
