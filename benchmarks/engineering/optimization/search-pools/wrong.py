from fractions import Fraction


def solve(payload):
    records = []
    for pool in payload["pools"]:
        for p in pool["points"]:
            seconds = p["prepare_s"] + sum(payload["build_s"][b] for b in p["builds"])
            if seconds > payload["budget_s"]:
                continue
            if any(x["p95_us"] > y["sla_us"] for x, y in zip(p["runs"], payload["loads"])):
                continue
            required = [max(v) for v in zip(p["capture_bytes"], *(r["extra_bytes"] for r in p["runs"]))]
            if any(x + y > payload["hbm_bytes"][d] for x, y, d in zip(required, p["resident_bytes"], p["dies"])):
                continue
            peaks = [[0, 0, 0] for _ in payload["links"]]
            for run in p["runs"]:
                for k, a, b, tx, rx in run["traffic"]:
                    peaks[k] = list(map(max, peaks[k], [tx, rx, tx + rx]))
            if any(x > y for peak, cap in zip(peaks, payload["links"]) for x, y in zip(peak, cap)):
                continue
            totals = [r["tokens"] for r in p["runs"]]
            ratios = [Fraction(n, x["baseline_tokens"]) for n, x in zip(totals, payload["loads"])]
            low = min(ratios)
            record = dict(choices=[[pool["name"], p["name"]]], tokens=totals, cost_s=seconds, peaks=peaks,
                          ratio=[low.numerator, low.denominator], limiting=[i for i, x in enumerate(ratios) if x == low])
            records.append(((low, sum(totals), -seconds), record))
    if not records:
        return dict(plan=None, feasible=0, best_count=0)
    score = max(x for x, _ in records)
    winners = [row for key, row in records if key == score]
    return dict(plan=winners[0], feasible=len(records), best_count=len(winners))
