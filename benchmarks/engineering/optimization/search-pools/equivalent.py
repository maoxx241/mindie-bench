from fractions import Fraction
from itertools import product


def _check(p, active):
    ids = [d for cfg in active for d in cfg["dies"]]
    if len(set(ids)) < len(ids):
        return None
    seconds = sum(c["prepare_s"] for c in active)
    seconds += sum(p["build_s"][key] for key in {k for c in active for k in c["builds"]})
    if seconds > p["budget_s"]:
        return None
    for c in active:
        for d, fixed, capture, *runtime in zip(c["dies"], c["resident_bytes"], c["capture_bytes"],
                                                *(v["extra_bytes"] for v in c["runs"])):
            if fixed + max(capture, *runtime) > p["hbm_bytes"][d]:
                return None
    peaks = [[0] * 3 for _ in p["links"]]
    volumes = []
    for i, load in enumerate(p["loads"]):
        jobs = [cfg["runs"][i] for cfg in active]
        if max(job["p95_us"] for job in jobs) > load["sla_us"]:
            return None
        volumes.append(sum(job["tokens"] for job in jobs))
        for link, bounds in enumerate(p["links"]):
            traffic = [e[1:] for r in jobs for e in r["traffic"] if e[0] == link]
            for t in {row[0] for row in traffic}:
                current = [row for row in traffic if row[0] <= t < row[1]]
                sent = sum(row[2] for row in current)
                recv = sum(row[3] for row in current)
                peaks[link] = list(map(max, peaks[link], [sent, recv, sent + recv]))
                if any(x > y for x, y in zip(peaks[link], bounds)):
                    return None
    ratios = list(map(Fraction, volumes, (load["baseline_tokens"] for load in p["loads"])))
    goal = min(ratios)
    return (goal, sum(volumes), -seconds), dict(
        peaks=peaks, cost_s=seconds, tokens=volumes, ratio=[goal.numerator, goal.denominator],
        limiting=[k for k in range(len(volumes)) if ratios[k] == goal],
    )


def solve(payload):
    pools = {x["name"]: x["points"] for x in payload["pools"]}
    choices = [[*items, None] for items in pools.values()]
    rows = []
    for trial in product(*choices):
        selected = [v for v in trial if v is not None]
        if not selected:
            continue
        outcome = _check(payload, selected)
        if outcome is None:
            continue
        rank, record = outcome
        record["choices"] = sorted([n, v["name"]] for n, v in zip(pools, trial) if v)
        rows.append((rank, record))
    if not rows:
        return dict(feasible=0, best_count=0, plan=None)
    best = max(rank for rank, _ in rows)
    leaders = [plan for rank, plan in rows if rank == best]
    return dict(feasible=len(rows), best_count=len(leaders), plan=leaders[-1])
