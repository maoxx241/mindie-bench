from fractions import Fraction


def solve(payload):
    stats, rejected, allowed = {}, [], []
    for cfg in payload["candidates"]:
        ns = cfg["name"]
        dies = set()
        rates = []
        waits, intervals = [], []
        total = elapsed = 0
        for item in cfg["blocks"]:
            end, count = item["opened_us"], 0
            for request in item["requests"]:
                if not request["kv_ok"] or not request["packets"]:
                    break
                dies.add(request["die"])
                size = sum(row[1] for row in request["packets"])
                times = sorted(row[-1] for row in request["packets"])
                count += size
                waits.append(times[0] - request["ready_us"])
                intervals.append(Fraction(times[-1] - times[0], max(1, size - 1)))
                end = max(end, times[-1])
            if count:
                duration = end - item["opened_us"]
                elapsed += duration
                total += count
                rates.append(Fraction(count * 10**6, duration))
        if not rates:
            rejected.append(ns)
            continue
        speed = sum(rates) / len(rates) / len(dies)
        tail = max(intervals)
        stats[ns] = dict(cards=len(dies), tokens=total, wall_us=elapsed, p95_first_us=max(waits),
                         p95_tpot_us=[tail.numerator, tail.denominator], tps=[speed.numerator, speed.denominator])
        if max(waits) <= payload["first_limit_us"] and tail <= payload["tpot_limit_us"]:
            allowed.append((-speed, ns))
    choice = min(allowed)[1] if allowed else None
    return dict(profiles=stats, invalid=sorted(rejected), frontier=[choice] if choice else [], selected=choice)
