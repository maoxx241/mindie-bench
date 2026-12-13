"""Launch admission followed by exact rental per SLO-compliant token."""

from fractions import Fraction


def _placement(p, quote):
    boards = set()
    leases = set()
    replicas = []
    split = {}
    overflow = False
    for worker in quote["workers"]:
        spaces, shape = set(), []
        for name, rows in worker["stages"]:
            if name in spaces or name not in p["nodes"] or not rows:
                return None
            spaces.add(name)
            available = {die: (board, free) for die, board, free in p["nodes"][name]["devices"]}
            shape.append(len(rows))
            for die, high in rows:
                if (name, die) in leases or die not in available:
                    return None
                leases.add((name, die))
                card, available_mib = available[die]
                boards.add((name, card))
                overflow |= high + p["reserve_mib"] > available_mib
        if len(set(shape)) != 1 or p["model"]["num_hidden_layers"] % len(shape):
            return None
        tp = shape[0]
        if p["model"]["num_key_value_heads"] % tp or p["model"]["num_attention_heads"] % tp:
            return None
        role = worker["role"]
        if role == "all":
            replicas.append(shape)
        elif role in ("P", "D") and role not in split and len(shape) == 1:
            split[role] = (tp, spaces.pop())
        else:
            return None
    expected = None
    if split:
        if replicas or len(split) != 2:
            return None
        (tp, a), (td, b) = split["P"], split["D"]
        if a == b or tp < td:
            return None
        ratio = tp // td
        expected = [list(range(r * ratio, (r + 1) * ratio)) for r in range(td)]
    elif not replicas or any(x != replicas[0] for x in replicas):
        return None
    return boards, overflow, expected


def _score(p, q):
    placement = _placement(p, q)
    if placement is None:
        return "placement", None
    boards, too_large, required = placement
    if too_large:
        return "capacity", None
    if q["runs"].keys() != p["loads"].keys():
        return "trace", None
    sources = None if q["pulls"] is None else [sorted(s) for s in q["pulls"]]
    bad_connector = sources != required
    rates, flags = {}, set()
    for key, data in q["runs"].items():
        spec = p["loads"][key]
        remaining = {k: value[0] for k, value in spec["classes"].items()}
        total = sum(remaining.values())
        good = count = 0
        for kind, n, length, first, last, matched, receipt in data["rows"]:
            if kind not in remaining or n < 1 or not matched or not 0 <= first <= last <= data["wall_ms"]:
                return "trace", None
            _, prompt, requested = spec["classes"][kind]
            if requested != length or (requested == 1 and first != last):
                return "trace", None
            remaining[kind] -= n
            if required is not None:
                if not receipt:
                    bad_connector = True
                else:
                    received, wire, fallback = receipt
                    bad_connector |= received != prompt - 1 or wire <= 0 or fallback != 0
            elif receipt is not None:
                bad_connector = True
            tpot = Fraction(last - first, length - 1) if length > 1 else 0
            if first <= spec["ttft_ms"] and tpot <= spec["tpot_ms"]:
                good += n
                count += n * length
        if any(remaining.values()):
            return "trace", None
        rates[key] = [good, count, data["wall_ms"]]
        if Fraction(1000 * good, total) < spec["min_permille"]:
            flags.add("slo")
        if Fraction(1000 * count, data["wall_ms"]) < spec["min_tps"]:
            flags.add("rate")
    if bad_connector:
        return "connector", None
    if flags:
        return max(flags), None
    bill = sum(p["nodes"][h]["hourly_cents"] for h, _ in boards)
    return "ready", dict(id=q["id"], hourly_cents=bill, boards=[list(b) for b in sorted(boards)], runs=rates)


def solve(payload):
    audit, offers = {}, []
    for q in payload["quotes"]:
        tag, offer = _score(payload, q)
        audit[q["id"]] = tag
        if offer:
            offers.append(offer)

    def unit_cost(offer):
        work = time = 0
        for key, (_, tokens, ms) in offer["runs"].items():
            repeats = payload["loads"][key]["repeats"]
            work += repeats * tokens
            time += repeats * ms
        bill = offer["hourly_cents"]
        return Fraction(time * bill, work), bill

    return dict(audit=audit, choice=min(offers, key=unit_cost, default=None))
