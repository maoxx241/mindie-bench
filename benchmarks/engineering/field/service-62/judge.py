"""Audit rank leases, gateway coverage and handoff evidence before comparing rental ratios."""

from collections import Counter
from itertools import chain
from random import Random

_MODEL = {
    "name": "Qwen3-32B", "num_hidden_layers": 64, "num_attention_heads": 64,
    "num_key_value_heads": 8, "dtype": "bfloat16",
}


def _decide(p, q):
    all_workers = q["workers"]
    roles = Counter(worker["role"] for worker in all_workers)
    pd = roles == {"P": 1, "D": 1}
    if not (pd or roles == {"all": len(all_workers)}):
        return {"placement"}, None
    inventory = {
        (node, die): (board, room)
        for node, info in p["nodes"].items()
        for die, board, room in info["devices"]
    }
    shapes, placements, physical = {}, [], []
    for worker in all_workers:
        stages = worker["stages"]
        pp = len(stages)
        widths = {len(rows) for _, rows in stages}
        sites = {node for node, _ in stages}
        if len(widths) != 1 or len(sites) != pp or (pd and pp != 1):
            return {"placement"}, None
        tp = widths.pop()
        if not tp or p["model"]["num_hidden_layers"] % pp:
            return {"placement"}, None
        if any(p["model"][key] % tp for key in ("num_attention_heads", "num_key_value_heads")):
            return {"placement"}, None
        shapes.setdefault(worker["role"], set()).add((tp, pp))
        placements.extend(sites)
        for node, rows in stages:
            physical.extend(((node, die), peak) for die, peak in rows)
    used = {identity for identity, _ in physical}
    if len(used) != len(physical) or not used <= inventory.keys() or not all_workers:
        return {"placement"}, None
    if pd:
        pt, dt = next(iter(shapes["P"]))[0], next(iter(shapes["D"]))[0]
        if pt < dt or len(set(placements)) != 2:
            return {"placement"}, None
    elif len(shapes["all"]) != 1:
        return {"placement"}, None
    if any(peak + p["reserve_mib"] > inventory[device][1] for device, peak in physical):
        return {"capacity"}, None

    if q["runs"].keys() != p["loads"].keys():
        return {"trace"}, None
    if pd:
        heads = p["model"]["num_key_value_heads"]
        required = [set() for _ in range(dt)]
        for head in range(heads):
            required[head * dt // heads].add(head * pt // heads)
        pulls = q["pulls"]
        connected = (
            pulls is not None and len(pulls) == len(required)
            and all(sorted(got) == sorted(need) for got, need in zip(pulls, required))
        )
    else:
        connected = q["pulls"] is None
    summary, failed = {}, set()
    for tag, policy in p["loads"].items():
        run, classes = q["runs"][tag], policy["classes"]
        wall, good, tokens = run["wall_ms"], 0, 0
        counts = Counter()
        for key, n, length, first, last, matched, receipt in run["rows"]:
            if (
                key not in classes or not matched or length != classes[key][2] or n <= 0
                or not 0 <= first <= last <= wall or (length == 1 and first != last)
            ):
                return {"trace"}, None
            counts[key] += n
            if pd:
                if receipt is None or receipt[0] + 1 != classes[key][1] or receipt[1] <= 0 or receipt[2]:
                    connected = False
            elif receipt is not None:
                connected = False
            if first <= policy["ttft_ms"] and last - first <= (length - 1) * policy["tpot_ms"]:
                good += n
                tokens += n * length
        if counts != {k: spec[0] for k, spec in classes.items()}:
            return {"trace"}, None
        summary[tag] = [good, tokens, wall]
        if good * 1000 < policy["min_permille"] * sum(counts.values()):
            failed.add("slo")
        if tokens * 1000 < policy["min_tps"] * wall:
            failed.add("rate")
    if not connected:
        return {"connector"}, None
    if failed:
        return failed, None
    boards = {(host, inventory[host, die][0]) for host, die in used}
    price = sum(p["nodes"][host]["hourly_cents"] for host, _ in boards)
    return {"ready"}, dict(boards=boards, hourly_cents=price, runs=summary)


def _better(lhs, rhs, loads):
    def totals(row):
        quantities = [0, 0]
        for key, frequency in loads.items():
            _, earned, wall = row["runs"][key]
            quantities[0] += wall * row["hourly_cents"] * frequency["repeats"]
            quantities[1] += earned * frequency["repeats"]
        return quantities

    a, b = totals(lhs)
    c, d = totals(rhs)
    return (a * d, lhs["hourly_cents"]) < (c * b, rhs["hourly_cents"])


def verify(payload, prediction):
    if type(prediction) is not dict or set(prediction) != {"audit", "choice"}:
        return False
    audit, pick = prediction["audit"], prediction["choice"]
    if type(audit) is not dict or set(audit) != {q["id"] for q in payload["quotes"]}:
        return False
    ready = {}
    for quote in payload["quotes"]:
        reasons, info = _decide(payload, quote)
        code = audit[quote["id"]]
        if type(code) is not str or code not in reasons:
            return False
        if info is not None:
            ready[quote["id"]] = info
    if not ready:
        return pick is None
    if type(pick) is not dict or set(pick) != {"id", "boards", "hourly_cents", "runs"}:
        return False
    if type(pick["id"]) is not str or pick["id"] not in ready:
        return False
    winning = ready[pick["id"]]
    if type(pick["hourly_cents"]) is not int or pick["hourly_cents"] != winning["hourly_cents"]:
        return False
    boards = pick["boards"]
    if type(boards) is not list or len(boards) != len(winning["boards"]):
        return False
    if not all(
        type(row) is list and len(row) == 2 and type(row[0]) is str and type(row[1]) is int
        for row in boards
    ) or {tuple(row) for row in boards} != winning["boards"]:
        return False
    summaries = pick["runs"]
    if type(summaries) is not dict or summaries != winning["runs"]:
        return False
    if any(type(value) is not int for value in chain.from_iterable(summaries.values())):
        return False
    return not any(_better(rival, winning, payload["loads"]) for rival in ready.values())


def _host(rng):
    # Device identifiers are context specific. Physical board labels repeat across hosts.
    boards = rng.sample(range(8), 2)
    addresses = rng.sample(range(16), 4)
    return dict(
        devices=[[phy, boards[i // 2], rng.randrange(60200, 63000)] for i, phy in enumerate(addresses)],
        hourly_cents=rng.randint(420, 880),
    )


def _traffic(rng, long):
    classes = {
        "normal": [rng.randint(14, 42), rng.choice((2048, 8192)) if long else 512, 256 if long else 96],
        "probe": [rng.randint(3, 7), 1024, 1 if long else 128],
    }
    ttft, tpot = (1800, 42) if long else (640, 25)
    limit = ttft + (max(x[2] for x in classes.values()) - 1) * tpot
    demand = sum(n * length for n, _, length in classes.values())
    return dict(
        classes=classes, repeats=rng.randint(1, 9), ttft_ms=ttft, tpot_ms=tpot,
        min_permille=rng.choice((900, 950, 975)), min_tps=demand * 1000 // (limit * 3),
    )


def _run(rng, load, pd, fault):
    wire_mib = {512: 128, 1024: 256, 2048: 512, 8192: 2048}
    rows = []
    envelope = 0
    for key, (n, prompt, length) in load["classes"].items():
        # Ordered completions from a client log, including one-token responses.
        envelope = max(envelope, load["ttft_ms"] + (length - 1) * load["tpot_ms"])
        for count in (n - 1, 1):
            first = rng.randrange(load["ttft_ms"] // 2, load["ttft_ms"] + 1)
            step = rng.randrange(load["tpot_ms"] // 3, load["tpot_ms"] + 1)
            end = first + (length - 1) * step
            receipt = [prompt - 1, wire_mib[prompt] << 20, 0] if pd else None
            rows.append([key, count, length, first, end, True, receipt])
    wall = rng.randrange(envelope, envelope * 3)
    if fault == "length":
        rows[0][2] -= 1
    elif fault == "drop":
        rows.pop()
    elif fault == "alias":
        rows[-1] = list(rows[1])
    elif fault == "digest":
        rows[0][5] = False
    elif fault == "tail":
        rows[0][4] = rows[0][3] + load["tpot_ms"] * (rows[0][2] - 1) + 1
        wall = max(wall, rows[0][4])
    elif fault == "queue":
        rows[0][3] = load["ttft_ms"] + 1
        rows[0][4] = max(rows[0][4], rows[0][3])
    elif fault == "rate":
        volume = sum(r[1] * r[2] for r in rows)
        wall = volume * 1000 // load["min_tps"] + 1
    elif fault == "zero":
        rows[1][6][1] = 0
    elif fault == "local":
        rows[-1][6][2] = 1
    elif fault == "prefix":
        rows[0][6][0] -= 1
    elif fault == "absent":
        rows[0][6] = None
    elif fault == "tail_one":
        rows[1][4] = rows[1][3] + load["tpot_ms"] * (rows[1][2] - 1) + 1
        wall = max(wall, rows[1][4])
    rng.shuffle(rows)
    return dict(rows=rows, wall_ms=wall)


def _quote(p, rng, name, topology, fault):
    a, b = p["nodes"]
    if rng.randrange(2):
        a, b = b, a

    def stage(host, width=2):
        inventory = p["nodes"][host]["devices"]
        chosen = inventory[:width] if rng.randrange(2) else rng.sample(inventory, width)
        peak = 40100 if width == 2 else 26500
        return [host, [[row[0], peak + rng.randrange(2000, 16600)] for row in chosen]]

    pulls = None
    if topology == "pair":
        workers = [dict(role="all", stages=[stage(h)]) for h in (a, b)]
    elif topology == "pipe":
        workers = [dict(role="all", stages=[stage(a), stage(b)])]
    elif topology == "pd":
        width = rng.choice((2, 4))
        workers = [dict(role="P", stages=[stage(a, width)]), dict(role="D", stages=[stage(b)])]
        pulls = [[0], [1]] if width == 2 else [[1, 0], [3, 2]]
    else:
        workers = [dict(role="all", stages=[stage(a, rng.choice((2, 4)))])]
    if fault == "capacity":
        workers[0]["stages"][0][1][1][1] = 63000
    elif fault == "overlap":
        ranks = workers[0]["stages"][0][1]
        ranks[1][0] = ranks[0][0]
    elif fault == "unleased":
        used = {row[0] for row in p["nodes"][a]["devices"]}
        workers[0]["stages"][0][1][0][0] = next(x for x in range(16) if x not in used)
    elif fault == "heads":
        workers = [dict(role="all", stages=[stage(a, 3)])]
    elif fault == "shard":
        pulls[0][-1] = pulls[1][0]
    elif fault == "duplicate":
        pulls[0].append(pulls[0][0])
    elif fault == "cohost":
        ranks = stage(a, 4)[1]
        workers = [
            dict(role="P", stages=[[a, ranks[:2]]]),
            dict(role="D", stages=[[a, ranks[2:]]]),
        ]
        pulls = [[0], [1]]
    elif fault == "direction":
        workers = [dict(role="P", stages=[stage(a)]), dict(role="D", stages=[stage(b, 4)])]
        pulls = [[0], [0], [1], [1]]
    elif fault == "unequal":
        if topology == "pair":
            workers[1]["stages"][0] = stage(b, 4)
        else:
            workers[0]["stages"][1] = stage(b, 4)
    rng.shuffle(workers)
    window = rng.choice(list(p["loads"]))
    runs = {
        tag: _run(rng, spec, topology == "pd", fault if tag == window else "")
        for tag, spec in p["loads"].items()
    }
    if fault == "missing":
        del runs[window]
    return dict(id=name, workers=workers, pulls=pulls, runs=runs)


def _scene(rng, errors):
    p = dict(
        model=dict(_MODEL),
        nodes={"east": _host(rng), "west": _host(rng)},
        loads={"dialog": _traffic(rng, False), "long": _traffic(rng, True)},
        reserve_mib=rng.choice((512, 768, 1024, 1536)),
    )
    ids = rng.sample(range(100, 999), len(errors))
    p["quotes"] = [_quote(p, rng, f"q{k}", layout, err) for k, (layout, err) in zip(ids, errors)]
    rng.shuffle(p["quotes"])
    return p


def _trace(seed):
    rng = Random(seed)
    combos = [(name, "") for name in ("single", "pair", "pipe", "pd")]
    if rng.random() < 0.12:
        combos.clear()
    combos.extend([
        ("pd", rng.choice(("shard", "duplicate", "zero", "local", "prefix", "absent"))),
        rng.choice((("pair", "unequal"), ("pipe", "unequal"), ("pd", "direction"), ("pd", "cohost"))),
        ("single", rng.choice(("capacity", "overlap", "heads", "unleased"))),
        ("pair", rng.choice(("alias", "length", "drop", "digest", "missing"))),
        ("pipe", rng.choice(("rate", "queue", "tail", "tail_one"))),
    ])
    return _scene(rng, combos)


def _limit():
    spec = dict(
        classes={"qa": [18, 256, 21], "ack": [1, 128, 1], "chat": [1, 512, 20]},
        min_tps=189, min_permille=950, ttft_ms=400, tpot_ms=32, repeats=3,
    )
    result = dict(
        wall_ms=2000, rows=[
            ["ack", 1, 1, 400, 400, True, None],
            ["chat", 1, 20, 401, 650, True, None],
            ["qa", 18, 21, 400, 1040, True, None],
        ],
    )
    replica = dict(role="all", stages=[["e", [[7, 62000], [3, 61700]]]])
    return dict(
        model=dict(_MODEL),
        nodes={
            "e": dict(devices=[[3, 5, 62500], [7, 5, 62800]], hourly_cents=600),
            "w": dict(devices=[[3, 5, 62800], [7, 5, 62800]], hourly_cents=600),
        },
        reserve_mib=800,
        loads={"day": spec},
        quotes=[dict(id="launch", workers=[replica], pulls=None, runs={"day": result})],
    )


def cases():
    rng = Random(93715)
    alternatives = [("single", ""), ("pair", ""), ("pipe", ""), ("pd", "")]
    return [
        _limit(),
        _scene(rng, alternatives),
        _scene(rng, [("pd", "zero"), ("pair", "queue"), ("pipe", "rate")]),
        _scene(rng, [("pd", "local"), ("single", "capacity"), ("pipe", "tail_one")]),
        _scene(rng, [("pd", "shard"), ("pd", "prefix"), ("pd", "duplicate"), ("pd", "")]),
        _scene(rng, [("pd", "cohost"), ("pd", "direction"), ("pipe", "unequal"), ("pair", "unequal")]),
        _scene(rng, [("pair", "overlap"), ("single", "unleased"), ("single", "heads"), ("pipe", "")]),
        _scene(rng, [("single", err) for err in ("digest", "length", "drop", "alias", "missing")]),
        _scene(rng, [("single", "tail"), ("pd", "rate"), ("pair", ""), ("pipe", "queue")]),
    ]
