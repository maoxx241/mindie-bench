"""Source-first oracle for receive compaction, expert permutation and integer combine."""

from collections import defaultdict
from random import Random


def _trace(seed: int) -> dict:
    rng = Random(seed)
    world, width, top = rng.randint(2, 5), rng.randint(1, 5), rng.randint(2, 4)
    tile = rng.choice((1, 2, 4, 8))
    ids = rng.sample(range(40), rng.randint(top, 10))
    owners = {expert: rng.randrange(world) for expert in ids}
    sources = []
    for s in range(world):
        count = rng.randint(1, 5) if not s else rng.randint(0, 4)
        tokens = []
        for _ in range(count + rng.randint(1, 3)):
            base = [rng.randint(-128, 127) for _ in range(width)]
            routes = [[e if rng.randrange(6) else -1, rng.randrange(7)] for e in rng.sample(ids, top)]
            tokens.append(dict(base=base, routes=routes))
        sources.append(dict(count=count, tokens=tokens))

    def row(ordinal):
        return dict(ordinal=ordinal, value=[rng.randint(-30, 30) for _ in range(width)])

    cards = []
    for rank in range(world):
        experts = [e for e in ids if owners[e] == rank]
        rng.shuffle(experts)
        inbox = []
        sizes = defaultdict(int)
        for s in rng.sample(range(world), k=world):
            source = sources[s]
            active = []
            for idx, token in enumerate(source["tokens"][:source["count"]]):
                matches = [e for e, _ in token["routes"] if e in experts]
                if matches:
                    active.append(idx)
                    for e in matches:
                        sizes[e] += 1
            rng.shuffle(active)
            stale = [rng.randrange(len(source["tokens"])) for _ in range(rng.randrange(4))]
            inbox.append(dict(source=s, count=len(active), ids=active + stale))
        rows, ends, live = [], [], 0
        for expert in experts:
            size = sizes[expert]
            count = size if seed % 4 == 0 else rng.randrange(size + 1)
            slots = rng.sample(range(size), count)
            live += count
            ends.append(live)
            rows.extend(row(i) for i in slots)
            rows.extend(row(0) for _ in range(-count % tile))
        rows.extend(row(0) for _ in range(rng.randrange(4)))
        cards.append(dict(experts=experts, inbox=inbox, ends=ends, rows=rows))
    return dict(width=width, tile=tile, norm=rng.choice((2, 4, 5, 16)), sources=sources, receivers=cards)


def _split(a, b, *, weights=(1, 1), norm=2, residual=None):
    width = len(a)
    token = dict(base=residual or [0] * width, routes=[[5, weights[0]], [-1, 55], [3, weights[1]]])
    sources = [dict(count=1, tokens=[token]), dict(count=0, tokens=[token])]
    cards = []
    for e, values in ((5, a), (3, b)):
        cards.append(dict(
            inbox=[dict(source=1, count=0, ids=[0]), dict(source=0, count=1, ids=[0, 0])],
            experts=[e], ends=[1], rows=[dict(ordinal=0, value=values)],
        ))
    return dict(sources=sources, receivers=cards, width=width, norm=norm, tile=1)


def _compact():
    tokens = [
        dict(base=[1], routes=[[8, 2], [-1, 91], [4, 3]]),
        dict(base=[2], routes=[[4, 1], [8, 5], [-1, 21]]),
        dict(base=[3], routes=[[8, 1], [-1, 9], [-1, 99]]),
    ]
    rows = [dict(ordinal=i, value=[v]) for i, v in [(1, 7), (0, 90), (2, 3), (0, 1), (1, 55)]]
    card = dict(experts=[4, 6, 8], ends=[1, 1, 3],
                inbox=[dict(source=0, count=3, ids=[2, 0, 1, 1])], rows=rows)
    return dict(sources=[dict(count=3, tokens=tokens)], receivers=[card], width=1, norm=1, tile=2)


def cases() -> list[dict]:
    empty = _split([1], [1])
    for card in empty["receivers"]:
        card["ends"] = [0]
    silent = _split([1], [1])
    silent["sources"][0]["count"] = 0
    for card in silent["receivers"]:
        card["ends"] = [0]
        card["inbox"][1]["count"] = 0
    zero = _split([2], [3], weights=(0, 0))
    zero["receivers"][1]["ends"] = [0]
    exact = 2**55
    return [
        _compact(), empty, silent, zero,
        _split([1, 1, -1, -1, 1000, -1000], [1, 2, -1, -2, 1000, -1000],
               residual=[0, 1, 2, -2, 126, -127]),
        _split([2, -2], [4, -4]), _split([1, -1, 3, -3], [0, 0, 0, 0]),
        _split([1, 3, -1, -3], [1, -1, -1, 1], weights=(exact, 1), norm=2 * exact),
        _split([7, -3], [-3, 1], weights=(5, 10), norm=5),
        *(_trace(13134 + i) for i in range(23)),
    ]


def _nearest(n, d):
    return min((n // d, -(-n // d)), key=lambda x: (abs(d * x - n), x % 2))


def _expected(p):
    # Join each original branch to its wire address, then to its expert's output.
    addresses, owners = {}, {}
    replies, outputs = [], {}
    for d, device in enumerate(p["receivers"]):
        channels = []
        for lane, data in enumerate(device["inbox"]):
            channels.append([[0] * p["width"] for _ in range(data["count"])])
            for index in range(data["count"]):
                addresses[d, data["source"], data["ids"][index]] = (lane, index)
        replies.append(channels)
        sizes = [end - start for start, end in zip([0] + device["ends"], device["ends"])]
        for group, e in enumerate(device["experts"]):
            owners[e] = d
            offset = sum((n + p["tile"] - 1) // p["tile"] for n in sizes[:group]) * p["tile"]
            for row in device["rows"][offset:offset + sizes[group]]:
                outputs[e, row["ordinal"]] = row["value"]

    by_expert = defaultdict(list)
    combined = []
    for s, source in enumerate(p["sources"]):
        combined.append([[0] * p["width"] for _ in range(source["count"])])
        for index in range(source["count"]):
            for k, (e, weight) in enumerate(source["tokens"][index]["routes"]):
                if e != -1:
                    lane, packet = addresses[owners[e], s, index]
                    by_expert[e].append((lane, packet, k, s, index, weight))
    drops = []
    for expert, queue in by_expert.items():
        for ordinal, (lane, packet, k, s, token, weight) in enumerate(sorted(queue)):
            values = outputs.get((expert, ordinal))
            if values is None:
                drops.append([s, token, k])
                continue
            dest = replies[owners[expert]][lane][packet]
            for axis, value in enumerate(values):
                dest[axis] += value * weight
                combined[s][token][axis] += value * weight

    for s, rows in enumerate(combined):
        for i, vector in enumerate(rows):
            for j, n in enumerate(vector):
                value = _nearest(n, p["norm"]) + p["sources"][s]["tokens"][i]["base"][j]
                vector[j] = sorted((-128, 127, value))[1]
    return dict(returns=replies, dropped=sorted(drops), combined=combined)


def _same(expected, actual):
    if type(expected) is not type(actual):
        return False
    if isinstance(expected, dict):
        return expected.keys() == actual.keys() and all(_same(v, actual[k]) for k, v in expected.items())
    if isinstance(expected, list):
        return len(expected) == len(actual) and all(_same(a, b) for a, b in zip(expected, actual))
    return expected == actual


def verify(payload: dict, prediction: object) -> bool:
    return _same(_expected(payload), prediction)
