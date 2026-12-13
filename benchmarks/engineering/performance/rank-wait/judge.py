"""Deterministic clock-domain stress traces and independent elementary-interval oracle."""

from collections import defaultdict
from random import Random


def _trace(seed: int) -> dict:
    rng = Random(seed)
    names = rng.sample(["card-10", "card-2", "card-7", "card-0", "card-4", "card-9"], rng.randint(2, 6))
    origin = 2**58 + 27 if seed % 3 == 0 else 400
    width = 2**54 + 3 if seed % 5 == 0 else 83
    groups = {"tp": names, "ep": names[:2], "dp": names[-2:]}
    cards = {}
    for name in names:
        offset = rng.randint(-23, 37)
        regions = []
        for _ in range(rng.randint(0, 10)):
            address = rng.randrange(60) + 2**55
            regions.append([rng.choice(["heap", "heap", "graph"]), address, rng.randrange(1, 24)])
        card = cards[name] = dict(id=name, offset_ns=offset, events=[], regions=regions,
                                  used_bytes=rng.randrange(125))
        for _ in range(rng.randint(0, 7)):
            begin = origin + rng.randint(-16, 72) - offset
            card["events"].append(["compute", begin, begin + rng.randint(1, 23)])
        if width > 100 and name == names[-1]:
            card["events"].append(["compute", origin + 80 - offset, origin + width - 1 - offset])
    for group, members in groups.items():
        for seq in range(3):
            enter = origin + rng.randint(-32, 77)
            starts = {name: enter + rng.randrange(30) for name in members}
            omitted = rng.choice(members) if seed % 2 and rng.randrange(3) != 0 else None
            for name in members:
                if name == omitted:
                    continue
                card = cards[name]
                offset = card["offset_ns"]
                card["events"].append(["collective", starts[name] - offset,
                                       max(starts.values()) + rng.randint(1, 21) - offset, group, seq])
    for card in cards.values():
        if card["events"]:
            card["events"].append(rng.choice(card["events"]).copy())
            rng.shuffle(card["events"])
    shuffled = list(cards.values())
    rng.shuffle(shuffled)
    return dict(window=[origin, origin + width], groups=groups, ranks=shuffled)


def _card(name, events, *regions, used=0, offset=0):
    return dict(id=name, offset_ns=offset, events=events, regions=list(regions), used_bytes=used)


def _pair(a, b):
    return dict(window=[0, 10], groups={"tp": ["a", "b"]}, ranks=[a, b])


def cases() -> list[dict]:
    return [
        _pair(_card("a", []), _card("b", [])),
        _pair(_card("a", [["collective", 0, 10, "tp", 1], ["compute", 1, 4]]),
              _card("b", [["collective", 7, 10, "tp", 1], ["compute", 0, 7]])),
        _pair(_card("a", [["collective", 5, 14, "tp", 2]], ["x", 0, 3], ["x", 1, 4], used=6, offset=-5),
              _card("b", [["compute", 0, 9]], ["y", 1, 4], ["x", 1, 4], used=1)),
        _pair(_card("a", [["collective", -2, 16, "tp", 3]]),
              _card("b", [["collective", 11, 14, "tp", 3], ["compute", 5, 10]])),
        _pair(_card("a", [["collective", 0, 2, "tp", 4]]),
              _card("b", [["compute", 5, 9]])),
        _pair(_card("a", [["compute", 0, 3], ["compute", 3, 7]]),
              _card("b", [["compute", 1, 8]])),
        _pair(_card("a", [["collective", 1, 8, "tp", 8]]), _card("b", [])),
        _pair(_card("a", [["compute", 0, 5], ["collective", 0, 10, "tp", 1],
                            ["collective", 0, 8, "tp", 2], ["collective", 1, 9, "tp", 3]]),
              _card("b", [["collective", 6, 10, "tp", 1], ["collective", 4, 8, "tp", 2]])),
        _pair(_card("a", [["compute", 0, 7], ["compute", 3, 7]], ["H", 0, 2**55 + 1],
                    ["H", 2**55, 10], ["H", 0, 1], ["aux", 0, 5], used=2**55 + 16),
              _card("b", [], ["H", 0, 3], ["H", 3, 2], used=3)),
        *(_trace(57721 + i) for i in range(24)),
    ]


def _expected(payload):
    lo, hi = payload["window"]
    observations = {}
    for card in payload["ranks"]:
        observations[card["id"]] = {
            (t0 + card["offset_ns"], t1 + card["offset_ns"], tuple(key))
            for _, t0, t1, *key in card["events"]
        }
    report = {}
    for card in payload["ranks"]:
        rank = card["id"]
        events = observations[rank]
        slices = []
        for a, b, key in events:
            if not key:
                slices.append((a, b, "compute"))
                continue
            arrivals = [
                start for r in payload["groups"][key[0]]
                for start, _, pair in observations[r] if key == pair
            ]
            if len(arrivals) < len(payload["groups"][key[0]]):
                slices.append((a, b, "missing"))
            else:
                point = max(arrivals)
                slices.extend([(a, point, "wait"), (point, b, "transfer")])
        boundaries = sorted({lo, hi} | {
            value for a, b, _ in slices for value in (a, b) if lo < value < hi
        })
        stats = dict.fromkeys(("compute_ns", "comm_ns", "busy_ns", "active_ns", "overlap_ns",
                               "exposed_comm_ns", "wait_ns", "unknown_ns"), 0)
        for start, end in zip(boundaries, boundaries[1:]):
            flags = {label for a, b, label in slices if a <= start < b}
            if not flags:
                continue
            duration = end - start
            stats["busy_ns"] += duration
            if "compute" in flags:
                stats["compute_ns"] += duration
            if flags - {"compute"}:
                stats["comm_ns"] += duration
                stats["overlap_ns" if "compute" in flags else "exposed_comm_ns"] += duration
            if flags & {"compute", "transfer"}:
                stats["active_ns"] += duration
            elif "missing" in flags:
                stats["unknown_ns"] += duration
            else:
                stats["wait_ns"] += duration
        edges = defaultdict(int)
        for arena, offset, size in card["regions"]:
            edges[arena, offset] += 1
            edges[arena, offset + size] -= 1
        previous, active, covered = 0, 0, 0
        for (_, address), change in sorted(edges.items()):
            if active:
                covered += address - previous
            previous = address
            active += change
        delta = covered - card["used_bytes"]
        report[rank] = dict(stats, accounted_bytes=covered,
                            overreported_bytes=max(0, delta), untracked_bytes=max(0, -delta))
    lower = max(row["active_ns"] for row in report.values())
    possible = sorted(name for name, row in report.items()
                      if row["active_ns"] + row["unknown_ns"] >= max(1, lower))
    return dict(by_rank=report, candidates=possible, straggler=possible[0] if len(possible) == 1 else None)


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
