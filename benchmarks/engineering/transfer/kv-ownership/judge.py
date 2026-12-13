"""Expand logical token/head coordinates, then validate the retained reader sets after each event."""

from collections import defaultdict, deque
from random import Random


def _open(rid, generation, tokens, cached, rotation, src, dst):
    return dict(op="open", id=rid, generation=generation, tokens=tokens, cached=cached,
                rotation=rotation, src=src, dst=dst)


def _end(op, rid, generation, rank=None):
    result = dict(op=op, id=rid, generation=generation)
    if rank is not None:
        result["rank"] = rank
    return result


def _trace(seed: int) -> dict:
    rng = Random(seed)
    h, p, d = (rng.choice((1, 2, 4, 8)) for _ in range(3))
    a, b = rng.randint(2, 6), rng.randint(2, 6)

    def start(name, gen, suffix, shared):
        n = rng.randint(3, 13)
        prefix = rng.randrange(min(n, a)) if shared else rng.randint(0, n)
        src, dst = [], []
        for _ in range(p):
            pages = rng.sample(range(suffix, suffix + 40), (n + a - 1) // a)
            if shared:
                pages[0] = 0
            src.append(pages + rng.sample(range(1, 30), rng.randrange(4)))
        for _ in range(d):
            pages = rng.sample(range(suffix, suffix + 40), (n + b - 1) // b)
            dst.append(pages + [rng.randrange(8)] * rng.randrange(3))
        return _open(name, gen, n, prefix, rng.randrange(19), src, dst)

    share = bool(seed % 2)
    first = start("q2", 1, 100, share)
    other = start("q10", 3, 200, share)
    retry = start("q2", 4, 300, share)
    rank = rng.randrange(d)
    events = [
        first, other, _end("ack", "q2", 1, rank), _end("ack", "q2", 1, rank),
        retry, _end("timeout", "q2", 1), first, _end("ack", "q10", 3, rng.randrange(d)),
    ]
    completions = [_end("ack", "q2", 4, i) for i in range(d)]
    completions.extend([_end("cancel", "q10", 3), _end("timeout", "q10", 3)])
    rng.shuffle(completions)
    events.extend(completions)
    events.extend([retry, start("q2", 5, 400, False), _end("timeout", "q2", 5)])
    return dict(heads=h, p_tp=p, d_tp=d, p_page=a, d_page=b, events=events)


def _single(*events):
    return dict(heads=1, p_tp=1, d_tp=1, p_page=4, d_page=4, events=list(events))


def cases() -> list[dict]:
    first = _open("a", 1, 6, 0, 0, [[1, 7]], [[3, 9]])
    second = _open("b", 2, 7, 1, 0, [[1, 8]], [[4, 2]])
    retry = _open("a", 3, 5, 2, 0, [[1, 6, 41]], [[11, 0, 19]])
    confirm = _end("ack", "a", 1, 0)
    stop = _end("cancel", "b", 2)
    same = _open("a", 1, 6, 6, 3, [[0, 2, 5]], [[1, 2, 99]])
    replica = _open("p", 4, 3, 1, 1, [[1], [2], [3], [4]], [[20], [30]])
    shard = _open("m", 1, 5, 2, 1, [[4, 8], [4, 9]], [[8, 9, 4]])
    return [
        _single(first, confirm), _single(first, second, confirm, stop),
        _single(first, second, stop, confirm),
        _single(first, retry, confirm, _end("ack", "a", 3, 0), first),
        _single(first, _end("timeout", "a", 1), confirm, first, retry),
        _single(same, confirm, same),
        _single(_open("z", 1, 0, 0, 0, [[8]], [[11]])),
        _single(first, _open("a", 2, 6, 6, 3, [[7, 31, 4]], [[1, 2, 99]])),
        _single(first, confirm, second, stop),
        dict(heads=2, p_tp=4, d_tp=2, p_page=4, d_page=4,
             events=[replica, _end("ack", "p", 4, 1), _end("timeout", "p", 4)]),
        dict(heads=4, p_tp=2, d_tp=1, p_page=3, d_page=2, events=[shard, _end("ack", "m", 1, 0)]),
        dict(heads=1, p_tp=1, d_tp=4, p_page=6, d_page=3,
             events=[_open("a", 1, 6, 3, 0, [[1, 19]], [[1, 9] for _ in range(4)])]
             + [_end("ack", "a", 1, i) for i in [1, 2, 3, 0]]),
        *(_trace(32936 + i) for i in range(20)),
    ]


def _lanes(heads, ranks):
    lanes = max(heads, ranks)
    positions = defaultdict(list)
    for index in range(lanes):
        rank, offset = divmod(index, lanes // ranks)
        positions[index // (lanes // heads)].append((rank, offset))
    return positions


def _plan(config, job):
    send = _lanes(config["heads"], config["p_tp"])
    recv = _lanes(config["heads"], config["d_tp"])
    plans = {}
    for head, targets in recv.items():
        providers = deque(send[head])
        providers.rotate(-(job["rotation"] % len(providers)))
        for target, slot in targets:
            rank, lane = providers[0]
            providers.rotate(-1)
            packets = plans[target, slot] = []
            for token in range(job["cached"], job["tokens"]):
                i, x = divmod(token, config["p_page"])
                j, y = divmod(token, config["d_page"])
                if x and y and packets:
                    packets[-1][-1] += 1
                else:
                    packets.append([target, job["dst"][target][j], y, slot,
                                    rank, job["src"][rank][i], x, lane, 1])
    return [row for key in sorted(plans) for row in plans[key]]


def _expected(payload):
    # Reconstruct pending readers from accepted operations, independently of any page counters.
    history = []
    latest = {}
    live = set()
    frames = []
    for event in payload["events"]:
        current = (event["id"], event["generation"])
        rid, generation = current
        copies = []
        offered = set()
        if event["op"] == "open":
            if generation > latest.get(rid, 0):
                latest[rid] = generation
                copies = _plan(payload, event)
                for rank, pages in enumerate(event["src"]):
                    for index, page in enumerate(pages):
                        if index * payload["p_page"] < event["tokens"]:
                            offered.add((rank, page))
                history.append((current, copies, set()))
        else:
            for key, rows, complete in history:
                if key == current:
                    if event["op"] == "ack":
                        complete.add(event["rank"])
                    else:
                        complete.update(range(payload["d_tp"]))
        targets = defaultdict(set)
        retained = set()
        for key, rows, complete in history:
            if latest[key[0]] == key[1]:
                for row in rows:
                    if row[0] not in complete:
                        targets[key].add(row[0])
                        retained.add((row[4], row[5]))
        frames.append(dict(
            copies=copies, released=[list(page) for page in sorted((live | offered) - retained)],
            pending=[[name, gen, sorted(targets[name, gen])] for name, gen in sorted(targets)],
        ))
        live = retained
    return {"frames": frames}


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
