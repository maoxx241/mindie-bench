"""Check complete plans by evaluating every feasible deployment and bounded block allocation."""

from fractions import Fraction
from itertools import product
from math import ceil
from random import Random


def _trace(seed: int) -> dict:
    rng = Random(seed)
    r = rng.randint(2, 4)
    n = rng.randint(4, 9)
    owners = [0] * (n - r + 1) + list(range(1, r)) if seed % 2 else rng.choices(range(r), k=n)
    limits = [owners.count(i) + rng.choice((0, 1, 2)) for i in range(r)]
    moves = [[e, to, rng.randint(0, 45)] for e in range(n) for to in range(r) if to != owners[e]]
    rng.shuffle(moves)
    steps = []
    for _ in range(rng.randint(1, 5)):
        routes = [[rng.randint(0, 8) if rng.random() < .65 else 0 for _ in range(n)] for _ in range(r)]
        steps.append(dict(routes=routes, base_us=[rng.randrange(50) for _ in range(r)], slots=rng.randrange(6)))
    return dict(
        owners=owners, expert_limits=limits, token_us=[rng.randint(1, 6) for _ in range(n)],
        link_tokens_per_us=[rng.randint(1, 9) for _ in range(r)], collective_start_us=rng.randrange(8),
        steps=steps, trigger_bp=rng.choice([10000, 11250, 13500, 18500]),
        min_gain_us=rng.choice([0, 7, 17, 45]), sla_us=rng.randint(90, 210),
        pending=[rng.randrange(41) for _ in range(r)], block=rng.choice([4, 8, 16]),
        launch_us=[rng.randrange(10) for _ in range(r)], block_us=[rng.randint(3, 13) for _ in range(r)],
        moves=moves,
    )


def _hot(**overrides):
    fixture = dict(
        owners=[0, 0, 1], expert_limits=[3, 3], token_us=[1, 1, 1],
        link_tokens_per_us=[3, 3], collective_start_us=3, block=8,
        steps=[dict(routes=[[12, 12, 0], [0, 0, 3]], base_us=[0, 0], slots=2) for _ in range(4)],
        moves=[[1, 1, 1], [0, 1, 1]], trigger_bp=11000, min_gain_us=0, sla_us=30,
        pending=[3, 22], launch_us=[2, 3], block_us=[3, 1],
    )
    return {**fixture, **overrides}


def cases() -> list[dict]:
    overload = dict(routes=[[6, 6, 0], [0, 0, 0]], base_us=[0, 0], slots=2)
    empty = dict(routes=[[0, 0, 0], [0, 0, 0]], base_us=[0, 0], slots=1)
    tie = dict(routes=[[10, 10, 0], [0, 0, 0]], base_us=[10, 0], slots=1)
    threshold = dict(routes=[[12, 12, 0], [0, 0, 8]], base_us=[0, 0], slots=2)
    uneven = [
        dict(routes=[[15, 5, 0], [0, 0, 0]], base_us=[0, 15], slots=2),
        dict(routes=[[11, 16, 0], [0, 0, 0]], base_us=[0, 0], slots=1),
    ]
    return [
        _hot(), _hot(expert_limits=[3, 1]), _hot(moves=[]),
        _hot(steps=[empty], pending=[0, 0]), _hot(steps=[empty, empty], pending=[5, 5]),
        _hot(steps=[empty, empty, empty], pending=[7, 9]), _hot(pending=[0, 0], sla_us=12),
        _hot(steps=[overload, tie, tie], moves=[[0, 1, 5]], sla_us=17),
        _hot(steps=uneven, collective_start_us=0, link_tokens_per_us=[20, 20], sla_us=40),
        _hot(steps=[threshold], trigger_bp=15000, link_tokens_per_us=[100, 100], collective_start_us=0),
        _hot(steps=[threshold], trigger_bp=14999, link_tokens_per_us=[100, 100], collective_start_us=0),
        _hot(steps=[tie], moves=[[1, 1, 0]], min_gain_us=2, link_tokens_per_us=[2, 3]),
        _hot(steps=[tie], moves=[[1, 1, 0]], min_gain_us=1, link_tokens_per_us=[2, 3]),
        _hot(steps=[dict(empty, base_us=[2**55 + 1, 2**55])], sla_us=2**55 + 2),
        _hot(steps=[dict(empty, base_us=[8, 2])], pending=[4, 2], sla_us=13),
        _hot(steps=[overload, tie, tie], moves=[[0, 1, 5]], sla_us=15),
        _hot(steps=[dict(tie, routes=[[4, 7, 0], [0, 0, 1]], base_us=[0, 0]),
                    dict(tie, routes=[[10, 4, 0], [0, 0, 1]], base_us=[0, 0])],
             moves=[[0, 1, 0], [1, 1, 0]], link_tokens_per_us=[100, 100], collective_start_us=0),
        _hot(steps=[dict(empty, routes=[[0, 0, 2], [3, 0, 0]], base_us=[4, 13])],
             link_tokens_per_us=[1, 6], moves=[]),
        _hot(steps=[dict(tie, routes=[[4, 8, 0], [0, 0, 3]], base_us=[2**55 + 1, 2**55])],
             sla_us=2**55 + 14, link_tokens_per_us=[6, 6], collective_start_us=0,
             trigger_bp=10000, moves=[[0, 1, 0]]),
        *(_trace(44077 + i) for i in range(23)),
    ]


def _timeline(data, move):
    size = len(data["pending"])
    ranks = range(size)
    assigned = data["owners"][:]
    if move:
        assigned[move[0]] = move[1]
    result = []
    for i, step in enumerate(data["steps"]):
        traffic = [[0] * size for _ in ranks]
        work = step["base_us"][:]
        for expert, target in enumerate(assigned):
            requests = [source[expert] for source in step["routes"]]
            work[target] += sum(requests) * data["token_us"][expert]
            for src in ranks:
                if src != target:
                    traffic[src][target] += requests[src]
        wire = []
        for rank, inbound in enumerate(zip(*traffic)):
            tokens = max(sum(inbound), sum(traffic[rank]))
            delay = ceil(Fraction(tokens, data["link_tokens_per_us"][rank]))
            wire.append(delay + (data["collective_start_us"] if delay else 0))
        extra = move[2] if i == 0 and move else 0
        wait = [max(work) - work[r] + max(wire) - wire[r] for r in ranks]
        result.append((max(work) + max(wire) + extra, work, wait))
    return result


def _expected(data):
    baseline = _timeline(data, None)
    times = [row[0] for row in baseline]
    cumulative = [sum(col) for col in zip(*(row[1] for row in baseline))]
    mean = Fraction(sum(cumulative), len(cumulative))
    eligible = []
    if mean and max(cumulative) / mean > Fraction(data["trigger_bp"], 10000):
        for move in data["moves"]:
            target = move[1]
            if data["owners"].count(target) + 1 > data["expert_limits"][target]:
                continue
            rows = _timeline(data, move)
            delays = [row[0] for row in rows]
            benefit = sum(a - b for a, b in zip(times, delays))
            if benefit <= data["min_gain_us"]:
                continue
            if any(b > a and b > data["sla_us"] for a, b in zip(times, delays)):
                continue
            eligible.append((-benefit, max(delays), move[:2], rows))
    chosen = None
    gain = 0
    selected = baseline
    if eligible:
        cost, _, chosen, selected = min(eligible)
        gain = -cost

    left = data["pending"][:]
    block = data["block"]
    schedule, actual_times = [], []
    for (time, local, _), step in zip(selected, data["steps"]):
        optimum = (0, [0] * len(left), time)
        if time <= data["sla_us"]:
            choices = [range(min(step["slots"], ceil(Fraction(n, block))) + 1) for n in left]
            for counts in product(*choices):
                if sum(counts) > step["slots"]:
                    continue
                work = [
                    load + (data["launch_us"][r] + count * data["block_us"][r] if count else 0)
                    for r, (load, count) in enumerate(zip(local, counts))
                ]
                elapsed = time - max(local) + max(work)
                if elapsed <= data["sla_us"]:
                    chunks = [min(n, k * block) for n, k in zip(left, counts)]
                    optimum = max(optimum, (sum(chunks), chunks, elapsed))
        _, use, final = optimum
        schedule.append(use)
        actual_times.append(final)
        left = [n - count for count, n in zip(use, left)]
    return dict(
        baseline_us=times, move=chosen, gain_us=gain, decode_us=[row[0] for row in selected],
        sync_wait_us=[row[2] for row in selected], chunks=schedule, joint_us=actual_times, remaining=left,
    )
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
