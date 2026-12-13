"""Counterfactual replay of strict-greedy verification and fixed-work completion times."""

from copy import deepcopy
from fractions import Fraction
from random import Random


def _graph(batch, k):
    return dict(
        target=dict(entry="decoder", pool="mem1", rows=batch * (k + 1)),
        draft=dict(entry="predictor", pool="mem2", rows=batch),
    )


def _profile(name, k, sample):
    return dict(id=name, next_n=k, graph=_graph(3, k) if k else None, samples={"mix": sample})


def cases():
    direct = _profile(
        "c1",
        0,
        dict(
            output="7a42",
            target_us=1170,
            post_us=30,
            draft_us=[],
            draft_ids=[[], [], []],
            target_ids=[[2], [5], [7]],
        ),
    )
    m2 = _profile(
        "c2",
        2,
        dict(
            output="7a42",
            target_us=1190,
            post_us=20,
            draft_us=[86, 84],
            draft_ids=[[2, 1], [4, 2], [7, 9]],
            target_ids=[[2, 1, 9], [5, 2, 4], [7, 8, 8]],
        ),
    )
    default = dict(
        runtime=dict(draft_cache=2, checkpoints=3),
        traffic=dict(mix=dict(demand_tokens=480, seq_lens=[13, 142, 317], reference="7a42")),
        profiles=[direct, m2],
    )
    fixed = [deepcopy(default)]
    for side, key, value in (
        ("target", "entry", "predictor"),
        ("target", "pool", "mem2"),
        ("target", "rows", 8),
        ("draft", "rows", 2),
    ):
        trial = deepcopy(default)
        trial["profiles"][1]["graph"][side][key] = value
        fixed.append(trial)
    for resource in default["runtime"]:
        trial = deepcopy(default)
        trial["runtime"][resource] -= 1
        fixed.append(trial)
    for patch in (
        {"draft_us": [85]},
        {"draft_us": [900, 1000]},
        {"output": "a59d"},
        {"draft_ids": [[3, 1], [4, 2], [1, 8]]},
        {"draft_ids": [[2, 1], [5, 2], [7, 8]]},
    ):
        trial = deepcopy(default)
        trial["profiles"][1]["samples"]["mix"].update(patch)
        fixed.append(trial)
    tie = deepcopy(default)
    tie["profiles"].append({**deepcopy(m2), "id": "c3", "graph": None})
    fixed.append(tie)
    # The long-context shape reverses the result at one mix, but not at another.
    for demand in (120, 4800):
        trial = deepcopy(default)
        trial["traffic"]["long"] = dict(demand_tokens=demand, seq_lens=[4780], reference="8927")
        trial["profiles"][0]["samples"]["long"] = dict(
            output="8927",
            target_us=995,
            draft_us=[],
            post_us=5,
            draft_ids=[[]],
            target_ids=[[9]],
        )
        trial["profiles"][1]["samples"]["long"] = dict(
            output="8927",
            target_us=1195,
            draft_us=[195, 205],
            post_us=5,
            draft_ids=[[8, 3]],
            target_ids=[[9, 3, 6]],
        )
        fixed.append(trial)
    absent = deepcopy(fixed[-1])
    del absent["profiles"][1]["samples"]["long"]
    fixed.append(absent)
    return fixed


def _trace(seed):
    rng = Random(seed)
    traffic, paths = {}, {}
    for i in range(rng.randint(1, 4)):
        label = f"b{i}-{rng.randrange(1000)}"
        batch = rng.randint(1, 8)
        traffic[label] = dict(
            demand_tokens=rng.randint(100, 8200),
            seq_lens=[rng.randint(2, 8192) for _ in range(batch)],
            reference=f"{rng.randrange(1 << 28):07x}",
        )
        targets = [[rng.randrange(1, 32000) for _ in range(5)] for _ in range(batch)]
        a = rng.choice([0.25, 0.65, 0.9, 1])
        drafts = [[v if rng.random() < a else v + 1 for v in row[:-1]] for row in targets]
        paths[label] = targets, drafts, rng.randint(850, 2450)

    profiles = []
    largest = max(len(row["seq_lens"]) for row in traffic.values())
    for k in range(rng.randint(3, 5)):
        samples = {}
        for label, shape in traffic.items():
            targets, drafts, base = paths[label]
            samples[label] = dict(
                output=shape["reference"],
                target_us=base + k * rng.randint(75, 380),
                draft_us=[rng.randint(65, 435) for _ in range(k)],
                post_us=rng.randint(15, 55),
                draft_ids=[r[:k] for r in drafts],
                target_ids=[r[: k + 1] for r in targets],
            )
        graph = _graph(largest, k) if k and rng.randrange(4) else None
        if k:
            fault = rng.randrange(12)
            shape = rng.choice(list(samples))
            if fault == 0:
                del samples[shape]
            elif fault == 1:
                samples[shape]["output"] = f"{int(samples[shape]['output'], 16) ^ 1:07x}"
            elif fault == 2:
                samples[shape]["draft_us"].pop()
            elif graph and fault in (3, 4):
                key = rng.choice(["pool", "entry"])
                graph["target"][key] = graph["draft"][key]
            elif graph and fault == 5:
                graph[rng.choice(["draft", "target"])]["rows"] -= 1
        profiles.append(dict(id=f"c{k}-{rng.randrange(500)}", next_n=k, graph=graph, samples=samples))
    rng.shuffle(profiles)
    return dict(
        traffic=traffic,
        profiles=profiles,
        runtime=dict(draft_cache=rng.randint(1, 5), checkpoints=rng.randint(2, 6)),
    )


def _replay(p, profile):
    depth = profile["next_n"]
    resources, graph = p["runtime"], profile["graph"]
    if depth > resources["draft_cache"] or depth >= resources["checkpoints"]:
        return None
    if graph and any(graph["draft"][k] == graph["target"][k] for k in ("pool", "entry")):
        return None
    duration = Fraction()
    frames = {}
    for label, shape in p["traffic"].items():
        sample = profile["samples"].get(label)
        if not sample or sample["output"] != shape["reference"] or len(sample["draft_us"]) != depth:
            return None
        n = len(shape["seq_lens"])
        if graph and (graph["draft"]["rows"] < n or graph["target"]["rows"] < n * (depth + 1)):
            return None
        us = sum(sample["draft_us"], sample["target_us"] + sample["post_us"])
        emit, commit, ends = [], [], []
        for r, start in enumerate(shape["seq_lens"]):
            actual = []
            for i, target in enumerate(sample["target_ids"][r]):
                actual.append(target)
                if i == depth or sample["draft_ids"][r][i] != target:
                    break
            emit.append(actual)
            commit.append(len(actual) - 1)
            ends.append(start + len(actual))
        frames[label] = dict(cycle_us=us, checkpoint=commit, seq_lens=ends, token_ids=emit)
        duration += Fraction(shape["demand_tokens"] * us, sum(map(len, emit)))
    return duration, frames


def _matches(expected, got):
    if isinstance(expected, dict):
        return isinstance(got, dict) and all(_matches(v, got.get(k)) for k, v in expected.items())
    if isinstance(expected, list):
        return (
            isinstance(got, list)
            and len(expected) == len(got)
            and all(_matches(v, w) for v, w in zip(expected, got))
        )
    return type(expected) is type(got) and expected == got


def verify(payload, prediction):
    if not isinstance(prediction, dict):
        return False
    times = []
    current = baseline = None
    for profile in payload["profiles"]:
        result = _replay(payload, profile)
        if result is None:
            continue
        us, frames = result
        times.append(us)
        if profile["next_n"] == 0:
            baseline = us
        if profile["id"] == prediction.get("engine"):
            slots = prediction.get("draft_kv_slots")
            if not isinstance(slots, list) or len(slots) != profile["next_n"]:
                return False
            if any(
                type(i) is not int or i not in range(payload["runtime"]["draft_cache"]) for i in slots
            ):
                return False
            if len(set(slots)) != len(slots) or not _matches(frames, prediction.get("frames")):
                return False
            current = us
    if current is None or current != min(times):
        return False
    gain = (baseline - current) * 10000 // current
    return _matches(gain, prediction.get("gain_bps"))
