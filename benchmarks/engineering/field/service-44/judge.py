"""Verify an allocation witness and independently replay every supported deployment mix."""

from itertools import product
from random import Random

MIB = 1 << 20


def _point(buff, extra, draft, chunk):
    return dict(
        HCCL_BUFFSIZE=buff,
        num_redundant_experts=extra,
        num_speculative_tokens=draft,
        max_num_batched_tokens=chunk,
    )


def _scene(rng, mode):
    width = rng.choice((2, 4))
    config = dict(
        num_hidden_layers=rng.choice((24, 32, 40)),
        num_key_value_heads=width * rng.choice((1, 2, 4)),
        head_dim=128,
        block_size=rng.choice((64, 128)),
        num_blocks=rng.randint(400, 1024),
    )
    a, b = rng.sample((2048, 4096, 8192, 12288), 2)
    old = _point(128, 0, 1, a)
    new = _point(rng.choice((128, 256, 512)), width * rng.randint(0, 3), rng.randint(1, 5), b)
    ranks = []
    for _ in range(width):
        # The trace is an unordered collection of views. One pool stays live across a handoff.
        windows = {}
        for chunk in (a, b):
            dispatch, ffn = rng.randrange(768, 2304), rng.randrange(512, 1920)
            warm = 4096 if mode == 0 else rng.randrange(384, 1152)
            end = rng.randint(6, 12)
            rows = [
                ["profile_run", "scratch", 0, 4, warm],
                ["prefill", "scratch", 1, end, dispatch],
                ["prefill", "scratch", 2, end - 1, dispatch],
                ["prefill", "proj", end - 2, end + 1, ffn],
                ["prefill", "pack", end, end + 2, rng.randrange(128, 768)],
                ["decode", "verify", 0, 2, rng.randrange(768, 2816)],
                ["decode", "draft", 1 if mode == 1 else 2, 5, rng.randrange(384, 1792)],
            ]
            rng.shuffle(rows)
            windows[str(chunk)] = rows
        ranks.append(
            dict(
                windows=windows,
                free_mib=rng.randint(61100, 62900),
                fixed_mib=rng.randint(47200, 54800),
                margin_mib=rng.choice((256, 512, 768, 1024)),
                expert_mib=rng.choice((320, 384, 512, 640)),
                arenas=[
                    [rng.randint(1, 2), rng.randint(1, 2), rng.randint(0, 256), rng.choice((64, 2048))]
                    for _ in range(rng.randint(1, 3))
                ],
            )
        )
    if mode == 2:
        old, new = new, old
    elif mode == 3:
        old["num_speculative_tokens"] = 4
        old["HCCL_BUFFSIZE"] = 256
    elif mode == 4:
        ranks[-1]["free_mib"] -= 15000
    elif mode == 5:
        new = dict(old)
    return dict(
        model=config, ranks=ranks, previous=old, current=new, loss={k: rng.randint(1, 7) for k in old}
    )


def _trace(seed):
    rng = Random(seed)
    return _scene(rng, rng.randrange(10))


def _boundary(room):
    # Either backing off one draft position or releasing one copy per EP rank frees 128 MiB.
    ranks = []
    for slack in (room, room + 64):
        ranks.append(
            dict(
                free_mib=62000 + slack,
                fixed_mib=56000,
                margin_mib=240,
                expert_mib=128,
                arenas=[[2, 1, 0, 2048]],
                windows={
                    "4096": [
                        ["profile_run", "tmp", 0, 1, 128],
                        ["prefill", "x", 2, 6, 512],
                        ["prefill", "x", 3, 5, 512],
                        ["prefill", "y", 4, 6, 256],
                        ["prefill", "z", 6, 8, 512],
                    ]
                },
            )
        )
    model = dict(num_hidden_layers=32, num_key_value_heads=4, head_dim=128, block_size=128, num_blocks=1024)
    old, new = _point(256, 0, 1, 4096), _point(256, 2, 2, 4096)
    return dict(model=model, previous=old, current=new, ranks=ranks, loss=_point(5, 1, 1, 7))


def cases():
    rng = Random(93011)
    return [_boundary(offset) for offset in (0, -128, -129, -257)] + [_scene(rng, i) for i in range(9)]


def _live(events, phase, tick):
    owners = {}
    for name, storage, begin, end, size in events:
        if name == phase and begin <= tick < end:
            owners[storage] = size
    return sum(owners.values()) * MIB


def _ledger(job, rank, rev):
    model, width = job["model"], len(job["ranks"])
    rank_heads, rem = divmod(model["num_key_value_heads"], width)
    assert not rem
    token_bytes = 2 * rank_heads * model["head_dim"] * 2
    page_column = model["block_size"] * token_bytes * model["num_blocks"]
    target = model["num_hidden_layers"] * page_column
    drafts = rev["num_speculative_tokens"] * page_column
    arena_bytes = 0
    for ways, slots, header, align in rank["arenas"]:
        amount = rev["HCCL_BUFFSIZE"] * MIB * ways * slots + header * 1024
        quantum = align * 1024
        arena_bytes += amount + (-amount) % quantum
    records = rank["windows"][str(rev["max_num_batched_tokens"])]
    return {
        "HCCL_BUFFSIZE": arena_bytes,
        "num_redundant_experts": rev["num_redundant_experts"] * rank["expert_mib"] * MIB // width,
        "num_speculative_tokens": target + drafts,
        "max_num_batched_tokens": max(_live(records, phase, start) for phase, _, start, _, _ in records),
    }


def _numbers(value, expected):
    return (
        type(value) is dict
        and value.keys() == expected.keys()
        and all(type(v) is int and expected[k] == v for k, v in value.items())
    )


def verify(payload, prediction):
    if type(prediction) is not dict or set(prediction) != {"incident", "rollback", "headroom_bytes"}:
        return False
    incident = prediction["incident"]
    if type(incident) is not dict or set(incident) != {
        "rank", "phase", "tick", "headroom_bytes", "delta_bytes"
    }:
        return False
    who, tick = incident["rank"], incident["tick"]
    ranks = payload["ranks"]
    if type(who) is not int or not 0 <= who < len(ranks) or type(tick) is not int:
        return False
    previous, current = payload["previous"], payload["current"]
    old = [_ledger(payload, rank, previous) for rank in ranks]
    new = [_ledger(payload, rank, current) for rank in ranks]
    balances = [
        (r["free_mib"] - r["fixed_mib"] - r["margin_mib"]) * MIB - sum(totals.values())
        for r, totals in zip(ranks, new)
    ]
    if type(incident["headroom_bytes"]) is not int or incident["headroom_bytes"] != min(balances):
        return False
    windows = ranks[who]["windows"][str(current["max_num_batched_tokens"])]
    if balances[who] != min(balances) or _live(windows, incident["phase"], tick) != new[who][
        "max_num_batched_tokens"
    ]:
        return False
    keys = ("HCCL_BUFFSIZE", "num_redundant_experts", "num_speculative_tokens", "max_num_batched_tokens")
    delta = [{k: today[k] - yesterday[k] for k in keys} for yesterday, today in zip(old, new)]
    evidence = dict(zip(("hccl", "eplb", "kv", "workspace"), (delta[who][k] for k in keys)))
    if not _numbers(incident["delta_bytes"], evidence):
        return False

    changed = [k for k in keys if current[k] != previous[k]]
    winners = {}
    best = None
    for flags in product((False, True), repeat=len(changed)):
        undo = frozenset(k for k, flag in zip(changed, flags) if flag)
        rooms = [room + sum(d[k] for k in undo) for room, d in zip(balances, delta)]
        if min(rooms) < 0:
            continue
        score = sum(payload["loss"][k] for k in undo), len(undo)
        if best is None or score < best:
            winners.clear()
            best = score
        if score == best:
            winners[undo] = rooms
    submitted, free = prediction["rollback"], prediction["headroom_bytes"]
    if best is None:
        return submitted is None and free is None
    if type(submitted) is not list or any(type(k) is not str for k in submitted):
        return False
    return (
        len(set(submitted)) == len(submitted)
        and type(free) is list
        and all(type(v) is int for v in free)
        and winners.get(frozenset(submitted)) == free
    )
