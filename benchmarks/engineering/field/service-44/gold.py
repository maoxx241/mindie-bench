"""Evaluate complete launch revisions against the rank-local allocation timeline."""

from collections import defaultdict
from itertools import combinations

MIB = 1 << 20


def _watermark(windows):
    events = defaultdict(list)
    for phase, owner, start, end, mib in windows:
        events[phase].extend([(start, 1, owner, mib), (end, -1, owner, mib)])
    best = (0, "", 0)
    for phase, points in events.items():
        refs = defaultdict(int)
        used = 0
        for tick, change, owner, mib in sorted(points):
            if not refs[owner]:
                used += mib
            refs[owner] += change
            if not refs[owner]:
                used -= mib
            if used > best[0]:
                best = used, phase, tick
    return best


def _run(payload, cfg):
    model, ranks = payload["model"], payload["ranks"]
    extent = model["num_blocks"] * model["block_size"] * model["head_dim"]
    heads = model["num_key_value_heads"] // len(ranks)
    layers = model["num_hidden_layers"] + cfg["num_speculative_tokens"]
    kv = extent * layers * heads * 4
    copies = cfg["num_redundant_experts"] // len(ranks)
    for rank in ranks:
        peak, phase, tick = _watermark(rank["windows"][str(cfg["max_num_batched_tokens"])])
        slabs = 0
        for d, n, meta, align in rank["arenas"]:
            kib = cfg["HCCL_BUFFSIZE"] * 1024 * d * n + meta
            slabs += ((kib + align - 1) // align) * align
        buckets = dict(kv=kv, workspace=peak * MIB, hccl=slabs * 1024, eplb=copies * rank["expert_mib"] * MIB)
        free = (rank["free_mib"] - rank["margin_mib"] - rank["fixed_mib"]) * MIB
        yield free - sum(buckets.values()), phase, tick, buckets


def solve(payload):
    now, prior = payload["current"], payload["previous"]
    worst, (budget, phase, tick, parts) = min(enumerate(_run(payload, now)), key=lambda pair: pair[1][0])
    base_parts = list(_run(payload, prior))[worst][3]
    witness = dict(
        rank=worst,
        phase=phase,
        tick=tick,
        headroom_bytes=budget,
        delta_bytes={k: v - base_parts[k] for k, v in parts.items()},
    )
    changed = [key for key in now if now[key] != prior[key]]
    choices = [s for n in range(len(changed) + 1) for s in combinations(changed, n)]
    choices.sort(key=lambda keys: (sum(payload["loss"][k] for k in keys), len(keys)))
    for keys in choices:
        trial = {**now, **{k: prior[k] for k in keys}}
        balances = [row[0] for row in _run(payload, trial)]
        if min(balances) >= 0:
            return dict(incident=witness, rollback=list(keys), headroom_bytes=balances)
    return dict(incident=witness, rollback=None, headroom_bytes=None)
