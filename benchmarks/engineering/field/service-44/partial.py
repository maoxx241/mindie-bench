"""Compute rank-local peaks accurately but always restore the whole old launch on pressure."""


def _measure(p, launch):
    n = len(p["ranks"])
    m = p["model"]
    for rank in p["ranks"]:
        intervals = rank["windows"][str(launch["max_num_batched_tokens"])]
        peak = (0, "", 0)
        for phase, _, t, _, _ in intervals:
            active = {
                key: size for name, key, a, b, size in intervals if name == phase and a <= t < b
            }
            peak = max(peak, (sum(active.values()), phase, t))
        pages = m["num_blocks"] * m["block_size"]
        heads = m["num_key_value_heads"] // n
        attention = 4 * pages * heads * m["head_dim"]
        charged = dict(
            kv=(m["num_hidden_layers"] + launch["num_speculative_tokens"]) * attention,
            eplb=(launch["num_redundant_experts"] // n) * rank["expert_mib"] * 1048576,
            hccl=0,
            workspace=peak[0] * 1048576,
        )
        for dirs, slots, meta, q in rank["arenas"]:
            allocation = launch["HCCL_BUFFSIZE"] * 1024 * dirs * slots + meta
            charged["hccl"] += (allocation + q - 1) // q * q * 1024
        avail = rank["free_mib"] - rank["fixed_mib"] - rank["margin_mib"]
        yield avail * 1048576 - sum(charged.values()), charged, peak


def solve(p):
    before, after = p["previous"], p["current"]
    old = list(_measure(p, before))
    new = list(_measure(p, after))
    i = min(range(len(new)), key=lambda r: new[r][0])
    left, values, (_, stage, t) = new[i]
    switch = [name for name in before if before[name] != after[name]] if left < 0 else []
    result = [row[0] for row in (old if switch else new)]
    return {
        "incident": dict(
            rank=i, phase=stage, tick=t, headroom_bytes=left,
            delta_bytes={k: values[k] - old[i][1][k] for k in values},
        ),
        "rollback": switch if min(result) >= 0 else None,
        "headroom_bytes": result if min(result) >= 0 else None,
    }
