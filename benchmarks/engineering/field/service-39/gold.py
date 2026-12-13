"""Online softmax over the active logical positions, without expanding paged K/V."""

import math


def solve(batch):
    q = batch["query"]
    k = batch["key_cache"]
    v = batch["value_cache"]
    by_slot = batch["layout_kv"] == "PA_BBND"
    width = len(q[0][0])
    block_size = len(k[0]) if by_slot else len(k[0][0])
    kv_heads = len(k[0][0]) if by_slot else len(k[0])
    group = len(q[0]) // kv_heads

    def reduce(request, h, token, positions):
        out = [0.0] * width
        high, normalizer = -math.inf, 0.0
        for pos in positions:
            page, slot = divmod(pos, block_size)
            physical = batch["block_table"][request][page]
            a, b = (slot, h // group) if by_slot else (h // group, slot)
            key = k[physical][a][b]
            value = v[physical][a][b]
            logit = sum(x * y for x, y in zip(token, key)) * batch["softmax_scale"]
            peak = max(high, logit)
            previous, weight = math.exp(high - peak), math.exp(logit - peak)
            out = [u * previous + weight * z for u, z in zip(out, value)]
            normalizer = normalizer * previous + weight
            high = peak
        return [x / normalizer for x in out]

    result = []
    for call in batch["calls"]:
        rows = []
        start = 0
        for req, length in enumerate(call["seq_lens_gpu"]):
            end = max(start, min(len(q), call["query_start_loc_gpu"][req + 1]))
            for t in range(start, end):
                absolute = t + length - end
                radius = (batch["sliding_window"] or length) - 1
                left = max(0, absolute - radius)
                stop = absolute + 1 if batch["causal"] else min(length, absolute + radius + 1)
                rows.append([reduce(req, h, token, range(left, stop)) for h, token in enumerate(q[t])])
            start = end
        result.append(rows)
    return result
