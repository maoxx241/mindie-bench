"""CPU layer replay. solve(batch) returns a list of packed TND layer outputs."""

import math


def solve(batch):
    q = batch["query"]
    k, v = batch["key_cache"], batch["value_cache"]
    by_slot = batch["layout_kv"] == "PA_BBND"
    page = len(k[0]) if by_slot else len(k[0][0])
    heads = len(k[0][0]) if by_slot else len(k[0])
    group = len(q[0]) // heads
    scale = len(k[0][0][0]) ** -0.5
    window = batch["sliding_window"]

    def read(cache, req, pos, head):
        block, slot = divmod(pos, page)
        data = cache[batch["block_table"][req][block]]
        return data[slot][head] if by_slot else data[head][slot]

    outputs = []
    for call in batch["calls"]:
        rows = []
        offsets = call["query_start_loc_gpu"]
        for request, length in enumerate(call["seq_lens_cpu"]):
            end = offsets[request + 1]
            for t in range(offsets[request], end):
                limit = length - (end - t - 1) if batch["causal"] else length
                positions = range(max(0, limit - window) if window else 0, limit)
                row = []
                for h, query in enumerate(q[t]):
                    scores = []
                    for pos in positions:
                        key = read(k, request, pos, h // group)
                        scores.append(scale * sum(x * y for x, y in zip(query, key)))
                    peak = max(scores)
                    weights = [math.exp(s - peak) for s in scores]
                    values = [read(v, request, pos, h // group) for pos in positions]
                    row.append([
                        sum(w * value[j] for w, value in zip(weights, values)) / sum(weights)
                        for j in range(len(query))
                    ])
                rows.append(row)
        outputs.append(rows)
    return outputs
