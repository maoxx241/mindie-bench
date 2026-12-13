"""One-sided window. Short chunks can conceal the missing upper bound for noncausal rows."""

import math


def solve(p):
    def materialize(array, blocks):
        view = [array[b] for b in blocks]
        if p["layout_kv"] == "PA_BNBD":
            view = [zip(*rows) for rows in view]
        return [token for block in view for token in block]

    result = []
    for call in p["calls"]:
        output = []
        for i, n in enumerate(call["seq_lens_gpu"]):
            end = call["query_start_loc_gpu"][i + 1]
            blocks = p["block_table"][i]
            key = materialize(p["key_cache"], blocks)
            value = materialize(p["value_cache"], blocks)
            for t in range(len(output), end):
                position = n - end + t
                left = max(0, position + 1 - (p["sliding_window"] or n))
                right = position + 1 if p["causal"] else n
                row = []
                for h, q in enumerate(p["query"][t]):
                    head = h * len(key[0]) // len(p["query"][t])
                    scores = [sum(u * v for u, v in zip(q, k[head])) * p["softmax_scale"] for k in key[left:right]]
                    weights = [math.exp(s - max(scores)) for s in scores]
                    row.append([sum(w * v[head][d] for w, v in zip(weights, value[left:right]))
                                / sum(weights) for d in range(len(q))])
                output.append(row)
        result.append(output)
    return result
