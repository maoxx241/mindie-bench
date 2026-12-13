"""Alternative dense solution using the transpose layout and a per-query slice."""

from math import exp


def solve(p):
    def canonical(tensor):
        if p["layout_kv"] == "PA_BBND":
            return tensor
        return [list(zip(*page)) for page in tensor]

    keys, values = map(canonical, [p["key_cache"], p["value_cache"]])
    ratio = len(p["query"][0]) // len(keys[0][0])
    results = []
    for call in p["calls"]:
        layer = []
        for i, pages in enumerate(p["block_table"]):
            start = len(layer)
            queries = p["query"][start:max(start, call["query_start_loc_gpu"][i + 1])]
            length = call["seq_lens_gpu"][i]
            context = [(a, b) for page in pages for a, b in zip(keys[page], values[page])][:length]
            for index, qs in enumerate(queries, start=length - len(queries)):
                w = p["sliding_window"] or length
                stop = index + 1 if p["causal"] else index + w
                view = context[max(0, index + 1 - w):stop]
                rows = []
                for h, q in enumerate(qs):
                    scores = [sum(a * b for a, b in zip(q, k[h // ratio])) * p["softmax_scale"] for k, _ in view]
                    top = max(scores)
                    weights = [exp(s - top) for s in scores]
                    rows.append([sum(wt * v[h // ratio][j] for wt, (_, v) in zip(weights, view))
                                 / sum(weights) for j in range(len(q))])
                layer.append(rows)
        results.append(layer)
    return results
