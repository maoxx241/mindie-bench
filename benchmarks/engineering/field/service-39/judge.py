"""Independent dense CPU reference for successive paged GQA output probes.

[Role] Compare every active output coordinate with the logical attention result.
[Invariants] No physical kernel, timing, acceptance-rate or text-generation claims.
[Timeouts & Locks] Fixed small tensor bounds. The outer CPU judge isolates the solver.
[Side-Effect Policy] Pure standard-library generation and validation.
"""

import math
import random
from itertools import accumulate


def _batch(seed, sizes, lengths, rejected, *, causal=True, window=None, layout="PA_BBND",
           page=4, dim=2, kv=1, group=2, dummy=False, shared=False, gain=1.0):
    """Keep Q and the backing pages fixed, as in the two-pass device-length precision check."""
    rng = random.Random(seed)
    width = 4 if dim == 3 else dim
    capacity = max((n + page - 1) // page for n in lengths)
    if shared:
        assert all(n - q - max(delta[i] for delta in rejected) >= page
                   for i, (q, n) in enumerate(zip(sizes, lengths, strict=True)))
    count = capacity * len(sizes) - int(shared) * (len(sizes) - 1)
    ids = rng.sample(range(count), count)
    slots = iter(ids)
    table = []
    for i in range(len(sizes)):
        row = [ids[0]] if i and shared else []
        table.append(row + [next(slots) for _ in range(capacity - len(row))])

    def vector():
        return [rng.randrange(-6, 7) / 2 for _ in range(dim)]

    def cache():
        blocks = []
        for _ in ids:
            rows = [[vector() + [0] * (width - dim) for _ in range(kv)] for _ in range(page)]
            if layout == "PA_BNBD":
                rows = [list(head) for head in zip(*rows, strict=True)]
            blocks.append(rows)
        return blocks

    query = [[vector() for _ in range(kv * group)] for _ in range(sum(sizes) + int(dummy))]
    offsets = list(accumulate(sizes, initial=0))
    if dummy:
        table.append([0] * capacity)
        offsets.append(rng.choice([-1, offsets[-1]]))
    calls = []
    for delta in rejected:
        exact = [n - k for n, k in zip(lengths, delta, strict=True)]
        assert all(n >= q for n, q in zip(exact, sizes, strict=True))
        tail = [0] if dummy else []
        calls.append(dict(seq_lens_cpu=list(lengths) + tail, seq_lens_gpu=exact + tail,
                          query_start_loc_gpu=offsets.copy()))
    return dict(layout_kv=layout, causal=causal, sliding_window=window, softmax_scale=gain / math.sqrt(dim),
                query=query, key_cache=cache(), value_cache=cache(), block_table=table, calls=calls)


def _trace(seed):
    rng = random.Random(seed)
    page = rng.choice((2, 4, 8))
    shared = rng.choice((False, True))
    sizes = sorted(rng.choices([1, 2, 3, 4], k=rng.randint(2, 3)))
    context = [rng.randint(0, page + 1) + (page if shared else 0) for _ in sizes]
    spare = [rng.randrange(4) for _ in sizes]
    lengths = [q + prefix + extra for q, prefix, extra in zip(sizes, context, spare, strict=True)]
    delta = [[0] * len(sizes), spare]
    kv = rng.randint(1, 2)
    return _batch(
        seed, sizes, lengths, delta, page=page, shared=shared, dummy=rng.choice((False, True)),
        causal=rng.choice((False, True)), window=rng.choice((None, 1, 2, 3, 5)),
        layout=rng.choice(("PA_BBND", "PA_BNBD")), dim=rng.choice((2, 3, 4)),
        kv=kv, group=rng.choice((1, 2)), gain=rng.choice((1.0, 1.0, 0.625)),
    )


def cases():
    """Each boundary has a deterministic control even if no random draw covers it."""
    return [
        _batch(41, [4], [4], [[0]]),
        _batch(42, [1, 3], [9, 12], [[0, 0], [1, 3]], shared=True),
        _batch(43, [1, 2], [7, 9], [[2, 1], [0, 2]], dim=3, dummy=True),
        _batch(44, [1, 4], [1, 8], [[0, 0]], window=1, causal=False),
        _batch(45, [2, 3, 4], [6, 8, 9], [[0, 0, 0]], window=2, kv=2, causal=False, layout="PA_BNBD"),
        _batch(46, [1, 3], [7, 9], [[0, 0], [1, 2]], window=3, kv=2, shared=True, layout="PA_BNBD"),
        _batch(47, [3, 3], [7, 7], [[0, 0]], shared=True, gain=0.5),
        _batch(48, [2, 4], [8, 9], [[2, 1]], window=4, dim=3, layout="PA_BNBD", shared=True),
        _batch(49, [1, 1], [10, 8], [[0, 0], [2, 0]], kv=2, group=1, dummy=True, shared=True),
        _batch(50, [4], [11], [[3], [1]], window=None, causal=False, dummy=True),
        _batch(51, [1, 2, 3], [5, 6, 7], [[0, 0, 0]], page=2, kv=2, group=1, dim=4, shared=True),
        _batch(52, [2, 3], [9, 12], [[2, 1], [3, 1]], window=3, dim=3, shared=True, causal=False),
    ]


def _dense(batch, call):
    """Materialize logical rows, then evaluate the complete masked dot product."""
    query = batch["query"]
    active = [max(0, min(x, len(query))) for x in call["query_start_loc_gpu"]]
    edges = list(accumulate(active, max))
    window = batch["sliding_window"]
    result = []
    for i, (first, end) in enumerate(zip(edges, edges[1:])):
        if first == end:
            continue
        length = call["seq_lens_gpu"][i]

        def unpack(tensor):
            dense = []
            for page in batch["block_table"][i]:
                block = tensor[page]
                dense.extend(block if batch["layout_kv"] == "PA_BBND" else zip(*block, strict=True))
            return dense[:length]

        keys = unpack(batch["key_cache"])
        values = unpack(batch["value_cache"])
        for t in range(first, end):
            group = len(query[t]) // len(keys[0])
            row = []
            for h, q in enumerate(query[t]):
                logits, selected = [], []
                for pos, key in enumerate(keys):
                    delta = pos - (length - end + t)
                    if (batch["causal"] and delta > 0) or (window is not None and abs(delta) >= window):
                        continue
                    logits.append(batch["softmax_scale"] * math.fsum(a * b for a, b in zip(q, key[h // group])))
                    selected.append(values[pos][h // group])
                peak = max(logits)
                weights = [math.exp(x - peak) for x in logits]
                denom = math.fsum(weights)
                row.append([math.fsum(w * val[j] for w, val in zip(weights, selected)) / denom for j in range(len(q))])
            result.append(row)
    return result


def verify(batch, prediction):
    def close(actual, expected):
        if type(expected) is list:
            return (type(actual) is list and len(actual) == len(expected)
                    and all(close(a, b) for a, b in zip(actual, expected)))
        if type(actual) not in (int, float):
            return False
        try:
            return math.isclose(actual, expected, rel_tol=0.0, abs_tol=1e-5)
        except OverflowError:
            return False

    return close(prediction, [_dense(batch, call) for call in batch["calls"]])
