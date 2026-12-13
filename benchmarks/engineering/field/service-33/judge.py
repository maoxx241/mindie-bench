"""Check the published IDs and the next two recurrent reads against greedy execution.

Only the packed sampler event is visible to solve(). The trusted serial model
steps through consumed input tokens and does not read the submitted offsets.
"""
from __future__ import annotations

import random


def _trace(seed: int) -> dict:
    rng = random.Random(seed)
    branch = seed % 9
    count = 1 if branch == 0 else rng.randint(2, 5)
    width = 0 if branch == 0 else rng.randint(2, 5)
    names = rng.sample(range(100, 999), count + 2)
    ptr = [0]
    inputs = []
    requests = []
    sampled = {}
    conv, ssm = [], []
    indices = iter(rng.sample(range(1000, 9999), 2 * (count + 2) * (width + 1)))
    for i, rid in enumerate(names):
        name = f"r{rid}"
        kind = (branch + i) % 7
        prompt = kind in (4, 5)
        inert = i >= count or branch == 8
        proposals = 0 if not width else rng.randint(1, width)
        if inert:
            depth, published = (1 if branch == 8 and i == 0 else 0), []
        elif prompt:
            depth = rng.randint(1, 10)
            published = [rng.randrange(251)] if kind == 4 else []
        else:
            depth = proposals + 1
            accepted = (0, proposals, proposals // 2, rng.randint(0, proposals))[kind % 4]
            published = [rng.randrange(251) for _ in range(1 + accepted)]
            if kind == 2:
                published[-1] = 0
        row = [rng.randrange(251) for _ in range(depth)]
        if not inert and not prompt:
            row[1:len(published)] = published[:-1]
            if len(published) < depth:
                row[len(published)] = (published[-1] + 1) % 251
        inputs.extend(row)
        ptr.append(len(inputs))
        sampled[name] = published + [-1] * (width + 1 - len(published))
        requests.append(dict(id=name, num_computed=rng.choice([0, 15, 31, 63, 127, 8191, 32765]), prompt=prompt))
        conv.append([next(indices) for _ in range(width + 1)])
        ssm.append([next(indices) for _ in range(width + 1)])
    order = list(sampled)
    if branch not in (0, 1):
        rng.shuffle(order)
    actual = 0 if branch == 8 else len(inputs)
    inputs.extend([rng.randrange(251) for _ in range((-len(inputs)) % 8)])
    return dict(
        num_actual_tokens=actual, requests=requests, query_start_loc=ptr, input_ids=inputs,
        conv_idx=conv, ssm_idx=ssm, sample_order=order, sampled_token_ids=[sampled[n] for n in order],
    )


def cases():
    return [_trace(n) for n in (81, 10, 110, 129, 148, 203, 258, 358, 386, 503, 963, 1073)]


def _advance(conv, ssm, token):
    new_conv = (17 * conv + token + 1) % 65521
    return new_conv, (37 * ssm + 13 * new_conv) % 65519


def _materialize(event):
    """Construct the two banks by executing *all* verified inputs, including rejected ones."""
    banks = {"conv": {}, "ssm": {}}
    ptr = event["query_start_loc"]
    for i, req in enumerate(event["requests"]):
        local = event["input_ids"][ptr[i]:ptr[i + 1]]
        c, h = req["num_computed"] + 3, int(req["id"][1:])
        traces = []
        for token in local:
            c, h = _advance(c, h, token)
            traces.append((c, h))
        if req["prompt"]:
            traces = traces[-1:]
        for j, (cv, ss) in enumerate(zip(event["conv_idx"][i], event["ssm_idx"][i], strict=True)):
            state = traces[j] if j < len(traces) else (-cv, -ss)
            banks["conv"][str(cv)], banks["ssm"][str(ss)] = state
    return banks


def _serial(event):
    ptr = event["query_start_loc"]
    results = {}
    for i, req in enumerate(event["requests"]):
        if ptr[i] >= event["num_actual_tokens"] or ptr[i] == ptr[i + 1]:
            continue
        name = req["id"]
        row = event["sampled_token_ids"][event["sample_order"].index(name)]
        emitted = row[:row.index(-1)] if -1 in row else row[:]
        seq = event["input_ids"][ptr[i]:ptr[i + 1]]
        c, h = req["num_computed"] + 3, int(name[1:])
        # Feed the pending token then the actual greedy stream back one token at
        # a time. The last sample is still pending when this iteration closes.
        consumed = seq if req["prompt"] else [seq[0], *emitted[:-1]]
        for token in consumed:
            c, h = _advance(c, h, token)
        cursor = req["num_computed"] + len(consumed)
        shift = [*seq[1:], *emitted] if req["prompt"] and emitted else []
        results[name] = (emitted, cursor, shift, c, h)
    return results


def exhibit(label, event):
    serial = {}
    for name, (tokens, length, draft, c, h) in _serial(event).items():
        serial[name] = dict(
            published=tokens, next_id=(19 * c + 31 * h + 7 * length + (tokens or [0])[-1]) % 251,
            draft_input=draft,
        )
    return dict(label=label, event=event, snapshots=_materialize(event), serial=serial)


def verify(event, result):
    if type(result) is not dict or result.get("collective") != "participate":
        return False
    updates = result.get("updates")
    expected = _serial(event)
    if type(updates) is not list or len(updates) != len(expected):
        return False
    banks = _materialize(event)
    for update in updates:
        if type(update) is not dict:
            return False
        name = update.get("request_id")
        if type(name) is not str or name not in expected:
            return False
        tokens, length, draft, conv, ssm = expected.pop(name)
        for key, values in (("tokens", tokens), ("draft_prefill", draft)):
            if update.get(key) != values or any(type(t) is not int for t in update[key]):
                return False
        if type(update.get("cache_length")) is not int or update["cache_length"] != length:
            return False
        index = next(i for i, req in enumerate(event["requests"]) if req["id"] == name)
        for bank, value in (("conv", conv), ("ssm", ssm)):
            src = update.get(bank + "_read")
            if type(src) is not int or src not in event[bank + "_idx"][index]:
                return False
            if banks[bank].get(str(src)) != value:
                return False
    return not expected
