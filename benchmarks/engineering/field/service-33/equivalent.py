"""Walk sampler output in its original order. Resolve addresses via input identity."""


def solve(event):
    commit = {"collective": "participate", "updates": []}
    lookup = {r["id"]: n for n, r in enumerate(event["requests"])}
    bounds = event["query_start_loc"]
    for name, buffer in zip(event["sample_order"], event["sampled_token_ids"], strict=True):
        i = lookup[name]
        a, b = bounds[i:i + 2]
        if a == b or a >= event["num_actual_tokens"]:
            continue
        sample = buffer[:buffer.index(-1)] if -1 in buffer else buffer
        req = event["requests"][i]
        delta = len(sample)
        source = delta - 1
        inputs = []
        if req["prompt"]:
            delta = b - a
            source = 0
            if sample:
                inputs = (event["input_ids"][a:b] + sample)[1:]
        commit["updates"].append(dict(
            request_id=name, cache_length=req["num_computed"] + delta, tokens=sample,
            conv_read=event["conv_idx"][i][source], ssm_read=event["ssm_idx"][i][source],
            draft_prefill=inputs,
        ))
    return commit
