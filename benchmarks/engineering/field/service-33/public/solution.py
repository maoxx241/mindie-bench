"""Post-sampling hook of the A3 hybrid runner."""


def solve(event):
    changes = []
    ptr = event["query_start_loc"]
    for i, req in enumerate(event["requests"]):
        start, end = ptr[i:i + 2]
        if start == end:
            continue
        sampled = [t for t in event["sampled_token_ids"][i] if t >= 0]
        changes.append({
            "request_id": req["id"],
            "cache_length": req["num_computed"] + end - start,
            "conv_read": event["conv_idx"][i][-1],
            "ssm_read": event["ssm_idx"][i][-1],
            "tokens": sampled,
            "draft_prefill": event["input_ids"][start + 1:end] + sampled if req["prompt"] else [],
        })
    return {"collective": "participate", "updates": changes}
