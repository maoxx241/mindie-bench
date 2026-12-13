"""Reconcile each sampler row against its originating packed request."""


def solve(event):
    updates = []
    if event["num_actual_tokens"]:
        ptr = event["query_start_loc"]
        samples = dict(zip(event["sample_order"], event["sampled_token_ids"], strict=True))
        for row, req in enumerate(event["requests"]):
            lo, hi = ptr[row:row + 2]
            if hi <= lo or lo >= event["num_actual_tokens"]:
                continue
            ids = [t for t in samples[req["id"]] if t >= 0]
            prefill = req["prompt"]
            count = hi - lo if prefill else len(ids)
            checkpoint = 0 if prefill else count - 1
            changes = {
                "request_id": req["id"], "tokens": ids,
                "cache_length": req["num_computed"] + count,
                "conv_read": event["conv_idx"][row][checkpoint],
                "ssm_read": event["ssm_idx"][row][checkpoint],
                "draft_prefill": event["input_ids"][lo + 1:hi] + ids if prefill and ids else [],
            }
            updates.append(changes)
    return {"collective": "participate", "updates": updates}
