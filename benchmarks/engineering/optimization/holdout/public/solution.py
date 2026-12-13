def solve(payload):
    baseline, candidate = payload["versions"]
    samples = {baseline: [], candidate: []}
    for event in payload["events"]:
        if event["state"] == "ok" and event["version"] in samples:
            samples[event["version"]].append(event["times_us"][0])
    a, b = samples[baseline], samples[candidate]
    result = dict(decision="blocked", failed=[], invalid=[], retried=[], metrics=None)
    if a and b:
        factor = sum(a) / len(a) / (sum(b) / len(b))
        result["decision"] = "adopt" if factor > 1 else "keep"
        result["metrics"] = {"pooled": [int(factor * 10000), 10000]}
    return result
