from collections import defaultdict


def solve(payload):
    p, d, heads = payload["p_tp"], payload["d_tp"], payload["heads"]
    a, b = payload["p_page"], payload["d_page"]
    versions, jobs, results = {}, {}, []

    def pages(remaining):
        return {(row[4], row[5]) for rows in remaining.values() for row in rows}

    for event in payload["events"]:
        key, generation = event["id"], event["generation"]
        job = jobs.get(key, {})
        owned = pages(job)
        writes = []
        if event["op"] == "open" and generation > versions.get(key, 0):
            versions[key] = generation
            job = defaultdict(list)
            limit = event["tokens"]
            for rank, table in enumerate(event["src"]):
                owned.update((rank, page) for page in table[:(limit + a - 1) // a])
            for target in range(d):
                for slot in range(max(1, heads // d)):
                    head = target * heads // d + slot
                    multiplicity = max(1, p // heads)
                    source = head * p // heads + (event["rotation"] + target % max(1, d // heads)) % multiplicity
                    local = head % max(1, heads // p)
                    token = event["cached"]
                    while token < limit:
                        end = min(limit, (token // a + 1) * a, (token // b + 1) * b)
                        row = [target, event["dst"][target][token // b], token % b, slot,
                               source, event["src"][source][token // a], token % a, local, end - token]
                        writes.append(row)
                        job[target].append(row)
                        token = end
        elif generation == versions.get(key):
            if event["op"] == "ack":
                job.pop(event["rank"], None)
            elif event["op"] in {"cancel", "timeout"}:
                job.clear()
        jobs[key] = job
        pending = [[name, versions[name], sorted(j)] for name, j in sorted(jobs.items()) if j]
        results.append(dict(copies=writes, pending=pending,
                            released=[list(pair) for pair in sorted(owned - pages(job))]))
    return dict(frames=results)
