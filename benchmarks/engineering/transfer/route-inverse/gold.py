from collections import defaultdict


def _nearest(numerator, divisor):
    q, r = divmod(numerator, divisor)
    return q + int(2 * r > divisor or (2 * r == divisor and q % 2))


def solve(payload):
    p = payload
    packets = []
    dropped = set()
    totals = [[[0] * p["width"] for _ in range(src["count"])] for src in p["sources"]]
    for device in p["receivers"]:
        tables = defaultdict(list)
        reply = []
        for channel in device["inbox"]:
            source = channel["source"]
            vectors = []
            for index in channel["ids"][:channel["count"]]:
                buf = [0] * p["width"]
                vectors.append(buf)
                token = p["sources"][source]["tokens"][index]
                for slot, (expert, gate) in enumerate(token["routes"]):
                    if expert in device["experts"]:
                        key = (source, index, slot)
                        tables[expert].append((key, buf, gate))
                        dropped.add(key)
            reply.append(vectors)
        cursor, previous = 0, 0
        for expert, end in zip(device["experts"], device["ends"]):
            count = end - previous
            for row in device["rows"][cursor:cursor + count]:
                key, vector, gate = tables[expert][row["ordinal"]]
                dropped.remove(key)
                for j, v in enumerate(row["value"]):
                    vector[j] += gate * v
            previous = end
            cursor += -(-count // p["tile"]) * p["tile"]
        for lane, data in zip(device["inbox"], reply):
            for tok, values in zip(lane["ids"], data):
                target = totals[lane["source"]][tok]
                for j, value in enumerate(values):
                    target[j] += value
        packets.append(reply)

    for source, vectors in zip(p["sources"], totals):
        for token, destination in zip(source["tokens"], vectors):
            for i, residual in enumerate(token["base"]):
                result = _nearest(destination[i], p["norm"]) + residual
                destination[i] = max(-128, min(127, result))
    return {"returns": packets, "combined": totals, "dropped": [list(key) for key in sorted(dropped)]}
