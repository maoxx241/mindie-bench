from fractions import Fraction


def solve(payload):
    p = payload
    returned, missed = [], []
    result = [[tok["base"][:] for tok in src["tokens"][:src["count"]]] for src in p["sources"]]
    for card in p["receivers"]:
        position, previous, selected = 0, 0, {}
        for expert, cumulative in zip(card["experts"], card["ends"]):
            count = cumulative - previous
            selected[expert] = {row["ordinal"]: row["value"] for row in card["rows"][position:position + count]}
            position += count + (-count % p["tile"])
            previous = cumulative
        seen = dict.fromkeys(card["experts"], 0)
        reply = []
        for channel in card["inbox"]:
            s = channel["source"]
            vectors = []
            for index in channel["ids"][:channel["count"]]:
                vector = [0] * p["width"]
                for slot, (expert, weight) in enumerate(p["sources"][s]["tokens"][index]["routes"]):
                    if expert not in selected:
                        continue
                    row = selected[expert].get(seen[expert])
                    seen[expert] += 1
                    if row is None:
                        missed.append([s, index, slot])
                    else:
                        vector = [x + weight * y for x, y in zip(vector, row)]
                vectors.append(vector)
                for j, total in enumerate(vector):
                    result[s][index][j] += round(Fraction(total, p["norm"]))
            reply.append(vectors)
        returned.append(reply)
    for rows in result:
        for vector in rows:
            vector[:] = [max(-128, min(127, v)) for v in vector]
    return dict(returns=returned, combined=result, dropped=sorted(missed))
