from fractions import Fraction


def solve(payload):
    p = payload
    returned, dropped = [], []
    results = [[[0] * p["width"] for _ in range(s["count"])] for s in p["sources"]]
    for card in p["receivers"]:
        channel_outputs = []
        offset = 0
        for channel in card["inbox"]:
            s = channel["source"]
            vectors = []
            for idx in channel["ids"][:channel["count"]]:
                token = p["sources"][s]["tokens"][idx]
                vector = [0] * p["width"]
                for k, (e, w) in enumerate(token["routes"]):
                    if e not in card["experts"]:
                        continue
                    if offset < len(card["rows"]):
                        values = card["rows"][offset]["value"]
                        vector = [x + w * v for x, v in zip(vector, values)]
                    else:
                        dropped.append([s, idx, k])
                    offset += 1
                vectors.append(vector)
                results[s][idx] = [x + y for x, y in zip(results[s][idx], vector)]
            channel_outputs.append(vectors)
        returned.append(channel_outputs)
    for source, rows in zip(p["sources"], results):
        for tok, row in zip(source["tokens"], rows):
            for i, total in enumerate(row):
                row[i] = min(127, max(-128, tok["base"][i] + round(Fraction(total, p["norm"]))))
    return dict(returns=returned, combined=results, dropped=sorted(dropped))
