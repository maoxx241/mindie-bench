"""Derive canonical descriptors by solving the stride equations from byte pitches."""


def solve(p):
    width = p["cols"] * p["element_bytes"]
    ub = p["ub_pitch"] // 32 - (width + 31) // 32
    out = {}
    for key, pitch in (("load", p["x_pitch"]), ("store", p["y_pitch"])):
        choices = {}
        for api, unit in (("DataCopy", 32), ("DataCopyPad", 1)):
            if width % unit or (p["rows"] > 1 and (pitch - width) % unit):
                continue
            gm = (pitch - width) // unit
            a, b = (gm, ub) if key == "load" else (ub, gm)
            choices[api] = dict(api=api, blockLen=width // unit, srcStride=a, dstStride=b)
        out[key] = next(iter(choices.values()))
        out[key + "_ok"] = []
        for i, rec in enumerate(p["records"]):
            expected = choices.get(rec["api"])
            if expected and rec["blockLen"] == expected["blockLen"]:
                if p["rows"] == 1 or rec == expected:
                    out[key + "_ok"].append(i)
    return out
