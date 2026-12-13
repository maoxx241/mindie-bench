"""A correct extended path which drops valid historical aligned copies."""


def solve(p):
    n = p["element_bytes"] * p["cols"]
    ub = (p["ub_pitch"] - n) // 32
    result = {}
    for d, s, t in (("load", p["x_pitch"] - n, ub), ("store", ub, p["y_pitch"] - n)):
        result[d] = dict(api="DataCopyPad", blockLen=n, srcStride=s, dstStride=t)
        result[d + "_ok"] = [
            i
            for i, rec in enumerate(p["records"])
            if rec["api"] == "DataCopyPad"
            and rec["blockLen"] == n
            and (p["rows"] == 1 or rec == result[d])
        ]
    return result
