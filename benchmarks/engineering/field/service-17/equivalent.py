"""Always emit an extended descriptor, and validate by computing successive byte positions."""


def solve(p):
    n = p["cols"] * p["element_bytes"]
    gap = (p["ub_pitch"] - n) // 32
    answer = {}
    for read in (True, False):
        key = "load" if read else "store"
        g = p["x_pitch" if read else "y_pitch"]
        strides = [g - n, gap] if read else [gap, g - n]
        if p["rows"] == 1:
            strides = [0, 0]
        answer[key] = dict(api="DataCopyPad", blockLen=n, srcStride=strides[0], dstStride=strides[1])
        accepted = []
        for k, item in enumerate(p["records"]):
            scale = 1 if item["api"] == "DataCopyPad" else 32
            if n != item["blockLen"] * scale:
                continue
            gm, local = item["srcStride"], item["dstStride"]
            if not read:
                gm, local = local, gm
            if p["rows"] == 1 or (g == n + gm * scale and (p["ub_pitch"] - n) // 32 == local):
                accepted.insert(0, k)
        answer[key + "_ok"] = accepted
    return answer
