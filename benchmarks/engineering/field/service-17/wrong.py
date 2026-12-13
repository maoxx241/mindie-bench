"""Treat all pitches as explicit byte gaps in both address spaces."""


def solve(p):
    n = p["cols"] * p["element_bytes"]

    def copy(a, b):
        return dict(api="DataCopyPad", blockLen=n, srcStride=a - n, dstStride=b - n)

    load = copy(p["x_pitch"], p["ub_pitch"])
    store = copy(p["ub_pitch"], p["y_pitch"])
    return dict(
        load=load,
        store=store,
        load_ok=[i for i, row in enumerate(p["records"]) if row == load],
        store_ok=[i for i, row in enumerate(p["records"]) if row == store],
    )
