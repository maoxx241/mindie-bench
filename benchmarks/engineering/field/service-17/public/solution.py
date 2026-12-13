"""Lower a rectangular tile to two Ascend C transfers."""


def solve(payload):
    width = payload["cols"] * payload["element_bytes"]

    def copy(src_pitch, dst_pitch):
        return {
            "api": "DataCopyPad",
            "blockLen": width,
            "srcStride": src_pitch - width,
            "dstStride": dst_pitch - width,
        }

    load = copy(payload["x_pitch"], payload["ub_pitch"])
    store = copy(payload["ub_pitch"], payload["y_pitch"])
    bank = payload["records"]
    return {
        "load": load,
        "store": store,
        "load_ok": [i for i, entry in enumerate(bank) if entry == load],
        "store_ok": [i for i, entry in enumerate(bank) if entry == store],
    }
