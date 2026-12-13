"""Interpret the GM and UB intervals actually touched by one raw ND descriptor."""

from random import Random


def _desc(api, size, src, dst):
    return dict(api=api, blockLen=size, srcStride=src, dstStride=dst)


def _trace(seed):
    rng = Random(seed)
    count = rng.choice((1, 2, 3, 4, 7, 12, 16))
    atom = rng.choice((1, 2, 4))
    full = rng.choice((False, True))
    width = 32 * rng.randint(1, 4) if full else rng.choice((3, 7, 15, 17, 19, 31, 33, 57)) * atom
    p = rng.choice((0, 1, 2, 4, 6))
    gaps = [rng.randint(0, 4) * rng.choice((atom, 32)) for _ in range(2)]
    if full:
        gaps[rng.randrange(2)] = 32 * rng.randrange(6)
    if rng.randrange(6) == 0:
        gaps[1] = gaps[0]
    step = (p + (width + 31) // 32) * 32
    a, b = gaps
    records = [
        _desc("DataCopyPad", width, a, p),
        _desc("DataCopyPad", width, p, b),
        _desc("DataCopyPad", width, a, p + 1),
        _desc("DataCopyPad", width, p, b + atom),
        _desc("DataCopyPad", width + atom, a, p),
        _desc("DataCopyPad", width, width + a, step),
        _desc("DataCopyPad", width, step, width + b),
        _desc("DataCopy", (width + 31) // 32, a // 32, p),
        _desc("DataCopy", (width + 31) // 32, p, b // 32),
        _desc("DataCopy", width, a, b),
    ]
    if rng.random() < 0.30:
        records.append(dict(rng.choice(records)))
    if rng.random() < 0.20:
        records = [r for r in records if r["blockLen"] not in {width, width // 32}]
        records.append(_desc("DataCopyPad", width + 1, a, p))
    rng.shuffle(records)
    return dict(
        rows=count,
        cols=width // atom,
        element_bytes=atom,
        x_pitch=width + a,
        y_pitch=width + b,
        ub_pitch=step,
        records=records,
    )


def cases():
    # These cover a one-row transfer, identical pitches, both legal forms, and guarded tails.
    fixed = [
        dict(
            rows=1,
            cols=16,
            element_bytes=2,
            x_pitch=34,
            y_pitch=48,
            ub_pitch=64,
            records=[
                _desc("DataCopy", 1, 17, 0),
                _desc("DataCopyPad", 32, 0, 3),
                _desc("DataCopyPad", 16, 0, 0),
            ],
        ),
        dict(
            rows=4,
            cols=32,
            element_bytes=2,
            x_pitch=96,
            y_pitch=160,
            ub_pitch=128,
            records=[
                _desc("DataCopy", 2, 1, 2),
                _desc("DataCopy", 2, 2, 3),
                _desc("DataCopyPad", 64, 32, 2),
                _desc("DataCopyPad", 64, 2, 96),
            ],
        ),
        dict(
            rows=9,
            cols=21,
            element_bytes=2,
            x_pitch=62,
            y_pitch=48,
            ub_pitch=128,
            records=[
                _desc("DataCopyPad", 42, 20, 2),
                _desc("DataCopyPad", 42, 2, 6),
                _desc("DataCopyPad", 42, 20, 2),
                _desc("DataCopy", 2, 0, 2),
            ],
        ),
        dict(
            rows=3,
            cols=7,
            element_bytes=1,
            x_pitch=7,
            y_pitch=7,
            ub_pitch=32,
            records=[_desc("DataCopyPad", 7, 0, 0), _desc("DataCopy", 1, 0, 0)],
        ),
        dict(
            rows=2,
            cols=9,
            element_bytes=4,
            x_pitch=40,
            y_pitch=44,
            ub_pitch=64,
            records=[_desc("DataCopyPad", 36, 1, 1), _desc("DataCopy", 1, 0, 0)],
        ),
    ]
    return fixed + [_trace(s) for s in (157, 420, 903, 4219, 8104, 9134)]


def _safe(p, raw, load):
    if not isinstance(raw, dict):
        return False
    fields = tuple(raw.get(k) for k in ("blockLen", "srcStride", "dstStride"))
    if any(type(v) is not int or not 0 <= v <= 65535 for v in fields):
        return False
    length, source_gap, target_gap = fields
    if raw.get("api") == "DataCopy":
        byte_count = length * 32
        read_gap, write_gap = source_gap * 32, target_gap * 32
    elif raw.get("api") == "DataCopyPad":
        byte_count = length
        read_gap = source_gap if load else 32 * source_gap
        write_gap = 32 * target_gap if load else target_gap
    else:
        return False
    useful = p["cols"] * p["element_bytes"]
    gm_step = p["x_pitch"] if load else p["y_pitch"]
    src_step, dst_step = (gm_step, p["ub_pitch"]) if load else (p["ub_pitch"], gm_step)
    src = dst = 0
    for row in range(p["rows"]):
        if range(src, src + byte_count) != range(row * src_step, row * src_step + useful):
            return False
        if range(dst, dst + byte_count) != range(row * dst_step, row * dst_step + useful):
            return False
        src += read_gap + byte_count
        dst += write_gap + byte_count
        if load:
            dst += -dst % 32
        else:
            src += -src % 32
    return True


def verify(payload, prediction):
    if not isinstance(prediction, dict):
        return False
    for key in ("load", "store"):
        load = key == "load"
        if not _safe(payload, prediction.get(key), load):
            return False
        actual = prediction.get(key + "_ok")
        if not isinstance(actual, list) or any(type(i) is not int for i in actual):
            return False
        valid = [i for i, item in enumerate(payload["records"]) if _safe(payload, item, load)]
        if sorted(actual) != valid:
            return False
    return True
