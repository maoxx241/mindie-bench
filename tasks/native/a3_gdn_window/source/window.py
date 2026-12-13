"""Plan blocked GDN launches from the scheduler's packed verification batch."""

import json
import sys


def schedule(batch):
    previous = batch["previous"]
    offsets = batch["query_offsets"]
    lengths = [end - start for start, end in zip(offsets, offsets[1:])]
    slots = [block for row in batch["block_table"] for block in row]
    result = []
    for start in range(0, max(lengths), 8):
        wave = []
        for row, length in enumerate(lengths):
            if start >= length:
                continue
            request = batch["request_ids"][row]
            accepted = min(batch["accepted"][row], length)
            token = offsets[row] + start
            state = slots[token - 1] if start else previous[request][accepted - 1]
            dest = slots[token : token + min(8, length - start)]
            wave.append([token, state, dest])
        result.append(wave)
    return result


if __name__ == "__main__":
    print(json.dumps([schedule(batch) for batch in json.load(sys.stdin)]))
