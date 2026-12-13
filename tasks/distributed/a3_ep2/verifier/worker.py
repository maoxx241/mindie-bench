"""Trusted two-rank collective execution and independent CPU arithmetic."""

import hashlib
import json
import os
import sys
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch_npu


def expert_matrix(expert):
    return torch.eye(32).roll(1 + 3 * expert, dims=1) * (expert + 1)


def digest(tensor):
    # A zero-token rank still sends a complete padded segment. Record the actual payload.
    raw = tensor.cpu().contiguous().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def run_step(item, plan, expected, device):
    rank, step, width = item["rank"], item["step"], item["width"]
    routes = item["routes"]
    count = len(routes) // 2
    generator = torch.Generator().manual_seed(801 + 59 * rank + step)
    x = torch.randint(-7, 8, (count, 32), generator=generator).float()
    weights = [[0.25, 0.75] if (i + step) % 2 == 0 else [0.75, 0.25] for i in range(count)]
    reference = torch.zeros_like(x)
    for i, expert in enumerate(routes):
        if expected["restore"][i] >= 0:
            reference[i // 2] += weights[i // 2][i % 2] * (x[i // 2] @ expert_matrix(expert))
    features = torch.cat([x, torch.zeros(1, 32)]).to(device=device, dtype=torch.bfloat16)
    index = torch.tensor([i // 2 if i >= 0 else count for i in plan["pack"]], dtype=torch.int32, device=device)
    sent = features.index_select(0, index)
    received = torch.empty_like(sent)
    dist.all_to_all_single(received, sent)
    output = torch.zeros_like(received)
    offset = 0
    experts = []
    for expert, owner in enumerate(item["owners"]):
        if owner != rank:
            continue
        size = item["capacity"][expert]
        matrix = expert_matrix(expert).to(device=device, dtype=torch.bfloat16)
        for base in (0, width):
            sl = slice(base + offset, base + offset + size)
            output[sl] = received[sl] @ matrix
        experts.append(expert)
        offset += size
    returned = torch.empty_like(output)
    dist.all_to_all_single(returned, output)
    torch.npu.synchronize()
    if count:
        padded = torch.cat([returned.float(), torch.zeros(1, 32, device=device)])
        slots = torch.tensor([i if i >= 0 else 2 * width for i in plan["restore"]], dtype=torch.int32, device=device)
        gates = torch.tensor(weights, dtype=torch.float32, device=device).unsqueeze(-1)
        actual = (padded.index_select(0, slots).reshape(count, 2, 32) * gates).sum(1).cpu()
    else:
        actual = torch.zeros_like(x)
    remote = slice((1-rank) * width, (2-rank) * width)
    return dict(step=step, tokens=count, experts=experts, collectives=2, routes_match=plan == expected,
                output_match=torch.equal(reference, actual), wire_rows=2 * width,
                dispatch_tx=digest(sent[remote]), dispatch_rx=digest(received[remote]),
                combine_tx=digest(output[remote]), combine_rx=digest(returned[remote]),
                max_abs_error=float((actual-reference).abs().max()) if count else 0.0)


def main():
    config = Path(sys.argv[1])
    data = json.loads(config.read_text(encoding="utf-8"))
    rank = data["rank"]
    phy = int(os.environ["ASCEND_RT_VISIBLE_DEVICES"].split(",")[rank])
    torch.npu.set_device(rank)
    device = torch.device(f"npu:{rank}")
    dist.init_process_group("hccl", timeout=timedelta(seconds=45))
    try:
        steps = [run_step(item, plan, expected, device)
                 for item, plan, expected in zip(data["requests"], data["plans"], data["expected"], strict=True)]
        torch.npu.synchronize()
        result = dict(rank=dist.get_rank(), world_size=dist.get_world_size(), backend=dist.get_backend(),
                      device=torch.npu.current_device(), phy=phy, sku=torch_npu.npu.get_device_name(rank),
                      steps=steps)
    finally:
        dist.destroy_process_group()
    config.with_suffix(".out").write_text(json.dumps(result, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
