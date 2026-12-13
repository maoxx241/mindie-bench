"""External A3 judge. The scheduler controls bounded integer metadata only."""

from __future__ import annotations

import hashlib
import itertools
import json
import os
import random
import subprocess
import sys
from pathlib import Path

BLOCKS = 160


def batches(seed: int = 51884) -> list[dict]:
    rng = random.Random(seed)
    # PAD slots deliberately contain in-range IDs. A flat slice remains structurally legal.
    layouts = [
        ([1] * 30 + [0, 0], 1),
        ([5, 0, 3, 8, 0], 8),
        ([17, 3, 9, 1, 0], 18),
        ([1, 16, 0, 2, 13], 18),
        ([0, 0, 0, 0, 0], 18),
        ([7, 1, 9, 8, 8], 10),
        ([8, 8, 8, 8, 8], 8),
    ]
    result = []
    previous = {str(i): [i + 1] for i in range(32)}
    for step, (lengths, width) in enumerate(layouts):
        names = [str(i) for i in range(len(lengths))]
        rng.shuffle(names)
        if step == 3:
            # Force a previously long accepted prefix into a one-token verify.
            names.sort(key=lambda key: -len(previous[key]))
        accepted = [len(previous[key]) if step in (3, 5) else rng.randint(1, len(previous[key]))
                    for key in names]
        idle = {slot for name, length in zip(names, lengths) if not length for slot in previous[name]}
        available = sorted(set(range(1, BLOCKS - 1)) - idle)
        blocks = rng.sample(available, len(names) * width)
        table = [blocks[i:i + width] for i in range(0, len(blocks), width)]
        result.append(dict(previous=previous, request_ids=names, accepted=accepted, block_table=table,
                           query_offsets=list(itertools.accumulate(lengths, initial=0))))
        previous = {k: row[:n] if n else previous[k] for k, row, n in zip(names, table, lengths)}
    return result


def expected(batch: dict) -> list:
    """Simulate one queue per request, using the previous block before appending a token."""
    result = []
    for row, name in enumerate(batch["request_ids"]):
        first, last = batch["query_offsets"][row:row + 2]
        state = batch["previous"][name][batch["accepted"][row] - 1]
        for token in range(first, last):
            offset = token - first
            index = offset // 8
            if len(result) == index:
                result.append([])
            if offset % 8 == 0:
                result[index].append([token, state, []])
            state = batch["block_table"][row][offset]
            result[index][-1][2].append(state)
    return result


def valid(plan: object, reference: list) -> bool:
    """Validate bounds/shape/aliasing *before* passing any candidate metadata to the NPU."""
    if type(plan) is not list or len(plan) != len(reference):
        return False
    destinations = set()
    for wave, control in zip(plan, reference):
        if type(wave) is not list or len(wave) != len(control):
            return False
        for item, shape in zip(wave, control):
            if type(item) is not list or len(item) != 3:
                return False
            token, initial, slots = item
            if type(token) is not int or token != shape[0]:
                return False
            if type(slots) is not list or len(slots) != len(shape[2]) or not 1 <= len(slots) <= 8:
                return False
            if any(type(i) is not int or not 0 < i < BLOCKS - 1 for i in [initial, *slots]):
                return False
            if len(set(slots)) != len(slots) or destinations.intersection(slots):
                return False
            destinations.update(slots)
    return True


def candidate(root: Path, inputs: list[dict]) -> list:
    source = root / "window.py"
    if source.is_symlink() or not source.is_file():
        raise ValueError("missing scheduler")
    result = subprocess.run(
        [sys.executable, "-I", "-S", "-B", str(source)], input=json.dumps(inputs).encode(),
        cwd=root, env={"PATH": os.environ["PATH"]}, timeout=5, capture_output=True,
    )
    if result.returncode or len(result.stdout) > 65536:
        raise ValueError("scheduler failed")
    plans = json.loads(result.stdout)
    if type(plans) is not list or len(plans) != len(inputs):
        raise ValueError("invalid batch count")
    if not all(valid(plan, expected(batch)) for plan, batch in zip(plans, inputs)):
        raise ValueError("unsafe state indices or invalid launch shape")
    return plans


def cpu_reference(torch, batch, inputs, initial):
    """Independent token-level FP32 delta rule with BF16 cache boundaries."""
    query, key, value, beta, g = (x.float() for x in inputs)
    query = query.repeat_interleave(2, dim=1) * (128 ** -0.5)
    key = key.repeat_interleave(2, dim=1)
    output = torch.zeros_like(value)
    updated = initial.clone()
    for row, name in enumerate(batch["request_ids"]):
        begin, end = batch["query_offsets"][row:row + 2]
        source = batch["previous"][name][batch["accepted"][row] - 1]
        state = initial[source].float()
        for token in range(begin, end):
            col = token - begin
            if col:
                state = state.bfloat16().float()
            state = state * g[token].exp()[:, None, None]
            projected = (state * key[token][:, None, :]).sum(-1)
            delta = (value[token] - projected) * beta[token][:, None]
            state = state + delta.unsqueeze(-1) * key[token][:, None, :]
            output[token] = (state * query[token][:, None, :]).sum(-1)
            updated[batch["block_table"][row][col]] = state
    return output.bfloat16(), updated


class GraphStep:
    """A fixed graph at the service batch size. Its data changes on every replay."""

    def __init__(self, torch, device):
        self.torch = torch
        self.device = device
        self.replays = 0
        self.state = torch.zeros(32, 4, 128, 128, dtype=torch.bfloat16, device=device)
        self.inputs = [torch.zeros(32, *shape, dtype=dtype, device=device) for shape, dtype in (
            ((2, 128), torch.bfloat16), ((2, 128), torch.bfloat16), ((4, 128), torch.bfloat16),
            ((4,), torch.bfloat16), ((4,), torch.float32),
        )]
        for _ in range(3):
            self._compute()
        torch.npu.synchronize()
        self.graph = torch.npu.NPUGraph()
        with torch.npu.graph(self.graph):
            self.output, self.updated = self._compute()
        if self.output.device != device or self.updated.device != device:
            raise RuntimeError("GDN captured on the wrong device")

    def _compute(self):
        torch = self.torch
        query, key, value, beta, g = self.inputs
        # Two query/key heads, four value heads. Compute the two projections
        # with NPU batched matrix multiplications, independent of the CPU loop.
        key = key[:, :, None, :].expand(-1, -1, 2, -1).reshape(-1, 128, 1).float()
        query = query[:, :, None, :].expand(-1, -1, 2, -1).reshape(-1, 128, 1).float()
        h = self.state.float().reshape(-1, 128, 128) * g.reshape(-1, 1, 1).exp()
        projected = torch.bmm(h, key)
        delta = (value.float().reshape(-1, 128, 1) - projected) * beta.float().reshape(-1, 1, 1)
        h = h + torch.bmm(delta, key.transpose(1, 2))
        y = torch.bmm(h, query * (128 ** -0.5))
        return y.reshape(32, 4, 128).bfloat16(), h.reshape(32, 4, 128, 128).bfloat16()

    def replay(self, state, inputs, rows, output):
        torch = self.torch
        indices = torch.tensor(rows, dtype=torch.long, device=self.device)
        tokens, seeds, dest = indices.unbind(1)
        count = len(rows)
        # Read every seed before writing. A previous accepted slot may
        # belong to a different request in this step's block table.
        self.state[:count].copy_(state.index_select(0, seeds))
        for target, source in zip(self.inputs, inputs, strict=True):
            target[:count].copy_(source.index_select(0, tokens))
        self.graph.replay()
        self.replays += 1
        output.index_copy_(0, tokens, self.output[:count])
        state.index_copy_(0, dest, self.updated[:count])


def launch(torch, native, plan, inputs, state):
    output = torch.empty_like(inputs[2])
    for wave in plan:
        for column in range(max(len(dest) for _, _, dest in wave)):
            rows = [(start + column, seed if not column else dest[column - 1], dest[column])
                    for start, seed, dest in wave if column < len(dest)]
            native.replay(state, inputs, rows, output)
    torch.npu.synchronize()
    return output.cpu(), state.cpu()


def run(batches, plans):
    import torch
    import torch_npu  # noqa: F401

    torch.npu.set_device(0)
    device = torch.device("npu:0")
    name = torch_npu.npu.get_device_name(0)
    if not name.startswith(("Ascend910_93", "Ascend910C")) or torch.npu.device_count() != 1:
        raise RuntimeError("expected one assigned A3 Die")
    gen = torch.Generator().manual_seed(551)
    state = (torch.randn(BLOCKS, 4, 128, 128, generator=gen) * 0.0625).bfloat16().to(device)
    control = state.clone()
    native = GraphStep(torch, device)
    records = []
    for step, (batch, plan) in enumerate(zip(batches, plans, strict=True)):
        count = batch["query_offsets"][-1]
        keys = [torch.nn.functional.normalize(torch.randn(count, 2, 128, generator=gen), dim=-1).bfloat16()
                for _ in range(2)]
        cpu = [*keys, torch.randn(count, 4, 128, generator=gen).bfloat16(),
               torch.rand(count, 4, generator=gen).bfloat16(), -torch.rand(count, 4, generator=gen) * 0.2]
        original = control.cpu()
        y, cache = cpu_reference(torch, batch, cpu, original)
        xs = [x.to(device) for x in cpu]
        reference = expected(batch)
        target_y, target_cache = launch(torch, native, reference, xs, control)
        active = {slot for wave in reference for _, _, dest in wave for slot in dest}
        frozen = sorted(set(range(BLOCKS)) - active)
        y_err = (y.float() - target_y.float()).abs().max().item() if count else 0.0
        cache_err = (cache.float() - target_cache.float()).abs().max().item()
        if not (y_err <= 0.00390625 and cache_err <= 0.015625 and torch.equal(
            original[frozen], target_cache[frozen]
        )):
            raise RuntimeError(f"native control failed at {step}: output={y_err}, cache={cache_err}")
        before = state.cpu()
        actual_y, actual_cache = launch(torch, native, plan, xs, state)
        records.append(dict(
            step=step, tokens=count, launches=len(plan), cpu_output_error=y_err, cpu_state_error=cache_err,
            schedule_match=plan == reference,
            output_match=torch.equal(target_y, actual_y), state_match=torch.equal(target_cache, actual_cache),
            guard_match=torch.equal(before[frozen], actual_cache[frozen]),
            output_sha256=hashlib.sha256(actual_y.view(torch.uint8).numpy().tobytes()).hexdigest(),
            state_sha256=hashlib.sha256(actual_cache.view(torch.uint8).numpy().tobytes()).hexdigest(),
        ))
    if native.replays != 2 * sum(max(b-a for a, b in zip(item["query_offsets"], item["query_offsets"][1:]))
                                 for item in batches):
        raise RuntimeError("incomplete ACLGraph replay")
    return {"device": name, "operator": "ACLGraph GDN bmm", "replays": native.replays, "steps": records}


def main() -> int:
    inputs = batches()
    try:
        plans = candidate(Path(os.environ["MINDIE_BENCH_WORKSPACE"]).resolve(strict=True), inputs)
    except (ValueError, subprocess.TimeoutExpired, RecursionError):
        print(json.dumps({"reward": 0.0, "failure_reason": "invalid packed state plan"}))
        return 1
    evidence = run(inputs, plans)
    passed = all(step[field] for step in evidence["steps"]
                 for field in ("schedule_match", "output_match", "state_match", "guard_match"))
    print(json.dumps(evidence, allow_nan=False))
    verdict = {"reward": float(passed)}
    if not passed:
        verdict["failure_reason"] = "packed recurrent outputs, cache or schedule differed"
    print(json.dumps(verdict))
    return 0 if passed else 1


if __name__ == "__main__":
    if sys.argv[1:] == ["--self-test"]:
        control = dict(previous={"x": [7, 8, 9]}, query_offsets=[0, 1], request_ids=["x"],
                       block_table=[[2, 3, 4]], accepted=[3])
        reference = expected(control)
        if reference != [[[0, 9, [2]]]] or valid([[[0, 9, [True]]]], reference):
            raise RuntimeError("invalid packed state control")
        # The sealed probe hashes the exact stdout bytes on every host.
        sys.stdout.buffer.write(b"GDN controls OK\n")
        raise SystemExit(0)
    raise SystemExit(main())
