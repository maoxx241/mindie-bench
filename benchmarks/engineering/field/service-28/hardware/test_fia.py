"""Compare trusted service-28 controls with real BF16 FIA on one reserved A3 die."""

import json
import os
import runpy
import subprocess
from itertools import accumulate
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DIM = 128
ATOL = 0.25  # Half the smallest change in the prefix mean when one token is added or removed.
CONTROLS = ("public/solution", "gold", "equivalent")
pytestmark = [
    pytest.mark.live_npu,
    pytest.mark.skipif(os.environ.get("MINDIE_LIVE_NPU") != "1", reason="requires one reserved A3 device"),
]


def _events():
    traffic = json.loads((ROOT / "public/traffic.json").read_text(encoding="utf-8"))
    for event in traffic:
        if event["id"] in ("gen-041", "gen-044", "gen-052", "gen-058"):
            yield event["id"], event["input"], event["bases"]

    # The input reserves columns outside the visible prefix. Only legal IDs may reach the kernel.
    # The two requests sharing physical page 9 carry the same values on that page.
    for layout in ("TND", "BSND"):
        yield f"reserved-{layout}", dict(
            layout=layout, backend="torch.ops.npu", heads=16, kv_heads=4,
            pool=dict(block_size=16, columns=3, num_blocks=10),
            requests=[dict(q=2, kv=33, blocks=[9, 0, 2]), dict(q=1, kv=16, blocks=[9, -1]),
                      dict(q=4, kv=7, blocks=[1, 21, 0])],
        ), [4, 4, 30]

    # One packed append isolates the mask from the multi-request cumulative-length error.
    yield "packed", dict(layout="TND", backend="torch.ops.npu", heads=16, kv_heads=4, pool=None,
                         requests=[dict(q=3, kv=9, blocks=[])]), [4]
    for layout, page in (("TND", 32), ("BSND", 64)):
        # All reserved page IDs are legal. The first request crosses a noncontiguous page boundary.
        yield f"paged-{page}", dict(
            layout=layout, backend="torch.ops.npu", heads=16, kv_heads=4,
            pool=dict(block_size=page, columns=3, num_blocks=8),
            requests=[dict(q=2, kv=page + 2, blocks=[5, 2, 1]), dict(q=2, kv=7, blocks=[6, 7, 3])],
        ), [4, 24]


def _preflight(batch, args):
    """Do not submit malformed lengths or out-of-pool table entries to the kernel."""
    assert args["kv_carrier"] == "host_list" and args["sparse_mode"] in (2, 3)
    packed, pool = batch["layout"] == "TND", batch["pool"]
    q, kv = ([row[k] for row in batch["requests"]] for k in ("q", "kv"))
    if args["actual_seq_lengths"] != (list(accumulate(q)) if packed else q):
        return "query_lengths"
    if args["actual_seq_lengths_kv"] != (list(accumulate(kv)) if packed and not pool else kv):
        return "kv_lengths"
    table = args["block_table"]
    if pool:
        assert len(table) == len(q) and all(len(row) == pool["columns"] for row in table)
        if any(type(i) is not int or not 0 <= i < pool["num_blocks"] for row in table for i in row):
            return "page_id"
    else:
        assert table is None
    return None


def _inputs(torch, batch, bases):
    rows, pool = batch["requests"], batch["pool"]
    q = [row["q"] for row in rows]
    kv = [row["kv"] for row in rows]
    packed = batch["layout"] == "TND"
    q_shape = (sum(q),) if packed else (len(q), max(q))
    kv_shape = (sum(kv),) if packed else (len(kv), max(kv))
    if pool:
        kv_shape = (pool["num_blocks"], pool["block_size"])
    query = torch.zeros((*q_shape, batch["heads"], DIM), dtype=torch.bfloat16, device="npu")
    value = torch.full((*kv_shape, batch["kv_heads"] * DIM), -100, dtype=torch.bfloat16)
    # Populate physical storage from the request, independently of each control's launch table.
    for i, (row, base) in enumerate(zip(rows, bases, strict=True)):
        for t in range(row["kv"]):
            if pool:
                page, offset = divmod(t, pool["block_size"])
                value[row["blocks"][page], offset] = base + t
            elif packed:
                value[sum(kv[:i]) + t] = base + t
            else:
                value[i, t] = base + t
    if not pool:
        value = value.view(*kv_shape, batch["kv_heads"], DIM)
    value = value.to("npu")
    return query, torch.zeros_like(value), value


def _launch(torch, torch_npu, tensors, mask, batch, args):
    table = args["block_table"]
    paging = {}
    if table is not None:
        paging = dict(block_size=batch["pool"]["block_size"],
                      block_table=torch.tensor(table, device="npu", dtype=torch.int32).contiguous())
    out, _ = torch_npu.npu_fused_infer_attention_score(
        *tensors, num_heads=batch["heads"], num_key_value_heads=batch["kv_heads"],
        input_layout=batch["layout"], scale=DIM ** -0.5, atten_mask=mask,
        sparse_mode=args["sparse_mode"], actual_seq_lengths=args["actual_seq_lengths"],
        actual_seq_lengths_kv=args["actual_seq_lengths_kv"], **paging,
    )
    torch.npu.synchronize()
    assert out.device.type == "npu" and out.dtype == torch.bfloat16 and out.shape == tensors[0].shape
    actual = out.cpu().float()
    if batch["layout"] == "BSND":
        actual = torch.cat([actual[i, :r["q"]] for i, r in enumerate(batch["requests"])])
    assert torch.isfinite(actual).all()
    return actual


def _compare(torch, torch_npu, mask, name, batch, bases, verify, controls):
    # K = Q = 0 makes attention uniform. For V[t] = base + t, the causal prefix mean is exact.
    tensors = _inputs(torch, batch, bases)
    means = torch.tensor([
        base + (r["kv"] - r["q"] + t) / 2
        for r, base in zip(batch["requests"], bases, strict=True) for t in range(r["q"])
    ])
    report = {}
    for control, solve in controls.items():
        args = solve(batch)
        expected = verify(batch, args)
        reason = _preflight(batch, args)
        if reason:
            assert not expected and control == "public/solution"
            assert {
                "gen-052": "kv_lengths", "gen-058": "page_id",
                "reserved-TND": "page_id", "reserved-BSND": "page_id",
            }[name] == reason
            report[control] = {"preflight_rejected": reason}
            continue
        actual = _launch(torch, torch_npu, tensors, mask, batch, args)
        error = (actual - means[:, None, None]).abs().max().item()
        report[control] = dict(mode=args["sparse_mode"], first_channel=actual[:, 0, 0].tolist(), max_abs=error)
        if name.startswith("reserved-"):
            report[control]["tail"] = args["block_table"][-1][1:]
        assert expected == (error <= ATOL), (name, control, means, report)
        if control == "public/solution":
            left = torch.tensor([
                base + t / 2 for r, base in zip(batch["requests"], bases, strict=True) for t in range(r["q"])
            ])
            torch.testing.assert_close(actual, left[:, None, None].expand_as(actual), rtol=0, atol=ATOL)
            assert expected == (name == "gen-041")
        else:
            assert expected
    if name.startswith("reserved-"):
        assert report["gold"]["tail"] != report["equivalent"]["tail"]
    return {"id": name, "reference": means.tolist(), "controls": report}


@pytest.fixture(scope="module")
def device():
    import fcntl

    physical = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "")
    assert physical.isdecimal(), "assign exactly one idle device"
    with Path(f"/tmp/mindie-bench-device-{physical}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        smi = subprocess.check_output(["npu-smi", "info"], text=True, timeout=10)
        assert f"No running processes found in NPU {physical} " in smi
        import torch
        import torch_npu

        torch.set_num_threads(1)
        torch.npu.set_device(0)
        assert torch.npu.device_count() == 1
        mask = torch.ones((2048, 2048), dtype=torch.bool, device="npu").triu_(1)
        controls = {k: runpy.run_path(str(ROOT / f"{k}.py"))["solve"] for k in CONTROLS}
        verify = runpy.run_path(str(ROOT / "judge.py"))["verify"]
        yield torch, torch_npu, mask, verify, controls
        torch.npu.synchronize()


def test_fia_controls(device, capsys):
    torch, torch_npu, mask, verify, controls = device
    with capsys.disabled(), torch.inference_mode():
        print(f"FIA_DEVICE {torch.npu.get_device_name(0)} {torch.__version__} {torch_npu.__version__}")
        for event in _events():
            result = _compare(torch, torch_npu, mask, *event, verify, controls)
            print("FIA_RESULT", json.dumps(result, allow_nan=False), flush=True)
