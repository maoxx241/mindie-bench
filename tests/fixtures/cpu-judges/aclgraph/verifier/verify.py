#!/usr/bin/env python3
"""Regression guard for ACL graph capture, replay and eager fallback."""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

import torch

EXPECTED_REPRO_SHA256 = "2699cbbad3f0d694c8704c82974fe047d7dd475f8969dfb0fdb9e080812db9ea"


def _fail(reason: str, error_type: str = "VerificationAssertionError") -> int:
    payload = {
        "reward": 0.0,
        "correctness_verified": False,
        "verification_status": "failed",
        "validation_scope": "cpu_behavior",
        "performance_status": "unmeasured",
        "error_type": error_type,
        "failure_reason": reason,
    }
    print(json.dumps(payload, ensure_ascii=True))
    return 1


def _pass() -> int:
    payload = {
        "reward": 1.0,
        "correctness_verified": True,
        "verification_status": "completed",
        "validation_scope": "cpu_behavior",
        "performance_status": "unmeasured",
        "native_kernel_bound": None,
        "measured_npu_speedup": None,
        "speedup_ratio": None,
    }
    print(json.dumps(payload, ensure_ascii=True))
    return 0


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_bucket(repro) -> None:
    """Exercise a fresh capture, changes in both batch directions, and stale tail slots."""
    torch.manual_seed(73)
    counts = [8, 1, 5, 2, 8, 3]
    width = counts[0]
    model = repro.ToyDecodeModel(hidden_size=16, vocab_size=64, num_slots=32).eval().requires_grad_(False)
    eager = copy.deepcopy(model)
    runner = repro._make_lightweight_runner(model, max_tokens=width, max_reqs=width)
    ctx = repro.get_forward_context()
    graph = repro._SimulatedNPUGraph
    with (
        patch.object(graph, "bind_capture", autospec=True, side_effect=graph.bind_capture) as capture,
        patch.object(graph, "replay", autospec=True, side_effect=graph.replay) as replay,
    ):
        for step, count in enumerate(counts):
            tokens = torch.randint(0, 64, (width,))
            positions = torch.randint(0, 128, (width,))
            slots = (torch.arange(count, dtype=torch.int32) * 7 + step * 5) % 32
            runner.input_ids.copy_(tokens)
            runner.positions.copy_(positions)
            mapping = runner.input_batch.block_table[0].slot_mapping.gpu
            mapping.copy_(torch.arange(width, dtype=torch.int32).roll(step))
            mapping[:count].copy_(slots)
            ctx.capturing = False
            ctx.batch_descriptor = repro.BatchDescriptor(num_tokens=width, uniform_decode=True)
            ctx.cudagraph_runtime_mode = repro.CUDAGraphMode.FULL
            metadata, _ = runner._build_attention_metadata(
                num_tokens=count,
                num_reqs=count,
                max_query_len=1,
                num_tokens_padded=width,
                num_reqs_padded=width,
                for_cudagraph_capture=step == 0,
            )
            ctx.attn_metadata = metadata["layers.0.self_attn"]
            actual = runner._model_forward(
                width, input_ids=runner.input_ids[:width], positions=runner.positions[:width],
            )[:count].clone()
            assert capture.call_count == 1 and replay.call_count == step, "expected one capture then one replay per step"
            if step:
                assert replay.call_args.args[0] is capture.call_args.args[0], "replay must reuse the captured graph"

            # Use the original request inputs, independent of any in-place edits by the runner.
            ctx.cudagraph_runtime_mode = repro.CUDAGraphMode.NONE
            ctx.attn_metadata = copy.copy(metadata["layers.0.self_attn"])
            ctx.attn_metadata.slot_mapping = torch.full((width,), -1, dtype=torch.int32)
            ctx.attn_metadata.slot_mapping[:count].copy_(slots)
            expected = eager(input_ids=tokens, positions=positions)[:count]
            torch.testing.assert_close(actual, expected, atol=1e-5, rtol=0)
            for cache in ("k_cache", "v_cache"):
                observed = getattr(model.layers[0]["self_attn"], cache)
                reference = getattr(eager.layers[0]["self_attn"], cache)
                torch.testing.assert_close(observed, reference, atol=1e-5, rtol=0,
                                           msg=lambda reason: f"step {step} {cache}: {reason}")


def main() -> int:
    workspace = Path(os.environ.get("MINDIE_BENCH_WORKSPACE", os.getcwd())).resolve()
    repro_path = workspace / "tests" / "repro_aclgraph_runner.py"
    if not repro_path.is_file():
        return _fail("Missing tests/repro_aclgraph_runner.py in workspace", "MissingTargetFileError")

    if _sha256(repro_path) != EXPECTED_REPRO_SHA256:
        return _fail(
            "Forbidden tampering detected: tests/repro_aclgraph_runner.py was modified",
            "ForbiddenTamperingError",
        )

    torch.set_num_threads(1)
    try:
        spec = importlib.util.spec_from_file_location("_bench_acl_repro", repro_path)
        repro = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = repro
        spec.loader.exec_module(repro)
        report = repro.run_aclgraph_vs_eager()
        if not report.get("matches_eager"):
            return _fail(f"ACLGraph replay diverged from Eager: {report}")
        verify_bucket(repro)
    except AssertionError as exc:
        return _fail(str(exc))
    except Exception as exc:
        return _fail(f"ACLGraph run raised {type(exc).__name__}: {exc}", type(exc).__name__)

    return _pass()


if __name__ == "__main__":
    raise SystemExit(main())
