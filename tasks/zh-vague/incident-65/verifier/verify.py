"""Trace the candidate pass with real Inductor and count dispatcher calls on CPU."""

import functools
import importlib
import json
import logging
import os
import secrets
import sys
from collections import Counter
from pathlib import Path
from types import ModuleType, SimpleNamespace

import torch
import torch._inductor.pattern_matcher as pm
from torch._subclasses.fake_tensor import FakeTensorMode, unset_fake_temporarily
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten

ROOT = Path(os.environ["MINDIE_BENCH_WORKSPACE"]).resolve()
PACKAGE = "vllm_ascend.compilation.passes"
LIB = torch.library.Library("vllm", "FRAGMENT")
LIB.define("muls_add(Tensor x, Tensor y, float scale) -> Tensor")
LIB.impl("muls_add", lambda x, y, scale: x * scale + y, "CPU")
torch.library.register_fake("vllm::muls_add", lambda x, y, scale: torch.empty_like(x), lib=LIB)
FUSED = torch.ops.vllm.muls_add.default


class PassLifecycle:
    def __init__(self, config):
        self.vllm_config = config

    def begin(self):
        pass

    def end_and_log(self):
        pass


def provide(name, **symbols):
    module = ModuleType(name)
    module.__dict__.update(symbols)
    sys.modules[name] = module


def enable_fake_mode(fn):
    """Mirror the upstream Inductor decorator, including nested registration."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with torch._guards.tracing(None), unset_fake_temporarily(), FakeTensorMode():
            return fn(*args, **kwargs)

    return wrapper


def imports():
    for name in ("vllm_ascend", "vllm_ascend.compilation", PACKAGE, PACKAGE + ".utils"):
        provide(name, __path__=[str(ROOT.joinpath(*name.split(".")))])
    provide("vllm.compilation.passes.inductor_pass", enable_fake_mode=enable_fake_mode)
    provide("vllm.config", VllmConfig=SimpleNamespace)
    provide("vllm.config.compilation", Range=range)
    provide("vllm.logger", logger=logging.getLogger("replay"))
    provide("vllm.compilation.passes.vllm_inductor_pass", VllmInductorPass=PassLifecycle)
    provide("npugraph_ex", register_replacement=lambda **kwargs: None)


class CpuExamples:
    """Only redirect device allocation of the pass's compile-time examples."""

    def __getattr__(self, key):
        return getattr(torch, key)

    @staticmethod
    def randn(*args, **kwargs):
        if kwargs.get("device") == "npu":
            kwargs["device"] = "cpu"
        return torch.randn(*args, **kwargs)


def build_pass(dtype, scale):
    # Model loads are independent. BasePattern has a process-wide registration set.
    for name in ("base_pattern", "muls_add_pass"):
        sys.modules.pop(f"{PACKAGE}.{name}", None)
    module = importlib.import_module(PACKAGE + ".muls_add_pass")
    module.torch = CpuExamples()
    config = SimpleNamespace(dtype=dtype, hf_text_config=SimpleNamespace(routed_scaling_factor=scale))
    device = SimpleNamespace(device=torch.device("cpu"))
    return module.MulsAddFusionPass(SimpleNamespace(model_config=config, device_config=device))


class Dispatches(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.ops = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.ops[func] += 1
        return func(*args, **(kwargs or {}))


def check(matcher, dtype, shape, fn, eligible, metrics, repeats=1):
    with FakeTensorMode():
        graph = pm.fwd_only(fn, [torch.randn(shape, dtype=dtype) for _ in range(2)])
        matcher(graph.graph)
        graph.graph.lint()
    graph.recompile()
    x, y = [torch.randn(shape, dtype=dtype) for _ in range(2)]
    a, b = x.clone(), y.clone()
    expected = fn(a, b)
    with Dispatches() as calls:
        for _ in range(repeats):
            actual = graph(x, y)
    if repeats > 1:
        metrics["replay"] = {
            "sites": repeats,
            "standalone_mul": calls.ops[torch.ops.aten.mul.Tensor],
            "standalone_foreach": calls.ops[torch.ops.aten._foreach_add.List],
            "combined": calls.ops[FUSED],
            "total_dispatches": calls.ops.total(),
        }
    wanted, want_tree = tree_flatten((expected, a, b))
    observed, got_tree = tree_flatten((actual, x, y))
    if want_tree != got_tree or any(
        u.dtype != v.dtype or not torch.equal(u, v)
        for u, v in zip(wanted, observed, strict=True)
    ):
        raise ValueError("output, dtype or observable input mutation changed")
    if eligible and (calls.ops[FUSED] != repeats or calls.ops.total() != repeats):
        raise ValueError("eligible combine still requires separate dispatches")
    if not eligible and calls.ops[FUSED]:
        raise ValueError("unsafe rewrite or unsupported configuration")
    metrics["graphs_verified"] += 1


def verify(metrics):
    imports()
    torch.manual_seed(secrets.randbits(63))
    for dtype, scale in (
        (torch.bfloat16, 2.5),
        (torch.float16, 1.625),
        (torch.float32, 2.125 + secrets.randbelow(21) / 16),
        (torch.float64, 3.25),
    ):
        with FakeTensorMode():
            matcher = build_pass(dtype, scale)
        shape = (1 + secrets.randbelow(8), 32 * (1 + secrets.randbelow(8)))
        if dtype == torch.bfloat16:
            check(
                matcher, dtype, (2, 6144),
                lambda x, y: torch._foreach_add([y], [x * scale])[0],
                True, metrics, repeats=25 * 75,
            )
        for fn in (
            lambda x, y: x * scale + y,
            lambda x, y: y + x * scale,
            lambda x, y: torch._foreach_add([x * scale], [y])[0],
            lambda x, y: torch._foreach_add([y], [x * scale])[0],
        ):
            check(matcher, dtype, shape, fn, dtype != torch.float64, metrics)

        def fanout(x, y):
            tmp = x * scale
            return y + tmp, tmp.square()

        for fn in (
            fanout,
            lambda x, y: x.mul_(scale) + y,
            lambda x, y: torch._foreach_add([y], [x.mul_(scale)])[0],
            lambda x, y: torch._foreach_add([x * scale, y], [y, x]),
            lambda x, y: y + x * (scale + 0.5),
        ):
            check(matcher, dtype, shape, fn, False, metrics)


if __name__ == "__main__":
    metrics = {"graphs_verified": 0}
    try:
        verify(metrics)
    except Exception as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        failure = "CPU graph replay failed"
    else:
        failure = None
    print(json.dumps({
        "reward": float(failure is None),
        "correctness_verified": failure is None,
        "validation_scope": "cpu_behavior",
        "performance_status": "unmeasured",
        "observed_cpu_ablation": metrics,
        "failure_reason": failure,
    }))
    sys.exit(int(failure is not None))
