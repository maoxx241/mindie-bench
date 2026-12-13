"""Exercise the imported Qwen wrapper at its vLLM v0.32.0 construction boundary.

The vLLM interfaces exposed below cover config plumbing only. No NPU, graph,
weights or rotary kernel are loaded. The installed callback runs from the
submitted checkout, including its real quantization namespace adaptation.
"""

from __future__ import annotations

import contextlib
import copy
import importlib
import io
import json
import os
import re
import sys
from pathlib import Path
from types import ModuleType
from types import SimpleNamespace as NS

ROOT = Path(os.environ.get("MINDIE_BENCH_WORKSPACE", ".")).resolve()
ARCH = "Qwen4ExpMTP"


def module(name, **exports):
    if name not in sys.modules:
        mod = ModuleType(name)
        mod.__path__ = []
        sys.modules[name] = mod
        parent, _, part = name.rpartition(".")
        if parent:
            setattr(module(parent), part, mod)
    vars(sys.modules[name]).update(exports)
    return sys.modules[name]


def layer_configs(text):
    # vLLM v0.32.0 iter_rope_parameters, projected to the layer types in this model.
    value = getattr(text, "rope_parameters", None)
    if isinstance(value, dict) and value:
        if value.keys() <= {"full_attention", "sliding_attention"}:
            yield from (x for x in value.values() if isinstance(x, dict) and x)
        else:
            yield value


class Construction:
    """Capture immutable shape metadata at the moment the upstream builder is entered."""

    def __init__(self):
        self.observed = []

    def build(self, vllm_config, mtp_start_layer_idx):
        spec = vllm_config.speculative_config
        if spec is None or spec.draft_model_config is None:
            raise ValueError("speculative_config.draft_model_config must be set")
        self.observed.append((copy.deepcopy(spec), mtp_start_layer_idx))
        quant = NS(
            quant_description={
                "mtp.layers.0.self_attn.q_proj.weight": "W8A8_DYNAMIC",
                "mtp.layers.1.mlp.gate.weight": "FLOAT",
                "model.embed_tokens.weight": "FLOAT",
            }
        )
        return NS(model_config=spec.draft_model_config, quant_config=quant)


def install(observer):
    # Only annotations need torch. The wrapper's regular expression uses the
    # subset common to regex and the Python standard library.
    module("torch", Tensor=object)
    sys.modules["regex"] = re
    module("vllm.config", VllmConfig=NS)
    module("vllm.sequence", IntermediateTensors=dict)
    module("vllm.distributed", get_pp_group=None)
    module("vllm.transformers_utils.config", iter_rope_parameters=layer_configs)
    upstream = module(
        "vllm.models.qwen4_exp.amd.mtp",
        Qwen4ExpMultiTokenPredictor=object,
        Qwen4ExpMTP=object,
        _make_draft_vllm_config=observer.build,
    )
    module("vllm_ascend.models", __path__=[str(ROOT / "vllm_ascend/models")])
    importlib.import_module("vllm_ascend.models.qwen4_exp")
    module("vllm_ascend.models.qwen4_exp.model")
    # Allow the checkout's package initializer and the complete MTP module to run.
    importlib.import_module("vllm_ascend.models.qwen4_exp.mtp")
    return upstream._make_draft_vllm_config


def request(capacity, target, rope, architectures, limit=None):
    text = NS(rope_parameters=copy.deepcopy(rope), mtp_num_hidden_layers=2)
    if capacity is not None:
        text.max_position_embeddings = capacity
    draft = NS(
        architectures=architectures,
        hf_text_config=text,
        max_model_len=limit if limit is not None else capacity,
    )
    target_model = (
        None
        if target is None
        else NS(
            max_model_len=target,
            hf_text_config=NS(
                rope_parameters={
                    "rope_type": "yarn",
                    "factor": 4.0,
                    "original_max_position_embeddings": 262144,
                }
            ),
        )
    )
    spec = NS(draft_model_config=draft, target_model_config=target_model)
    return NS(model_config=draft, speculative_config=spec)


def examples():
    plain = {"rope_type": "default"}
    scaled = {"rope_type": "yarn", "factor": 2}
    layered = {"full_attention": plain, "sliding_attention": {"rope_theta": 20000}}
    mixed = {"full_attention": plain, "sliding_attention": scaled}
    # Expectations specify growth explicitly, independently of the candidate's branching.
    yield request(262144, 1010000, plain, [ARCH]), 1010000
    yield request(2048, 2049, layered, ["Auxiliary", ARCH]), 2049
    yield request(65536, 71683, {}, [ARCH], 100000), 71683
    yield request(16384, 70001, None, [ARCH]), 70001
    for rope in (scaled, mixed, {"rope_type": "linear", "factor": 3.0}):
        yield request(131072, 411111, rope, [ARCH]), None
    for tags in (["AnotherMTP"], ["Qwen4ExpMTPForTest"], [], None):
        yield request(4096, 12288, plain, tags), None
    yield request(1048576, 1010000, plain, [ARCH]), None
    yield request(8192, 8192, plain, [ARCH]), None
    yield request(8192, None, plain, [ARCH]), None
    yield request(None, 123456, plain, [ARCH], 4096), None


def verify():
    observer = Construction()
    factory = install(observer)
    for i, (cfg, grow_to) in enumerate(examples()):
        expected = copy.deepcopy(cfg.speculative_config)
        draft = expected.draft_model_config
        if grow_to is not None:
            draft.hf_text_config.max_position_embeddings = grow_to
            draft.max_model_len = max(draft.max_model_len, grow_to)
        start = 37 + i
        observer.observed.clear()
        result = factory(cfg, start)
        if observer.observed != [(expected, start)]:
            raise AssertionError(f"case {i}: draft or target metadata at construction is incorrect")
        if (
            result.model_config != draft
            or cfg.speculative_config.target_model_config != expected.target_model_config
        ):
            raise AssertionError(f"case {i}: configuration changed after construction")
        if result.quant_config.quant_description != {
            f"mtp.layers.{start}.self_attn.q_proj.weight": "W8A8_DYNAMIC",
            f"mtp.layers.{start + 1}.mlp.gate.weight": "FLOAT",
            "model.embed_tokens.weight": "FLOAT",
        }:
            raise AssertionError(f"case {i}: quantized layer mapping changed")
    for missing in (None, NS(draft_model_config=None, target_model_config=None)):
        try:
            factory(NS(speculative_config=missing), 32)
        except ValueError:
            continue
        raise AssertionError("upstream missing draft validation was lost")


def main():
    if sys.argv[1:] == ["--control"]:
        cfg = request(
            8,
            13,
            {"full_attention": {"rope_type": "default"}, "sliding_attention": {"rope_type": "yarn"}},
            [ARCH],
        )
        assert [p["rope_type"] for p in layer_configs(cfg.model_config.hf_text_config)] == [
            "default",
            "yarn",
        ]
        origin = Construction()
        result = origin.build(cfg, 7)
        result.model_config.max_model_len = 13
        assert origin.observed[0][0].draft_model_config.max_model_len == 8
        print("draft-runtime-ok")
        return 0
    fields = dict(validation_scope="cpu_behavior", performance_status="unmeasured")
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            verify()
    except Exception as exc:
        print(
            json.dumps(
                dict(
                    fields,
                    reward=0.0,
                    correctness_verified=False,
                    failure_reason=str(exc)[:500] or type(exc).__name__,
                    error_type=type(exc).__name__,
                )
            )
        )
        return 1
    print(json.dumps(dict(fields, reward=1.0, correctness_verified=True)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
