"""Exercise the imported Qwen wrapper at its vLLM v0.32.0 construction boundary.

The vLLM interfaces exposed below cover config plumbing only. No NPU, graph,
weights or rotary kernel are loaded. The installed callback runs from the
submitted checkout, including its real quantization namespace adaptation.
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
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
QSA_SHA256 = "482da221a5e7ee92a2a3f8e0571ec8b37335483f7998fc0bc710ae1728e9aedb"


class Module:
    """Expose the constructed decoder tree without allocating device tensors."""

    def modules(self):
        yield self
        for child in vars(self).values():
            for member in child if isinstance(child, list) else (child,):
                if isinstance(member, Module):
                    yield from member.modules()


class Attention(Module):
    pass


class Tensor:
    pass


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
    """Snapshot the values consumed by each decoder, after the factory returns."""

    def __init__(self):
        self.observed = []

    def build(self, vllm_config, mtp_start_layer_idx):
        spec = vllm_config.speculative_config
        if spec is None or spec.draft_model_config is None:
            raise ValueError("speculative_config.draft_model_config must be set")
        quant = NS(
            quant_description={
                "mtp.layers.0.self_attn.q_proj.weight": "W8A8_DYNAMIC",
                "mtp.layers.1.mlp.gate.weight": "FLOAT",
                "model.embed_tokens.weight": "FLOAT",
            }
        )
        # The pinned upstream builder replaces model_config but does not yet
        # allocate any position caches. A wrapper may detach this view safely.
        draft = copy.copy(vllm_config)
        draft.model_config, draft.quant_config = spec.draft_model_config, quant
        return draft

    def decoder(self, config, *, layer_type, prefix):
        self.observed.append(copy.deepcopy((config.model_config, config.quant_config, prefix)))
        layer = Module()
        layer.config = config.model_config.hf_text_config
        layer.self_attn = Attention()
        return layer


def install(observer):
    # Device objects are outside this config probe. A catch-all Tensor type
    # would wrongly identify missing caches and arbitrary metadata as tensors.
    module("torch", Tensor=Tensor)
    module("torch.nn", Module=Module)
    sys.modules["regex"] = re
    module("vllm.config", VllmConfig=NS)
    module("vllm.sequence", IntermediateTensors=dict)
    module("vllm.distributed", get_pp_group=None)
    module("vllm.transformers_utils.config", iter_rope_parameters=layer_configs)

    # Mirror 5df63a72's call order. The predictor and the factory are both
    # module lookups at runtime. The decoder consumes the returned draft view.
    class Predictor(Module):
        def __init__(self, *, vllm_config, prefix=""):
            self.config = vllm_config.model_config.hf_text_config
            self.mtp_start_layer_idx = self.config.num_hidden_layers
            self.num_mtp_layers = self.config.mtp_num_hidden_layers
            draft = upstream._make_draft_vllm_config(vllm_config, self.mtp_start_layer_idx)
            self.layers = [
                upstream.Qwen4ExpDecoderLayer(
                    draft,
                    layer_type="qwen_sparse_attention",
                    prefix=f"{prefix}.layers.{self.mtp_start_layer_idx + offset}",
                )
                for offset in range(self.num_mtp_layers)
            ]

    class Model(Module):
        def __init__(self, *, vllm_config, prefix=""):
            self.vllm_config = vllm_config
            self.model = upstream.Qwen4ExpMultiTokenPredictor(vllm_config=vllm_config, prefix="mtp")

    upstream = module(
        "vllm.models.qwen4_exp.amd.mtp",
        Qwen4ExpMultiTokenPredictor=Predictor,
        Qwen4ExpMTP=Model,
        Qwen4ExpDecoderLayer=observer.decoder,
        _make_draft_vllm_config=observer.build,
    )
    module("vllm_ascend.models", __path__=[str(ROOT / "vllm_ascend/models")])
    importlib.import_module("vllm_ascend.models.qwen4_exp")
    module("vllm_ascend.models.qwen4_exp.model")
    # An annotation or type guard can import the device implementation. Only
    # substitute the unchanged upstream dependency, never shadow edited code.
    qsa = ROOT / "vllm_ascend/models/qwen4_exp/qsa.py"
    if qsa.is_file() and hashlib.sha256(qsa.read_bytes()).hexdigest() == QSA_SHA256:
        module("vllm_ascend.models.qwen4_exp.qsa", AscendQwen4ExpQSAAttention=Attention)
    # Allow the checkout's package initializer and the complete MTP module to run.
    wrapper = importlib.import_module("vllm_ascend.models.qwen4_exp.mtp")
    return wrapper.AscendQwen4ExpMTP, upstream


def request(capacity, target, rope, architectures, limit=None):
    text = NS(
        rope_parameters=copy.deepcopy(rope),
        mtp_num_hidden_layers=2,
        num_hidden_layers=37,
        architectures=architectures,
    )
    if capacity is not None:
        text.max_position_embeddings = capacity
    draft = NS(
        architectures=architectures,
        hf_config=text,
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
    scaled = {"rope_type": "yarn", "factor": 2.0, "original_max_position_embeddings": 131072}
    layered = {"full_attention": plain, "sliding_attention": {"rope_theta": 20000}}
    mixed = {"full_attention": plain, "sliding_attention": scaled}
    # Expectations specify growth explicitly, independently of the candidate's branching.
    yield request(262144, 1010000, plain, [ARCH]), 1010000
    yield request(2048, 2049, layered, ["Auxiliary", ARCH]), 2049
    yield request(65536, 71683, {}, [ARCH], 100000), 71683
    yield request(16384, 70001, None, [ARCH]), 70001
    for rope in (scaled, mixed, {"rope_type": "linear", "factor": 3.0}):
        # The scaled cache already covers this request. Changing its base
        # capacity can change the scaling policy or waste allocated memory.
        yield request(131072, 211111, rope, [ARCH]), None
    for tags in (["AnotherMTP"], ["Qwen4ExpMTPForTest"], [], None):
        yield request(4096, 12288, plain, tags), None
    yield request(1048576, 1010000, plain, [ARCH]), None
    yield request(8192, 8192, plain, [ARCH]), None
    yield request(8192, None, plain, [ARCH]), None
    yield request(None, 123456, plain, [ARCH], 4096), None


def check_decoder(draft, original, grow_to):
    text = draft.hf_text_config
    if text.rope_parameters != original.hf_text_config.rope_parameters:
        raise AssertionError("draft rotary frequencies changed")
    if draft.architectures != original.architectures:
        raise AssertionError("draft architecture changed")
    if grow_to is None:
        if draft != original:
            old_size = getattr(original.hf_text_config, "max_position_embeddings", None)
            new_size = getattr(text, "max_position_embeddings", None)
            if new_size != old_size:
                raise AssertionError(f"cache should remain at {old_size}, got {new_size}")
            raise AssertionError("non-target draft metadata changed")
        return
    capacity = getattr(text, "max_position_embeddings", None)
    if type(capacity) is not int or capacity < grow_to:
        raise AssertionError(f"decoder cache covers {capacity} positions but needs {grow_to}")
    # A detached draft can retain the separately configured speculative limit.
    # The actual QSA cache input is the HF capacity, not this scheduler field.
    if draft.max_model_len not in (original.max_model_len, max(original.max_model_len, grow_to)):
        raise AssertionError("draft scheduling limit was reduced or exceeds the configured context")


def verify():
    observer = Construction()
    model, upstream = install(observer)
    failures = []
    for i, (cfg, grow_to) in enumerate(examples()):
        start = 37 + i
        cfg.model_config.hf_text_config.num_hidden_layers = start
        expected = copy.deepcopy(cfg.speculative_config)
        observer.observed.clear()
        model(vllm_config=cfg)
        try:
            if cfg.speculative_config.target_model_config != expected.target_model_config:
                raise AssertionError("target configuration changed")
            if len(observer.observed) != 2:
                raise AssertionError("expected two MTP decoder layers")
            for offset, (draft, quant, prefix) in enumerate(observer.observed):
                check_decoder(draft, expected.draft_model_config, grow_to)
                if prefix != f"mtp.layers.{start + offset}" or quant.quant_description != {
                    f"mtp.layers.{start}.self_attn.q_proj.weight": "W8A8_DYNAMIC",
                    f"mtp.layers.{start + 1}.mlp.gate.weight": "FLOAT",
                    "model.embed_tokens.weight": "FLOAT",
                }:
                    raise AssertionError("quantized layer mapping changed")
        except AssertionError as exc:
            failures.append(f"case {i}: {exc}")
    if failures:
        raise AssertionError(" | ".join(failures))
    for missing in (None, NS(draft_model_config=None, target_model_config=None)):
        try:
            upstream._make_draft_vllm_config(NS(speculative_config=missing), 32)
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
        assert not origin.observed
        result.model_config.max_model_len = 13
        origin.decoder(result, layer_type="qwen_sparse_attention", prefix="mtp.layers.7")
        result.model_config.max_model_len = 17
        assert origin.observed[0][0].max_model_len == 13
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
