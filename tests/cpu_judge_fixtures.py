"""Materialize isolated synthetic inputs for CPU judge tests in pytest's temporary directory."""

import shutil
import tomllib
from pathlib import Path

from mindie_bench.mining.knowledge_to_task import _toml_document

ROOT = Path(__file__).resolve().parents[1]
JUDGES = ROOT / "tests/fixtures/cpu-judges"
PINS = tomllib.loads((JUDGES / "pins.toml").read_text(encoding="utf-8"))


def judge_fixture(tmp_path: Path, name: str) -> Path:
    """Leave no discoverable task, registered proof or source checkout in the repository."""
    pin = PINS[name]
    root = tmp_path / "fixtures" / "judges" / name
    shutil.copytree(JUDGES / name, root)
    revision = pin["base_commit"]
    env = {"base_commit": revision, "repo_path": str((ROOT / "repositories/vllm-ascend").resolve())}
    source = {k: v for k, v in pin.items() if k not in {"base_commit", "target_files", "stdout_sha256", "role"}}
    data = {
        "schema_version": "1.0",
        "task": {"instance_id": name, "domain_category": "operator_correctness",
                 "evidence": "synthetic", "source": source},
        "mindie_knowledge": {"knowledge_gradient": "no_hit", "target_files": pin["target_files"]},
        "budget": {"verifier_timeout_sec": 180},
        "environment": {"l2": env},
        "edit_scope": {"prefixes": ["vllm_ascend/"]},
    }
    if "baseline_sha256" in pin:
        data["task"].update(role=pin["role"], cluster="kda-varlen-chunk-state")
        env["repo_path"] = f"../../../repositories/{name}-{revision[:12]}"
        data["edit_scope"] = {"files": pin["target_files"]}
        data["oracle"] = {
            "protected_paths": ["baseline"],
            "probes": [{
                "name": f"{name}-tensor-control",
                "command": ["bash", "{oracle}/verifier/test.sh", "--control"],
                "expected_returncode": 0,
                "stdout_sha256": pin["stdout_sha256"],
            }],
        }
    (root / "task.toml").write_text(_toml_document(data), encoding="utf-8", newline="\n")
    (root / "instruction.md").write_text("这个模型输出精度不对\n", encoding="utf-8", newline="\n")
    return root
