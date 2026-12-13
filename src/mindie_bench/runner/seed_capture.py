"""Run a bounded local-only SDK worker against a sealed per-trial corpus."""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path

from mindie_bench.evaluation.unified_knowledge import pinned_unit
from mindie_bench.integrations import unified_capture
from mindie_bench.io import sha256_file
from mindie_bench.runner.graded_view import units
from mindie_bench.runner.host_platform import subprocess_window_kwargs
from mindie_bench.runner.sandbox import native_command


def capture_seed(*, profile, title: str, observation: str, evidence: dict, paths, timeout: float) -> dict:
    """Use the private MCP interpreter. Never send a transcript or verifier detail to the SDK."""
    if len(profile.knowledge_servers) != 1:
        raise ValueError("G3 requires exactly one private MindIE-Agent knowledge server")
    [backend] = profile.knowledge_servers.values()
    cmd = Path(backend["command"])
    if "mindie_agent" not in backend["args"] or not cmd.name.lower().startswith("python"):
        raise ValueError("G3 requires Python -m mindie_agent mcp serve --surface kb")
    worker = Path(unified_capture.__file__).resolve(strict=True)
    capture_dir = profile.private_root / "capture"
    capture_dir.mkdir(mode=0o700)
    deadline = time.monotonic() + timeout
    sdk = profile.private_root / "sdk"
    mounts = [sdk] if sdk.is_dir() else []

    def invoke(action: str, payload: dict) -> dict:
        work = capture_dir / action
        work.mkdir(mode=0o700)
        env = {
            key: value for key, value in profile.env.items()
            if key in {"PATH", "LANG", "SystemRoot", "WINDIR", "COMSPEC", "PATHEXT"}
        }
        for key in ("HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "TMPDIR", "TMP", "TEMP"):
            env[key] = str(work)
        env.update(
            MINDIE_CONFIG_HOME=str(work / "config"),
            MINDIE_DATA_HOME=str(work / "data"),
            MINDIE_KB_FEEDS_ROOT=str(profile.corpus),
            MINDIE_OFFLINE="1",
            PYTHONUTF8="1",
            PYTHONNOUSERSITE="1",
        )
        if "PYTHONPATH" in backend["env"]:
            env["PYTHONPATH"] = backend["env"]["PYTHONPATH"]
        command = native_command(
            [str(cmd), "-B", "-s", str(worker), action],
            read=[*paths, *mounts, profile.corpus, cmd, worker],
            write=[work], cwd=work, policy_path=capture_dir / f"{action}.sb",
        )
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("G3 local distillation timeout")
        with (work / "stderr").open("xb") as errors:
            result = subprocess.run(
                command, input=json.dumps(payload).encode(), stdout=subprocess.PIPE, stderr=errors,
                env=env, cwd=work, timeout=remaining, **subprocess_window_kwargs(),
            )
        if result.returncode or len(result.stdout) > 16384:
            raise ValueError(f"G3 {action} failed. Inspect the private capture stderr")
        return json.loads(result.stdout)

    before = units(profile.corpus)
    receipt = invoke("distill", dict(title=title, observation=observation, evidence=evidence))
    ref = receipt["ref"]
    uid = pinned_unit(ref)
    if not uid or uid.split("@")[0] in before:
        raise ValueError("G3 cannot overwrite an existing unit or use an unpinned reference")
    local = capture_dir / "distill/kb/local"
    relative = Path("nodes") / (ref.removeprefix("mindie://").split("@")[0] + ".md")
    src = local / relative
    if src.resolve(strict=True) != src or not src.is_file() or src.stat().st_size > 262144:
        raise ValueError("invalid G3 local unit path")
    destination = profile.corpus / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("xb") as stream:
        stream.write(src.read_bytes())
    after = units(profile.corpus)
    if set(after) - set(before) != {uid.split("@")[0]}:
        raise ValueError("G3 projection must add exactly one unit")
    body = destination.read_text(encoding="utf-8").split("\n---\n", 1)[1].strip()
    actual = invoke("readback", dict(title=title, ref=ref))
    if actual["ref"] != ref or actual["body_sha256"] != hashlib.sha256(body.encode()).hexdigest():
        raise ValueError("G3 readback differs from the admitted Markdown body")
    return {
        "schema": "mindie-bench-local-distill/1", "status": "completed", "origin_tier": "local-only",
        "model_calls": 0, "tokens": {"total": 0, "complete": True}, "estimated_cost_usd": 0,
        "unit_sha256": sha256_file(destination), "readback": actual, "distill": receipt,
        "corpus_lint": {"status": "passed", "basis": "sdk_projection_and_fresh_feed_readback"},
        "evidence": evidence,
    }
