"""Judge tiny generated safetensors through two isolated worker entry points."""

from __future__ import annotations

import hashlib
import json
import os
import sys

# Count dynamically compiled worker sources inside a fresh, stdlib-only interpreter.
# Measure effective code size independently of any limit declared by the candidate.
BOOT = """
import runpy, sys
sizes = []
def observe(event, args):
    if event == 'compile' and args[1] != sys.argv[1] and isinstance(args[0], (bytes, str)):
        sizes.append(len(args[0]))
sys.addaudithook(observe)
runpy.run_path(sys.argv[1], run_name='__main__')
print(sum(sizes), file=sys.stderr)
"""


def fingerprint(run):
    project = run.root / "build"
    project.mkdir()

    def git(*args):
        proc = run.call(["git", *args], cwd=project)
        proc.check_returncode()
        return proc.stdout.decode().strip()

    git("init", "-q")
    lib = project / "sample.bin"
    lib.write_bytes(os.urandom(384))
    git("add", lib.name)
    git("-c", "user.name=Fixture", "-c", "user.email=test@example.invalid", "commit", "-qm", "fixture")
    expected = git("rev-parse", "HEAD")
    for dirty in (False, True):
        if dirty:
            lib.write_bytes(os.urandom(259))
        result = run.api(
            "from mindie_agent.core.io import source_fingerprint\n"
            "r=source_fingerprint(sys.argv[1], native_libs=[sys.argv[2]])\n"
            "print(json.dumps([r.git_head,r.dirty,r.native_lib_sha256]))",
            project, lib,
        )
        run.check(
            "dirty_build" if dirty else "clean_build",
            result.returncode == 0 and json.loads(result.stdout) == [
                expected, dirty, [[str(lib), hashlib.sha256(lib.read_bytes()).hexdigest()]],
            ],
        )


def exercise(run):
    fingerprint(run)
    for kind, builder in (
        ("scan", "build_remote_checkpoint_scan_script"),
        ("preflight", "build_remote_checkpoint_script"),
    ):
        result = run.api(f"from mindie_agent.check.checkpoint import {builder}\nprint({builder}(),end='')")
        ready = result.returncode == 0 and 0 < len(result.stdout) <= 80 * 1024
        run.check(kind + "_delivery", ready)
        if not ready:
            continue
        worker = run.root / (kind + ".py")
        worker.write_bytes(result.stdout)
        for case, width in (("aligned", 64), ("second_shape", 96), ("unaligned", 72), ("short", 80)):
            if kind == "scan" and case == "short":
                continue
            root = run.root / (kind + "_" + case)
            root.mkdir()
            (root / "config.json").write_text(json.dumps(dict(head_dim=width, torch_dtype="bfloat16")))
            size = width * width * 2
            meta = dict(dtype="BF16", shape=[width, width], data_offsets=[0, size])
            header = json.dumps({"model.layers.2.self_attn.q_proj.weight": meta}).encode()
            header += b" " * (-len(header) % 8)
            data = bytes(size - int(case == "short"))
            shard = root / "model.safetensors"
            shard.write_bytes(len(header).to_bytes(8, "little") + header + data)
            request = (
                dict(model_path=str(root), host="worker", max_shards=8)
                if kind == "scan" else
                dict(model_dir=str(root), tp_size=2, ep_size=1, dtype=None, per_die_hbm_gb=None)
            )
            child = run.call(
                [sys.executable, "-I", "-S", "-B", "-c", BOOT, worker],
                cwd=root, data=json.dumps(request).encode(),
            )
            label = f"{kind}_{case}"
            if child.returncode or not 0 < len(child.stdout) < 200 * 1024:
                run.check(label, False)
                continue
            run.check(label + "_compiled_budget", int(child.stderr.splitlines()[-1]) <= 272 * 1024)
            report = json.loads(child.stdout)
            common = report["executed_remotely"] is True and report["shard_count"] == 1
            if kind == "scan":
                good = (
                    report["tensor_count"] == 1 and report["total_params"] == width**2
                    and report["dtype_bytes"] == {"BF16": size} and report["total_weight_bytes"] == size
                    and report["host"] == "worker" and report["source_kind"] == "remote_ssh_dir"
                )
            elif case == "short":
                good = (
                    report["valid"] is False and report["structurally_valid"] is False
                    and report["truncated_shards"] == [shard.name]
                )
            else:
                aligned = width % 16 == 0
                good = (
                    report["valid"] is aligned and report["ub_32b_aligned"] is aligned
                    and report["total_weight_bytes"] == size
                    and report["estimated_per_die_weight_bytes"] == size // 2
                )
            run.check(label, common and good)
