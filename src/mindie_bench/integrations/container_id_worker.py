"""Resolve the ready worker's container PID to one live host PID for the SDK anchor."""

import json
import os
import pathlib
import subprocess
import sys

request = json.load(sys.stdin)
ready = request["receipt"]
if pathlib.Path("/proc/sys/kernel/random/boot_id").read_text().strip() != ready["boot_id"]:
    raise RuntimeError("slot and coordinator do not share a boot identity")
identity = subprocess.run(
    ["docker", "inspect", "--format", "{{.Id}}", request["container"]],
    capture_output=True, text=True, check=True, timeout=15,
).stdout.strip()
if len(identity) != 64 or any(ch not in "0123456789abcdef" for ch in identity):
    raise RuntimeError("missing immutable container identity")
matches = []
for proc in pathlib.Path("/proc").iterdir():
    if not proc.name.isdigit():
        continue
    try:
        if os.readlink(proc / "ns/pid") != ready["pid_namespace"]:
            continue
        ticks = (proc / "stat").read_text().rsplit(") ", 1)[1].split()[19]
        if ticks != ready["start_ticks"]:
            continue
        rows = (proc / "status").read_text().splitlines()
        namespace = next((row for row in rows if row.startswith("NSpid:")), "")
        if not namespace or int(namespace.split()[-1]) != ready["pid"]:
            continue
        marker = b"REMOTE_DEV_JOB_TOKEN=" + ready["process_guard"]["marker"].encode()
        if marker not in (proc / "environ").read_bytes().split(b"\0"):
            continue
        if (proc / "stat").read_text().rsplit(") ", 1)[1].split()[19] == ticks:
            matches.append(int(proc.name))
    except (FileNotFoundError, ProcessLookupError):
        continue
if len(matches) != 1:
    raise RuntimeError("the ready worker could not be bound to one host PID")
print(json.dumps(dict(container_id=identity, host_pid=matches[0])))
