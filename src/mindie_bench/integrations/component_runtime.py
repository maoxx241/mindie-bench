"""Bind one RemoteSlot to a unified MindIE-Agent HostQueue lease.

The physical devices and two service ports belong to one fenced generation.
The controller never retries a mutation after an uncertain acknowledgement.
A helper has 60 s plus 10 s for cleanup. The monitor checks cancellation
before each subsequent helper and joins within 75 s. Only controller-owned
journals and the selected SDK's private data directory receive local writes.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

HOST_OBSERVATION = Path(__file__).with_name("host_observation_worker.py").read_text(encoding="utf-8")
CONTAINER_ID = Path(__file__).with_name("container_id_worker.py").read_text(encoding="utf-8")


class ComponentCallError(RuntimeError):
    def __init__(self, details):
        super().__init__(details["message"])
        self.submission_state = details.get("submission_state")


class _MonitorStopped(Exception):
    """The owner requested cancellation before the next helper."""


def _lease_call(client, machine, request):
    from mindie_agent.coord.api import LeaseRequest, ProcessAnchor

    op = request["action"]
    if op == "submit_acquire":
        lease = client.submit_acquire(
            LeaseRequest(
                host_alias=machine.alias, owner=request["owner"], mode="exclusive",
                requested_count=len(request["devices"]), requested_devices=tuple(request["devices"]),
                service_port_count=2, requested_ports=tuple(request["ports"]),
                allow_external_busy=False, allow_queue=False, wait_s=0,
                heartbeat_ttl_s=request["ttl"], container_name=request["container"],
            ),
            machine=machine, timeout_s=30,
        )
    else:
        generation = {
            k: request[k] for k in ("lease_id", "coordination_epoch", "fence_token")
        }
        if op == "observe_lease":
            lease = client.observe_lease(machine, **generation, require_unelapsed=True)
        elif op == "anchor":
            lease = client.anchor(
                machine, **generation, process_anchor=ProcessAnchor(**request["process_anchor"])
            )
        elif op == "heartbeat":
            lease = client.heartbeat(machine, **generation, ttl_s=request["ttl"])
        elif op == "release":
            lease = client.release(machine, **generation)
        else:
            raise ValueError("unsupported lease action")
    return {
        "schema_version": lease.schema_version, "mode": lease.mode,
        "host_alias": lease.host_alias, "container": lease.container,
        "status": lease.state, "owner": lease.owner, "lease_id": lease.lease_id,
        "coordination_epoch": lease.coordination_epoch, "fence_token": lease.fence_token,
        "devices": list(lease.allowed_phy_ids), "ports": list(lease.service_ports),
        "submission_state": lease.submission_state, "receipt_unconfirmed": lease.receipt_unconfirmed,
        "resources_released": lease.resources_released,
    }


def _parse_devices(text):
    from mindie_agent.coord.npu_smi_parser import parse_npu_smi

    if not any(token in text.lower() for token in ("no running processes", "process id", "process name")):
        raise RuntimeError("missing NPU process visibility")
    return [
        {
            "phy_id": row.phy_id, "hbm_used_mb": row.hbm_used_mb, "hbm_total_mb": row.hbm_total_mb,
            "vram_free_observed": row.vram_free_observed, "aicore_percent": row.aicore_util_pct,
            "pids": [proc.pid for proc in row.processes],
        }
        for row in parse_npu_smi(text)
    ]


def _child(request):
    action = request["action"]
    if action not in {"coordinator", "host_observation", "container_id", "metadata"}:
        raise ValueError("unsupported component adapter action")
    root = Path(request["agent_root"]).resolve(strict=True)
    sys.path.insert(0, str(root))
    import mindie_agent
    from mindie_agent.coord.api import MachineRecord
    from mindie_agent.coord.host_queue_client import HostQueueClient, HostQueueError
    from mindie_agent.core.api import Deadline
    from mindie_agent.remote.api import TargetSpec
    from mindie_agent.remote.ops_exec import run_remote_python_json

    if Path(mindie_agent.__file__).resolve() != root / "mindie_agent" / "__init__.py":
        raise ValueError("unexpected SDK import origin")
    if action == "metadata":
        return {"package": "mindie-agent", "origin": str(root)}
    user, host = request["host"].split("@", 1)
    if action == "coordinator":
        machine = MachineRecord(alias=host, ssh_host=host, ssh_user=user, ssh_port=22)
        try:
            return _lease_call(HostQueueClient(), machine, request["request"])
        except HostQueueError as error:
            return {"component_error": {
                "message": str(error), "submission_state": error.details.get("submission_state"),
            }}
    result = run_remote_python_json(
        TargetSpec(host=host, user=user, port=22),
        HOST_OBSERVATION if action == "host_observation" else CONTAINER_ID,
        request["payload"], deadline=Deadline.from_timeout(40),
    )
    if action == "host_observation":
        result["devices"] = _parse_devices(result.pop("npu_smi"))
    return result


def physical_observation(rows, devices, owned_pids, memory_limit, *, idle, live_pids):
    """Validate physical die identity and reject missing, foreign or unaccounted occupancy."""
    physical = {}
    for row in rows:
        phy = row["phy_id"]
        if type(phy) is not int or phy < 0 or phy in physical:
            raise ValueError("ambiguous physical chip mapping")
        physical[phy] = row
    selected = {}
    for device in devices:
        if device not in physical:
            raise RuntimeError(f"physical NPU {device} was not observed")
        row = physical[device]
        used, total = row["hbm_used_mb"], row["hbm_total_mb"]
        if (
            row["vram_free_observed"] is not True or type(used) is not int
            or type(total) is not int or total <= 0 or not 0 <= used <= total
        ):
            raise ValueError(f"NPU {device} has missing HBM telemetry")
        aicore = row["aicore_percent"]
        if type(aicore) not in (int, float) or not 0 <= aicore <= 100:
            raise ValueError(f"NPU {device} has missing or invalid AICore telemetry")
        pids = set(row["pids"])
        if any(type(pid) is not int or pid <= 0 for pid in pids):
            raise ValueError("invalid process visibility")
        if not pids <= set(live_pids):
            raise RuntimeError(f"NPU {device} process ownership vanished during sample")
        foreign = sorted(pids - set(owned_pids))
        if (
            foreign or (idle and (pids or aicore > 0))
            or (not pids and (used >= memory_limit or aicore > 0))
        ):
            raise RuntimeError(f"NPU {device} is occupied or unaccounted: foreign_pids={foreign}")
        selected[str(device)] = dict(
            used_mb=used, aicore_percent=aicore, pids=sorted(pids), foreign_pids=foreign
        )
    return selected


class ComponentRuntime:
    def __init__(self, config, host, trial_id, container, devices, memory_limit, artifact_dir):
        self.config, self.host = config, host
        self.trial_id, self.container, self.devices = trial_id, container, list(devices)
        self.memory_limit, self.artifact_dir = memory_limit, artifact_dir
        self.marker = uuid.uuid4().hex
        self.trace_id = uuid.uuid4().hex
        self.ports = [config.master_port, config.hccl_port]
        self.owner = f"mindie-bench.{self.trace_id}"
        self.generation = None
        self.unknown = False
        self.failure = self.monitor = self.owner_identity = None
        self.stop = threading.Event()
        self.journal_lock = threading.Lock()
        if not artifact_dir or host.count("@") != 1 or not all(host.split("@")):
            raise ValueError("unified runtime requires private artifacts and an explicit user@host")
        if not Path(config.python).is_absolute() or not Path(config.python).is_file():
            raise ValueError("unified runtime requires an absolute Python executable")
        if not Path(config.agent_root).is_absolute() or not Path(config.agent_root).is_dir():
            raise ValueError("unified runtime requires an absolute agent_root")

    def _journal(self, event, **facts):
        row = dict(event=event, monotonic_sec=time.monotonic(), trace_id=self.trace_id, **facts)
        with self.journal_lock:
            with (self.artifact_dir / "component_runtime.jsonl").open(
                "a", encoding="utf-8", newline="\n"
            ) as stream:
                stream.write(json.dumps(row, sort_keys=True) + "\n")

    def _call(self, action, **payload):
        if threading.current_thread() is self.monitor and self.stop.is_set():
            raise _MonitorStopped()
        from mindie_bench.runner.host_platform import subprocess_window_kwargs
        from mindie_bench.runner.termination import spawn_owned_popen, terminate_process_group

        request = dict(
            action=action,
            agent_root=self.config.agent_root, host=self.host,
            **payload,
        )
        close_owner = lambda: None  # noqa: E731
        process = None
        primary = None
        try:
            process, close_owner = spawn_owned_popen(
                [
                    self.config.python,
                    "-I",
                    "-B",
                    str(Path(__file__).resolve()),
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                **subprocess_window_kwargs(),
                env={
                    **{
                        key: val for key, val in os.environ.items()
                        if key.upper() in {
                            "HOME", "USER", "PATH", "LANG", "LC_ALL", "TMPDIR", "TEMP", "TMP",
                            "SSH_AUTH_SOCK", "SYSTEMROOT", "USERPROFILE", "WINDIR", "PATHEXT",
                        }
                    },
                    "MINDIE_DATA_HOME": str(self.artifact_dir / "controller-data"),
                    "MINDIE_CONFIG_HOME": str(self.artifact_dir / "controller-config"),
                    "MINDIE_DIAGNOSTICS_ROOT": str(self.artifact_dir / "controller-diagnostics"),
                },
            )
            stdout, stderr = process.communicate(json.dumps(request).encode(), timeout=60)
            if len(stdout) > 8 * 1024 * 1024 or len(stderr) > 1024 * 1024:
                raise RuntimeError("component result exceeded the evidence bound")
            if process.returncode:
                raise RuntimeError(
                    f"MindIE-Agent/{action} exited {process.returncode}: "
                    + stderr.decode(errors="replace")
                )
            result = json.loads(stdout)
            if not isinstance(result, dict):
                raise ValueError("component adapter returned a non-object")
            if "component_error" in result:
                raise ComponentCallError(result["component_error"])
            return result
        except BaseException as exc:
            primary = exc
            raise
        finally:
            close_owner()
            if process:
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    try:
                        terminate_process_group(process, term_wait=0, kill_wait=5)
                    except BaseException as cleanup:
                        if primary is not None:
                            primary.add_note(f"component helper cleanup also failed: {cleanup}")
                        else:
                            raise RuntimeError(
                                f"component helper cleanup failed: {cleanup}"
                            ) from cleanup

    def _authority(self, action, **fields):
        mutation = action != "observe_lease"
        if mutation and self.unknown:
            raise RuntimeError("unconfirmed lease mutation requires read-only reconciliation")
        if action == "submit_acquire" and self.generation is not None:
            raise RuntimeError("an active lease is already bound to this slot")
        request = dict(action=action, **(self.generation or {}), **fields)
        self._journal("coordinator_request", request=request)
        try:
            response = self._call("coordinator", request=request)
            # Preserve even disputed generation IDs in the private journal for read-only
            # reconciliation. Never promote uncertain responses to mutation authority.
            self._journal("coordinator_response", action=action, response=response)
            generation = {
                key: response[key] for key in ("lease_id", "coordination_epoch", "fence_token")
            }
            if (
                response["schema_version"] != "mindie-lease-receipt/1" or response["mode"] != "exclusive"
                or response["host_alias"] != self.host.split("@", 1)[1] or response["container"] != self.container
                or response["submission_state"] != "confirmed" or response["receipt_unconfirmed"] is not False
                or response["owner"] != self.owner
                or any(not isinstance(value, str) or not value.strip()
                       for value in (generation["lease_id"], generation["coordination_epoch"]))
                or type(generation["fence_token"]) is not int
                or generation["fence_token"] <= 0
                or (self.generation is not None and generation != self.generation)
            ):
                raise RuntimeError("unconfirmed or mismatched lease generation")
            if action == "release":
                if response["status"] != "released" or response["resources_released"] is not True:
                    raise RuntimeError("lease release was not confirmed")
                self.generation = None
            elif (
                response["status"] != "active" or response["resources_released"] is not False
                or response["devices"] != self.devices or response["ports"] != self.ports
                or any(type(n) is not int for n in (*response["devices"], *response["ports"]))
            ):
                raise RuntimeError("lease does not cover the requested devices and service ports")
            if action == "submit_acquire":
                self.generation = generation
            return response
        except _MonitorStopped:
            raise
        except Exception as exc:
            if mutation and getattr(exc, "submission_state", None) != "not_sent":
                self.unknown = True
            self._journal("coordinator_error", action=action, unknown=self.unknown, error=str(exc))
            raise

    def _heartbeat(self):
        try:
            self._authority("heartbeat", ttl=self.config.heartbeat_ttl_seconds)
        except ComponentCallError as error:
            if error.submission_state != "not_sent":
                raise
            self._authority("observe_lease")
            self._journal("heartbeat_reconciled", generation=self.generation)

    def acquire(self):
        from mindie_bench.runner.host_platform import subprocess_window_kwargs, which_native

        def git(*args):
            return subprocess.run(
                [which_native("git") or "git", "-C", self.config.agent_root, *args],
                timeout=15, check=True, text=True, capture_output=True, **subprocess_window_kwargs(),
            ).stdout.strip()

        if git("rev-parse", "HEAD") != self.config.revision or git("status", "--porcelain"):
            raise ValueError("controller SDK checkout does not match its clean pinned revision")
        actual = self._call("metadata")
        actual["revision"] = self.config.revision
        self._journal("component_provenance", component="mindie-agent", actual=actual)
        self.observe("admission", idle=True)
        self._authority(
            "submit_acquire", owner=self.owner, devices=self.devices, ports=self.ports,
            ttl=self.config.heartbeat_ttl_seconds, container=self.container,
        )
        return {
            "MASTER_PORT": str(self.ports[0]),
            "HCCL_IF_BASE_PORT": str(self.ports[1]),
            "REMOTE_DEV_JOB_TOKEN": self.marker,
        }

    def activate(self, receipt, on_failure):
        guard = receipt.get("process_guard")
        if (
            self.generation is None or not isinstance(guard, dict)
            or guard.get("marker") != self.marker or guard.get("boot_id") != receipt.get("boot_id")
            or not receipt.get("boot_id") or guard.get("retain_until_release") is not True
            or type(receipt.get("pid")) is not int or receipt["pid"] < 1
            or not str(receipt.get("start_ticks")).isdigit() or not receipt.get("pid_namespace")
        ):
            raise RuntimeError("slot owner does not match the ready worker")
        binding = self._call("container_id", payload=dict(container=self.container, receipt=receipt))
        pid = binding["host_pid"]
        if type(pid) is not int or pid <= 0 or not binding.get("container_id"):
            raise RuntimeError("missing immutable container and host owner")
        self.owner_identity = dict(
            pid=pid, boot_id=receipt["boot_id"], start_ticks=receipt["start_ticks"],
            pid_namespace=receipt["pid_namespace"],
        )
        self._authority("anchor", process_anchor={
            "host_pid": pid, "start_ticks": int(receipt["start_ticks"]), "boot_id": receipt["boot_id"],
        })
        self._journal("lease_anchor", binding=binding, owner=self.owner_identity)

        def watch():
            while not self.stop.wait(self.config.heartbeat_interval_seconds):
                try:
                    self._heartbeat()
                    self.observe("active", idle=False)
                except _MonitorStopped:
                    return
                except Exception as exc:
                    self.failure = str(exc)
                    self._journal("monitor_failed", error=self.failure, unknown=self.unknown)
                    on_failure()
                    return

        self.monitor = threading.Thread(target=watch, name="bench-component-monitor", daemon=True)
        self.monitor.start()

    def observe(self, phase, *, idle):
        start = time.monotonic()
        try:
            if not idle and not self.owner_identity:
                raise RuntimeError("active observation requires a bound slot owner")
            observed = self._call(
                "host_observation", payload=dict(owner=self.owner_identity, require_owner=not idle)
            )
            selected = physical_observation(
                observed["devices"], self.devices, observed["owned_pids"], self.memory_limit,
                idle=idle, live_pids=observed["live_pids"],
            )
        except Exception as exc:
            self._journal("npu_observation_rejected", phase=phase, error=str(exc))
            raise
        self._journal(
            "npu_observation", phase=phase, observed_at=observed["observed_at"],
            selected_devices=selected, elapsed_sec=time.monotonic() - start,
        )

    def assert_healthy(self):
        if self.failure or self.unknown:
            raise RuntimeError(f"lease/observation failed: {self.failure or 'unknown mutation'}")

    def stop_monitor(self):
        self.stop.set()
        if self.monitor:
            self.monitor.join(timeout=75)
            if self.monitor.is_alive():
                raise RuntimeError("component monitor did not settle. Lease retained")

    def finish(self, *, cleanup_confirmed):
        self.stop_monitor()
        if not cleanup_confirmed:
            self._journal("lease_retained", reason="remote namespace cleanup is unconfirmed")
            raise RuntimeError("remote cleanup unconfirmed. Coordinator lease retained")
        if self.unknown:
            if self.generation:
                self._authority("observe_lease")
            raise RuntimeError("lease mutation outcome unknown. Reconcile without replay")
        if not self.generation:
            return
        try:
            self.observe("release_preflight", idle=True)
        finally:
            self._authority("release")
        self.assert_healthy()


if __name__ == "__main__":
    print(json.dumps(_child(json.load(sys.stdin))))
