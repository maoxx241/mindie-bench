import io
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from mindie_bench.integrations import component_runtime as component_runtime_module
from mindie_bench.integrations.component_runtime import (
    HOST_OBSERVATION,
    ComponentCallError,
    ComponentRuntime,
    physical_observation,
)
from mindie_bench.models import UnifiedRuntime
from mindie_bench.runner.remote_slot import WORKER, RemoteSlot


def runtime(tmp_path, *, root=None, revision="a" * 40):
    return ComponentRuntime(
        UnifiedRuntime(
            python=sys.executable, agent_root=str(root or tmp_path), revision=revision,
            master_port=30000, hccl_port=31000,
        ),
        "user@fixture", "owned-slot", "owned-container", [8], 3600, tmp_path,
    )


def telemetry(phy=8, *, pids=None, used=3000, util=0):
    return dict(phy_id=phy, hbm_used_mb=used, hbm_total_mb=65536, aicore_percent=util,
                vram_free_observed=True, pids=pids or [])


def test_physical_chip_join_does_not_confuse_card_id_or_adjacent_workload():
    rows = [telemetry(), telemetry(9, pids=[99], used=50000)]
    observed = physical_observation(rows, [8], [], 3600, idle=True, live_pids=[99])
    assert observed == {"8": {"used_mb": 3000, "aicore_percent": 0, "pids": [], "foreign_pids": []}}
    with pytest.raises(RuntimeError, match="not observed"):
        physical_observation(rows, [4], [], 3600, idle=True, live_pids=[99])
    with pytest.raises(ValueError, match="ambiguous"):
        physical_observation(rows + [telemetry()], [8], [], 3600, idle=True, live_pids=[99])


@pytest.mark.parametrize("field,value", [
    ("hbm_used_mb", -1), ("hbm_total_mb", 0), ("vram_free_observed", False),
    ("aicore_percent", None), ("aicore_percent", 101), ("pids", [False]),
])
def test_physical_observation_requires_measured_values(field, value):
    with pytest.raises(ValueError):
        physical_observation([telemetry() | {field: value}], [8], [], 3600, idle=True, live_pids=[])


def test_foreign_busy_unaccounted_or_vanished_process_never_becomes_idle():
    rows = [telemetry(pids=[42], used=65000, util=99)]
    physical_observation(rows, [8], [42], 3600, idle=False, live_pids=[42])
    with pytest.raises(RuntimeError, match="occupied"):
        physical_observation(rows, [8], [], 3600, idle=False, live_pids=[42])
    with pytest.raises(RuntimeError, match="occupied"):
        physical_observation(rows, [8], [42], 3600, idle=True, live_pids=[42])
    with pytest.raises(RuntimeError, match="vanished"):
        physical_observation(rows, [8], [42], 3600, idle=False, live_pids=[])
    for row in (telemetry(used=65000), telemetry(util=2)):
        with pytest.raises(RuntimeError, match="unaccounted"):
            physical_observation([row], [8], [], 3600, idle=True, live_pids=[])


def test_namespace_ownership_survives_job_env_changes_but_not_pid_reuse(tmp_path, monkeypatch, capsys):
    import pathlib

    proc = tmp_path / "proc"
    boot = proc / "sys/kernel/random/boot_id"
    boot.parent.mkdir(parents=True)
    boot.write_text("boot")

    def process(pid, ticks, namespace):
        root = proc / str(pid)
        (root / "ns").mkdir(parents=True, exist_ok=True)
        (root / "stat").write_text(f"{pid} (worker) " + " ".join(["S", *["0"] * 18, str(ticks)]))
        link = root / "ns/pid"
        if link.is_symlink():
            link.unlink()
        link.symlink_to(namespace)

    process(1, 100, "pid:[55]")
    process(2, 200, "pid:[55]")  # No environment file: token equality cannot identify this child.
    process(3, 300, "pid:[66]")
    process(4, 400, "pid:[55]")
    original = pathlib.Path

    def run(*args, **kwargs):
        process(4, 401, "pid:[66]")
        return SimpleNamespace(returncode=0, stdout="actual-parser-input", stderr="")

    with monkeypatch.context() as changes:
        changes.setattr(
            pathlib,
            "Path",
            lambda value: (
                proc
                if value == "/proc"
                else boot
                if value == "/proc/sys/kernel/random/boot_id"
                else original(value)
            ),
        )
        changes.setattr(subprocess, "run", run)
        changes.setattr(
            sys,
            "stdin",
            io.StringIO(
                json.dumps(
                    {
                        "owner": {
                            "pid": 1,
                            "start_ticks": "100",
                            "boot_id": "boot",
                            "pid_namespace": "pid:[55]",
                        },
                        "require_owner": True,
                    }
                )
            ),
        )
        exec(compile(HOST_OBSERVATION, "actual-host-observation", "exec"), {})
    observed = json.loads(capsys.readouterr().out)
    assert observed["owned_pids"] == [1, 2]
    assert observed["live_pids"] == [1, 2, 3, 4]



def fake_controller(subject, monkeypatch, calls):
    grant = {
        "mode": "exclusive", "host_alias": "fixture", "container": subject.container,
        "schema_version": "mindie-lease-receipt/1",
        "owner": subject.owner, "lease_id": "lease-1", "coordination_epoch": "epoch",
        "fence_token": 7, "devices": subject.devices, "ports": subject.ports, "status": "active",
        "submission_state": "confirmed", "receipt_unconfirmed": False, "resources_released": False,
    }

    def call(action, **payload):
        if action == "host_observation":
            return dict(devices=[telemetry()], owned_pids=[], live_pids=[], observed_at=0.5)
        if action == "container_id":
            return dict(container_id="c" * 64, host_pid=200)
        assert action == "coordinator"
        request = payload["request"]
        calls.append(request)
        if request["action"] == "release":
            return dict(grant, status="released", resources_released=True, ports=[])
        return dict(grant)

    monkeypatch.setattr(subject, "_call", call)
    return grant


def test_single_device_and_port_lease_anchored_to_an_exact_ready_worker(tmp_path, monkeypatch):
    subject = runtime(tmp_path)
    calls = []
    fake_controller(subject, monkeypatch, calls)
    subject._authority("submit_acquire")
    with pytest.raises(RuntimeError, match="already bound"):
        subject._authority("submit_acquire")
    with pytest.raises(RuntimeError, match="owner"):
        subject.activate({"process_guard": {"marker": "someone-else"}}, lambda: None)
    receipt = dict(
        pid=1, start_ticks="12345", boot_id="boot", pid_namespace="pid:[55]",
        process_guard=dict(marker=subject.marker, boot_id="boot", retain_until_release=True),
    )
    subject.activate(receipt, lambda: None)
    subject.finish(cleanup_confirmed=True)
    subject.finish(cleanup_confirmed=True)
    assert subject.generation is None
    assert [c["action"] for c in calls] == ["submit_acquire", "anchor", "release"]
    assert calls[1]["process_anchor"] == dict(host_pid=200, start_ticks=12345, boot_id="boot")
    assert all(c["fence_token"] == 7 and c["lease_id"] == "lease-1" for c in calls[1:])


@pytest.mark.parametrize("field,value", [
    ("schema_version", "unsupported"), ("mode", "shared"), ("host_alias", "other-host"),
    ("container", "wrong"), ("lease_id", 2), ("coordination_epoch", True), ("devices", [8.0]),
    ("submission_state", "uncertain"), ("receipt_unconfirmed", True), ("fence_token", 0),
    ("devices", [9]), ("ports", [30000, 32000]), ("owner", "other"), ("status", "queued"),
])
def test_mismatched_admission_never_replays_or_releases_unconfirmed_resources(
    tmp_path, monkeypatch, field, value
):
    subject, calls = runtime(tmp_path), []
    grant = fake_controller(subject, monkeypatch, calls)
    grant[field] = value
    with pytest.raises(RuntimeError):
        subject._authority("submit_acquire")
    assert subject.unknown
    rows = [json.loads(line) for line in (tmp_path / "component_runtime.jsonl").read_text().splitlines()]
    assert rows[1]["response"] == grant and rows[-1]["unknown"] is True
    with pytest.raises(RuntimeError):
        subject.finish(cleanup_confirmed=True)
    assert [item["action"] for item in calls] == ["submit_acquire"]


@pytest.mark.parametrize("sent,changed", [(False, False), (False, True), (True, False)])
def test_heartbeat_reconciles_only_not_sent_and_same_live_generation(tmp_path, monkeypatch, sent, changed):
    subject, calls = runtime(tmp_path), []
    grant = fake_controller(subject, monkeypatch, calls)
    subject._authority("submit_acquire")
    call = subject._call

    def fail(action, **payload):
        if payload["request"]["action"] == "heartbeat":
            calls.append(payload["request"])
            raise ComponentCallError(dict(message="disconnected",
                                          submission_state="uncertain" if sent else "not_sent"))
        return call(action, **payload)

    monkeypatch.setattr(subject, "_call", fail)
    if changed:
        grant["fence_token"] += 1
    if changed or sent:
        with pytest.raises(RuntimeError):
            subject._heartbeat()
    else:
        subject._heartbeat()
    assert subject.unknown == sent
    assert [c["action"] for c in calls] == ["submit_acquire", "heartbeat"] + (
        [] if sent else ["observe_lease"]
    )


def test_unknown_cleanup_retains_lease_and_foreign_occupancy_is_not_erased(tmp_path, monkeypatch):
    subject, calls = runtime(tmp_path), []
    fake_controller(subject, monkeypatch, calls)
    subject._authority("submit_acquire")
    with pytest.raises(RuntimeError, match="cleanup unconfirmed"):
        subject.finish(cleanup_confirmed=False)
    assert len(calls) == 1

    def occupied(*args, **kwargs):
        raise RuntimeError("foreign occupancy")

    monkeypatch.setattr(subject, "observe", occupied)
    with pytest.raises(RuntimeError, match="foreign occupancy"):
        subject.finish(cleanup_confirmed=True)
    assert calls[-1]["action"] == "release"


def test_real_helper_pipe_preserves_not_sent_failure(tmp_path, monkeypatch):
    subject = runtime(tmp_path)
    helper = tmp_path / "component_error.py"
    helper.write_text(
        "import json\nprint(json.dumps({'component_error': {"
        "'message': 'SSH RPC unavailable; request was not sent', "
        "'category': 'connection_unavailable', 'submission_state': 'not_sent', "
        "'retryable': True}}))\n"
    )
    start = subprocess.Popen

    monkeypatch.setenv("FAKE_MODEL_KEY", "not-for-coordinator")

    def launch(command, **kwargs):
        assert "FAKE_MODEL_KEY" not in kwargs["env"]
        return start([*command[:-1], str(helper)], **kwargs)

    monkeypatch.setattr(subprocess, "Popen", launch)
    with pytest.raises(ComponentCallError) as error:
        subject._authority("heartbeat", ttl=180)
    assert error.value.submission_state == "not_sent"
    assert not subject.unknown


def test_acknowledged_helper_cleanup_uses_owner_pipe_without_signalling_a_reaped_group(
    tmp_path, monkeypatch
):
    import os

    subject = runtime(tmp_path)
    process = SimpleNamespace(
        pid=12345,
        returncode=0,
        communicate=lambda data, timeout: (b'{"acknowledged":true}', b""),
        wait=lambda timeout: 0,
    )
    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: process)

    def forbidden_signal(*args):
        raise PermissionError("macOS reaped process-group signal denied")

    monkeypatch.setattr(os, "killpg", forbidden_signal, raising=False)
    assert subject._call("metadata") == {"acknowledged": True}


def test_slot_cache_directories_are_absolute_distinct_and_inherited(case, monkeypatch):
    commands = []
    monkeypatch.setattr(
        subprocess,
        "Popen",
        lambda command, **kwargs: commands.append(command) or SimpleNamespace(stdin=io.BytesIO()),
    )
    slots = []
    for name in ["slot-one", "slot-two"]:
        config = SimpleNamespace(
            slots_root="/owned/slots",
            runtime_read_paths=[],
            repo_path="/repo",
            probe_command=["probe"],
            host="host",
            container="container",
            memory_limit_mb=3600,
        )
        slot = RemoteSlot(config, case["spec"].environment["l2"], name, [8], 1)
        monkeypatch.setattr(slot, "_read", lambda timeout: {"ready": True})
        monkeypatch.setattr(slot, "probe", lambda: {})
        slot.prepare()
        slots.append(slot)
    for key in ["ASCEND_CACHE_PATH", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR"]:
        assert slots[0].slot_environment[key] != slots[1].slot_environment[key]
        for slot, command in zip(slots, commands, strict=True):
            assert slot.slot_environment[key].startswith(slot.path + "/.bench-home/")
            assert f"export {key}=" in command[-1]
            assert slot.slot_environment[key] in command[-1]
    assert slots[0].slot_environment["TMPDIR"] != slots[1].slot_environment["TMPDIR"]
    assert slots[0].tmpdir_backing != slots[1].tmpdir_backing
    for slot, command in zip(slots, commands, strict=True):
        assert slot.tmpdir_backing.startswith(slot.path + "/.bench-home/")
        assert "--bind " + slot.tmpdir_backing + " " + slot.slot_environment["TMPDIR"] in command[-1]


def test_long_trial_tmpdir_leaves_room_for_native_unix_socket_uuid(case, monkeypatch):
    commands = []
    monkeypatch.setattr(
        subprocess,
        "Popen",
        lambda command, **kwargs: commands.append(command) or SimpleNamespace(stdin=io.BytesIO()),
    )
    config = SimpleNamespace(
        slots_root="/bench/slots-deployment-config-migration",
        runtime_read_paths=[],
        repo_path="/repo",
        probe_command=["probe"],
        host="host",
        container="container",
        memory_limit_mb=3600,
    )
    slot = RemoteSlot(config, case["spec"].environment["l2"], "trial-" + "x" * 96, [8], 1)
    monkeypatch.setattr(slot, "_read", lambda timeout: {"ready": True})
    monkeypatch.setattr(slot, "probe", lambda: {})
    slot.prepare()
    # vLLM's native TP MessageQueue appends a UUID; sockaddr_un has a fixed bound.
    ipc_path = slot.slot_environment["TMPDIR"] + "/" + "a" * 36
    assert len(ipc_path.encode()) < 104


def test_verifier_environment_is_literal_and_cannot_replace_slot_isolation(case, monkeypatch, tmp_path):
    import base64
    import shlex

    config = SimpleNamespace(slots_root="/owned/slots")
    slot = RemoteSlot(config, case["spec"].environment["l2"], "owned-env", [8], 1)
    marker = tmp_path / "must-not-be-created"
    value = f"$(touch {shlex.quote(str(marker))}); 'literal'\nnonce"

    def execute(command, stdin_b64):
        from mindie_bench.runner.host_platform import resolve_git_bash, subprocess_window_kwargs

        argv = shlex.split(command)
        run_env = dict(os.environ)
        if os.name == "nt":
            bash_bin = Path(resolve_git_bash(run_env)).resolve()
            usr_bin = bash_bin.parent.parent / "usr" / "bin"
            extra = [str(bash_bin.parent)] + ([str(usr_bin)] if usr_bin.is_dir() else [])
            run_env["PATH"] = os.pathsep.join([*extra, run_env.get("PATH", "")])
            if argv and argv[0] == "env" and (usr_bin / "env.exe").is_file():
                argv[0] = str(usr_bin / "env.exe")
        result = subprocess.run(
            argv,
            input=base64.b64decode(stdin_b64),
            env=run_env,
            capture_output=True,
            check=True,
            **subprocess_window_kwargs(),
        )
        return result.stdout

    monkeypatch.setattr(slot, "execute", execute)
    observed = slot.verify(b"printf '%s' \"$BENCH_NONCE\"", env={"BENCH_NONCE": value})
    assert observed.decode() == value and not marker.exists()
    for env in [
        {"MASTER_PORT": "40000"},
        {"TMPDIR": "/someone-else"},
        {"BAD-NAME": "nonce"},
        {"BENCH_NONCE": "nul\0"},
    ]:
        with pytest.raises(ValueError, match="invalid verifier environment"):
            slot.verify(b"exit 0", env=env)


def test_judge_deadline_is_per_request_and_does_not_expand_or_mutate_business_budget(case, monkeypatch):
    slot = RemoteSlot(
        SimpleNamespace(slots_root="/owned/slots"),
        case["spec"].environment["l2"],
        "owned-deadline",
        [8],
        1200,
    )
    received = []
    monkeypatch.setattr(
        slot,
        "_request",
        lambda request, timeout: received.append((request, timeout)) or {"exit_code": 0},
    )
    slot.verify(b"exit 0", env={"BENCH_NONCE": "literal"}, timeout=240)
    assert received[-1][0]["timeout"] == 240
    assert received[-1][1] == 265
    assert slot.timeout == 1200
    slot.execute("business")
    assert received[-1][0]["timeout"] == 1200
    assert len(received) == 2


@pytest.mark.skipif(sys.platform != "linux", reason="actual remote worker uses Linux /proc")
def test_worker_guard_receipt_is_actual_process_identity_without_npu(tmp_path):
    # A short local owned subprocess exercises the same worker startup, no SSH.
    import os
    import signal

    marker = "a" * 32
    process = subprocess.Popen(
        [sys.executable, "-I", "-B", "-u", "-c", WORKER],
        env={**os.environ, "MINDIE_BENCH_COMPONENT_GUARD": "1", "REMOTE_DEV_JOB_TOKEN": marker},
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    try:
        value = json.loads(process.stdout.readline())
        owner = value["owner_receipt"]
        assert value["ready"] is True and owner["pid"] == process.pid
        assert owner["start_ticks"].isdigit()
        assert owner["process_guard"] == {
            "marker": marker,
            "boot_id": owner["boot_id"],
            "retain_until_release": True,
        }
    finally:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=5)
        for stream in [process.stdin, process.stdout, process.stderr]:
            stream.close()


def test_component_helper_loads_under_an_interpreter_without_mindie_bench():
    helper = Path(component_runtime_module.__file__).resolve()
    proc = subprocess.run(
        [sys.executable, "-S", "-B", str(helper)],
        input=b'{"action":"unsupported","source_paths":[]}',
        capture_output=True,
        timeout=10,
    )
    assert b"No module named 'mindie_bench'" not in proc.stderr
    assert proc.returncode != 0
    assert b"unsupported component adapter action" in proc.stderr


def test_real_unified_queue_grant_observe_and_release_with_synthetic_telemetry(tmp_path, monkeypatch):
    """Use the SDK's local queue transport. Never run SSH, npu-smi or a device command."""
    checkout = os.environ.get("MINDIE_BENCH_TEST_AGENT_ROOT")
    if not checkout:
        pytest.skip("Set MINDIE_BENCH_TEST_AGENT_ROOT to a local MindIE-Agent checkout")
    root = Path(checkout).resolve(strict=True)
    monkeypatch.syspath_prepend(str(root))
    monkeypatch.setenv("MINDIE_DATA_HOME", str(tmp_path / "agent-data"))
    monkeypatch.setenv("MINDIE_CONFIG_HOME", str(tmp_path / "agent-config"))
    monkeypatch.setenv("MINDIE_OFFLINE", "1")
    from mindie_agent.coord.api import MachineRecord
    from mindie_agent.coord.host_queue_client import HostQueueClient, LocalHostQueueTransport

    text = """\
+--------------------------------------------------------------------------------------+
| NPU   Name          | Health  | Power(W)   Temp(C)       Hugepages-Usage(page)       |
| Chip                | Bus-Id  | AICore(%)  Memory-Usage(MB)    HBM-Usage(MB)          |
+=====================+=========+======================================================+
| 0     910B2         | OK      | 70.0       42           0 / 0                       |
| 0                   | 0000:C4:00.0 | 0      128 / 32768        128 / 65536           |
+=====================+=========+======================================================+
| No running processes found in NPU 0                                                  |
+======================================================================================+
"""
    [device] = component_runtime_module._parse_devices(text)
    assert device == telemetry(0, used=128)
    with pytest.raises(RuntimeError, match="process visibility"):
        component_runtime_module._parse_devices(text.split("No running")[0])
    revision = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    runtime_config = UnifiedRuntime(
        python=sys.executable, agent_root=str(root), revision=revision, master_port=30001, hccl_port=31001,
    )
    subject = ComponentRuntime(runtime_config, "user@fixture", "trial", "owned-container", [0], 500, tmp_path)
    path = tmp_path / "queue"
    path.mkdir()
    client = HostQueueClient(
        transport=LocalHostQueueTransport(
            test_hooks={
                "_test_npu_smi_text": text, "_test_listening_ports": [],
                "_test_proc_root": str(tmp_path / "proc"), "_test_boot_id": "synthetic-boot",
            },
            python_executable=sys.executable,
        ),
        host_state_dir=str(path), data_home=tmp_path / "leases",
    )
    machine = MachineRecord(alias="fixture", ssh_host="192.0.2.42", ssh_user="user")
    original = subject._call

    def local_only(action, **payload):
        if action == "metadata":
            return original(action)
        if action == "host_observation":
            return dict(devices=[device], owned_pids=[], live_pids=[], observed_at=1.0)
        assert action == "coordinator"
        return component_runtime_module._lease_call(client, machine, payload["request"])

    monkeypatch.setattr(subject, "_call", local_only)
    grants = subject.acquire()
    assert grants["MASTER_PORT"] == "30001" and grants["HCCL_IF_BASE_PORT"] == "31001"
    assert subject.generation["fence_token"] > 0
    subject._authority("anchor", process_anchor=dict(host_pid=200, start_ticks=123, boot_id="synthetic-boot"))
    subject._heartbeat()
    observed = subject._authority("observe_lease")
    assert observed["devices"] == [0] and observed["ports"] == [30001, 31001]
    subject.finish(cleanup_confirmed=True)
    [status] = client.status(machine, lease_id=observed["lease_id"])["leases"]
    assert status["state"] == "released"
