"""Exercise only the unified generated plugin, including both stdio framings."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import pytest

from mindie_bench.cli import main
from mindie_bench.host_acceptance import build_sandbox_env
from mindie_bench.host_acceptance.manifests import MCPServerSpec
from mindie_bench.host_acceptance.mcp_wire import MCPProtocolError, MCPWireSession
from mindie_bench.host_acceptance.source import CATALOGS, plugin_path, source_acceptance
from mindie_bench.io import read_json, write_json

SERVER = r'''
import json, sys
from pathlib import Path

host, surface = sys.argv[-1], sys.argv[-3]
file = Path(__file__).with_name("catalog.json")
catalog, fault = json.loads(file.read_text())
kb = {"kb_query", "kb_explain"}
names = set(catalog[host])
if surface == "remote": names -= kb
if surface == "kb": names = kb
if fault == "extra": names.add("other_server")
ref = "mindie://runtime/graph/unit-graph@1"
parent = "mindie://runtime/graph/unit-capture@2"
snapshot = "sha256:" + "a" * 64
explains = 0
src, dst = sys.stdin.buffer, sys.stdout.buffer
while line := src.readline():
    framed = line.startswith(b"Content-Length:")
    if framed:
        assert src.readline().strip() == b""
        line = src.read(int(line.split(b":")[1]))
    req = json.loads(line)
    if "id" not in req:
        assert req["method"] == "notifications/initialized"
        continue
    name = req["method"]
    result = {}
    if name == "initialize":
        result = {"serverInfo":{"name":"mindie-agent","hostId":host}}
    elif name == "tools/list":
        result = {"tools":[{"name": n} for n in sorted(names)]}
        if fault == "paged": result["nextCursor"] = "later"
    elif name == "tools/call":
        op, inputs = req["params"]["name"], req["params"]["arguments"]
        if op not in names:
            result = {"isError":True}
            data = {"error_code":"unknown_tool","effect_state":"applied" if fault == "leak" else "not_applied"}
        else:
            result = {"isError":False}
            data = {"schema": f"mindie-kb-{op[3:]}-result/3", "op_id":f"op_{req['id']}",
                    "effect_state":"completed", "usage":{"snapshot_digest":snapshot,"estimated_tokens":0}}
            if op == "kb_query":
                assert inputs["navigation_only"] is True
                data.pop("usage")  # The default navigation-only response is compact.
                data["cards"] = [{"unit_id":"unit-graph","ref":ref}]
            elif op == "kb_explain":
                assert inputs == {"refs":[ref], "intent":"reference"}
                explains += 1
                assert explains <= (2 if fault == "prerequisite" else 1)
                data.update(units=[{"unit_id":"unit-graph","ref":ref if fault!="revision" else ref[:-1]+"2",
                                    "revision":1 if fault!="revision" else 2,"body":"verified body"}],ready_to_apply=False)
                if fault == "prerequisite":
                    data.update(intent="reference", matched_count=1, admitted_count=1, omitted_count=0,
                                budget_met=True, budget_excluded=[], requires=[], known_ref_hits=[parent])
                    if explains == 1:
                        dep = dict(unit_id="unit-capture", revision=2, ref=parent,
                                   body="Check the capture bucket.", ready_to_apply=False)
                        data.update(truncated=True, budget_met=False, budget_excluded=[ref],
                                    admitted_count=0, omitted_count=1, known_ref_hits=[], units=[], requires=[dep])
                if fault == "spill":
                    data.update(truncated=True, spill={"path":"/private/never-export"})
                    data["units"] = [{"ref":ref,"ready_to_apply":False}]
            else:
                raise AssertionError("unexpected active remote operation")
        if "usage" in data:
            while data["usage"]["estimated_tokens"] != (size := (len(json.dumps(data).encode()) + 3) // 4):
                data["usage"]["estimated_tokens"] = size
        result["content"] = [{"type":"text","text":json.dumps(data)}]
    else:
        assert name == "ping" and not framed
    payload = json.dumps({"jsonrpc":"2.0","id":req["id"],"result":result}).encode()
    dst.write((b"Content-Length: %d\r\n\r\n"%len(payload)+payload) if framed else payload + b"\n")
    dst.flush()
'''


def make_checkout(root: Path, fault: str = "", host: str = "codex") -> Path:
    plugin = plugin_path(root, host)
    for base in (root, plugin):
        skill = base / "skills/mindie-optimize/SKILL.md"
        skill.parent.mkdir(parents=True)
        skill.write_text("test skill")
    write_json(root / "corpora/corpus-manifest.json", {"format": "mindie-corpus/3"})
    package = root / "mindie_agent"
    package.mkdir()
    (package / "__init__.py").touch()
    (package / "__main__.py").write_text(SERVER, encoding="utf-8")
    write_json(package / "catalog.json", [{h: sorted(v) for h, v in CATALOGS.items()}, fault])
    spec = {
        "command": "${MINDIE_DATA_HOME}/current/mindie_shim.py",
        "args": ["mcp", "serve", "--surface", "all", "--host", host],
    }
    manifest, key = (".mcp.json", "mindie_agent") if host == "codex" else ("mcp_config.json", "mindie-agent")
    write_json(plugin / manifest, {"mcpServers": {key: spec}})
    return root


@pytest.mark.parametrize("host", ["codex", "agy"])
@pytest.mark.parametrize("fault,delivery", [("", "body"), ("spill", "preview"), ("prerequisite", "body")])
def test_unified_acceptance_covers_excluded_operations_and_delivered_revision(tmp_path, host, fault, delivery):
    root = make_checkout(tmp_path / "source", fault, host)
    output = tmp_path / "source-report.json"
    args = ["host-accept", "--agent-root", str(root), "--host", host, "--output", str(output)]
    assert main(args) == 0
    report = read_json(output)
    assert report["schema"] == "mindie-source-mcp/2"
    assert report["cleanup_warning"] == []
    for surface, expected in (("all", 11), ("remote", 9), ("kb", 2)):
        row = report["surfaces"][surface]
        assert len(row["tools"]) == expected
        assert set(row["rejected"]) == CATALOGS[host] - set(row["tools"])
        if surface != "remote":
            assert row["knowledge"]["delivery"] == delivery
        else:
            assert "knowledge" not in row
    assert "never-export" not in output.read_text()
    assert "unit-capture" not in output.read_text()
    assert main(args) == 2
    assert read_json(output) == report


@pytest.mark.parametrize("fault,match", [
    ("extra", "unexpected host or tools"), ("leak", "excluded tool reachable"),
    ("revision", "selected revision"), ("paged", "unverified tool page"),
])
def test_catalog_is_exact_and_no_other_revision_is_substituted(tmp_path, fault, match):
    with pytest.raises((MCPProtocolError, ValueError), match=match):
        source_acceptance(make_checkout(tmp_path / "src", fault), "codex")


@pytest.mark.parametrize("bad", [0, -1, float("inf"), float("nan")])
def test_unbounded_deadlines_rejected_before_launch(tmp_path, bad):
    with pytest.raises(ValueError, match="finite"):
        source_acceptance(tmp_path, "dsh", bad)


def test_sandbox_never_inherits_user_settings_or_auth(tmp_path, monkeypatch):
    for key in ("MINDIE_DATA_HOME", "OPENAI_API_KEY", "DSH_HOME", "PYTHONPATH", "GH_TOKEN"):
        monkeypatch.setenv(key, "outside")
    env = build_sandbox_env(tmp_path)
    assert env["MINDIE_OFFLINE"] == "1"
    assert all(Path(env[k]).is_relative_to(tmp_path) for k in ("HOME", "DSH_HOME", "MINDIE_DATA_HOME"))
    assert not {"OPENAI_API_KEY", "PYTHONPATH", "GH_TOKEN"} & env.keys()
    assert os.environ["DSH_HOME"] == "outside"


@pytest.mark.parametrize("data", [
    b'{"status":"provisioned"}\n', b'MindIE starting...\n',
    b'Content-Length: 2\r\nContent-Length: 2\r\n\r\n{}',
    b'Content-Length: 30000000\r\n\r\n',
    b'Content-Length: -2\r\n\r\n',
    b'\xef\xbb\xbf{"jsonrpc":"2.0"}\n',
])
def test_wire_rejects_invalid_protocol_before_jsonrpc(data, tmp_path):
    script = f"import sys; sys.stdout.buffer.write({data!r})"
    spec = MCPServerSpec("bad-wire", sys.executable, ("-I", "-c", script), tmp_path,
                         build_sandbox_env(tmp_path), "all")
    session = MCPWireSession(spec)
    try:
        with pytest.raises(MCPProtocolError):
            session.initialize(time.monotonic() + 5)
    finally:
        session.close()


def test_close_warning_preserves_checked_results(tmp_path, monkeypatch):
    close = MCPWireSession.close

    def close_with_warning(session):
        close(session)
        raise OSError("close after verification")

    monkeypatch.setattr(MCPWireSession, "close", close_with_warning)
    report = source_acceptance(make_checkout(tmp_path / "src"), "codex")
    assert len(report["cleanup_warning"]) == 3
    assert report["surfaces"]["kb"]["knowledge"]["delivery"] == "body"
