"""Load the shipped default skill for a front end without native skill discovery.

[Role] Render only the host-specific, default-on routing page in the treatment.
[Invariants] No examples from the corpus or oracle, no required retrieval call.
[Timeouts & Locks] Small immutable reads at admission, no subprocesses.
[Side-Effect Policy] No installation, host configuration changes or account reads.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from mindie_bench.host_acceptance.source import plugin_path
from mindie_bench.models import Group


@dataclass(frozen=True)
class RoutingSkill:
    path: str
    sha256: str
    body: str

    def context(self) -> str:
        return f"<installed-skill>\n{self.body}\n</installed-skill>\n\n"


def installed_routing(agent: Path, host: str, group: Group) -> RoutingSkill | None:
    """Load the actual bundled skill body, leaving on-demand skills out of context."""
    if host not in {"agy", "dsh", "codex"}:
        raise ValueError("Unsupported native host")
    if group in (Group.G0, Group.G1):
        return None
    if group not in (Group.G2, Group.G3):
        raise ValueError("Unsupported ablation group")
    root = agent.resolve(strict=True)
    path = plugin_path(root, host) / "skills/mindie-agent/SKILL.md"
    if path.resolve(strict=True) != path or not path.is_file() or path.stat().st_size > 16_384:
        raise ValueError("Unbound default skill")
    raw = path.read_bytes()
    start, header, body = raw.decode("utf-8").replace("\r\n", "\n").split("---\n", 2)
    if start or "name: mindie-agent" not in header.splitlines() or not body.strip():
        raise ValueError("Unexpected skill identity")
    return RoutingSkill(path.relative_to(root).as_posix(), hashlib.sha256(raw).hexdigest(), body.strip())
