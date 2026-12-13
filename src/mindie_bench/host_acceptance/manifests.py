"""Explicit launch settings for one generated MCP surface."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class MCPServerSpec:
    name: str
    command: str
    args: tuple[str, ...]
    cwd: Path
    env: dict[str, str]
    surface: str
