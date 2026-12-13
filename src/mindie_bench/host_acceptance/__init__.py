"""Isolated host checks for the generated MindIE-Agent plugins."""

from __future__ import annotations

import os
from pathlib import Path


class HostAcceptanceError(AssertionError):
    """A generated plugin or its stdio server violated its declared contract."""


def build_sandbox_env(root: Path) -> dict[str, str]:
    """Give the child a fresh offline profile, with no parent plugin or account state."""
    keep = {"PATH", "SYSTEMROOT", "COMSPEC", "PATHEXT", "WINDIR", "LANG", "LC_ALL"}
    env = {key: value for key, value in os.environ.items() if key.upper() in keep}
    directories = {
        "HOME": "home", "USERPROFILE": "home",
        "APPDATA": "roaming", "LOCALAPPDATA": "local",
        "XDG_CONFIG_HOME": "config", "XDG_STATE_HOME": "state",
        "XDG_DATA_HOME": "data", "XDG_CACHE_HOME": "cache",
        "MINDIE_CONFIG_HOME": "config/mindie-agent", "MINDIE_DATA_HOME": "data/mindie-agent",
        "MINDIE_KB_HOME": "data/kb", "MINDIE_REMOTE_STATE_DIR": "state/remote",
        "CODEX_HOME": "home/codex", "DSH_HOME": "home/dsh", "AGY_APP_DATA_DIR": "home/agy",
        "TMP": "tmp", "TEMP": "tmp", "TMPDIR": "tmp",
    }
    for key, directory in directories.items():
        path = root / directory
        path.mkdir(parents=True, exist_ok=True)
        env[key] = str(path)
    env.update(
        PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1",
        MINDIE_OFFLINE="1", MINDIE_DISABLE_UPDATE_CHECK="1", GIT_TERMINAL_PROMPT="0",
    )
    return env
