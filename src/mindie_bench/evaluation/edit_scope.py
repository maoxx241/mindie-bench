"""Public local edit restrictions of L2 tasks.

[Role] Render and enforce the same task-declared edit scope.
[Invariants] Knowledge target hints never imply an edit restriction or enter the prompt.
[Timeouts & Locks] No external waits or locks.
[Side-Effect Policy] Reads only the task specification and instruction.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from mindie_bench.models import EditScope, TaskSpec


def local_edit_scope(task: TaskSpec) -> EditScope | None:
    return task.edit_scope


def instruction_sha256(instruction: str) -> str:
    return hashlib.sha256(instruction.encode("utf-8")).hexdigest()


def public_instruction(task_root: Path, *, task: TaskSpec | None = None) -> str:
    """Return the foreground task text verbatim, followed by any public patch constraints."""
    text = (task_root / "instruction.md").read_bytes().decode("utf-8")
    if task is None:
        task = TaskSpec.load(task_root, require_soundness_receipt=False)
    scope = local_edit_scope(task)
    if scope is None:
        return text
    lines = ["提交的修改仅限以下范围（相对仓库根目录）。超出范围将直接判为失败。"]
    lines.extend(f"- 文件 `{path}`" for path in scope.files)
    lines.extend(f"- 目录 `{path}` 及其全部子目录下的文件" for path in scope.prefixes)
    return text + ("\n" if text.endswith("\n") else "\n\n") + "\n".join(lines) + "\n"
