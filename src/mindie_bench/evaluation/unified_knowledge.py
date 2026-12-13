"""Bounded, read-only projection of MindIE-Agent's v3 knowledge MCP receipts."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping

UNIFIED_TOOLS = frozenset({"kb_query", "kb_explain"})
_PINNED = re.compile(
    r"mindie://(?:[a-z0-9][a-z0-9-]{0,63}/)*(?:[a-z0-9][a-z0-9-]{0,63}|_common)/"
    r"(unit-[a-z0-9][a-z0-9-]{2,119})@([1-9][0-9]*)"
)


def pinned_unit(ref: object) -> str | None:
    """Accept only complete canonical paths and positive revisions, never a URI suffix alone."""
    if isinstance(ref, str) and len(ref) <= 512 and (match := _PINNED.fullmatch(ref)):
        return f"{match[1]}@{match[2]}"
    return None


def _valid_row(row: object, *, body: bool) -> bool:
    if not isinstance(row, dict) or not (ref := pinned_unit(row.get("ref"))):
        return False
    uid, revision = ref.split("@")
    if row.get("unit_id") != uid:
        return False
    if body or "revision" in row:
        if type(row.get("revision")) is not int or str(row["revision"]) != revision:
            return False
    return not body or (
        "_omitted_keys" not in row and isinstance(row.get("body"), str) and bool(row["body"].strip())
    )


def _text_payload(envelope: object) -> dict | None:
    if not isinstance(envelope, Mapping):
        return None
    parts = envelope.get("content")
    if not isinstance(parts, list) or len(parts) != 1 or not isinstance(parts[0], dict):
        return None
    text = parts[0].get("text")
    if parts[0].get("type") != "text" or not isinstance(text, str):
        return None
    try:
        if len(text.encode()) > 1024**2:
            return None
        data = json.loads(text)
    except (ValueError, RecursionError):
        return None
    return data if isinstance(data, dict) else None


def _valid_receipt(tool: str, envelope: Mapping, data: dict) -> bool:
    return (
        tool in UNIFIED_TOOLS
        and envelope.get("isError") is False
        and envelope.get("is_error", False) is False
        and "error" not in envelope
        and data.get("schema") == f"mindie-kb-{tool[3:]}-result/3"
        and isinstance(data.get("op_id"), str)
        and re.fullmatch(r"op_[A-Za-z0-9_-]{1,128}", data["op_id"]) is not None
        and data.get("effect_state") == "completed"
        and "error_code" not in data
        and "error" not in data
        and all(envelope.get(k) in (None, data) for k in ("structuredContent", "structured_content"))
    )


def _bounded(tool: str, data: dict) -> bool:
    # A compact query may legitimately truncate its list of navigation cards.
    return (
        bool({"full_output_path", "ephemeral_spill", "spill", "preview", "_omitted_keys"} & data.keys())
        or data.get("delivery") == "preview"
        or (tool == "kb_explain" and data.get("truncated") is True)
    )


def unified_preview(tool: str, envelope: object) -> dict | None:
    """Allow only versioned reference identities across the private spill boundary."""
    data = _text_payload(envelope)
    if not data or not _bounded(tool, data) or not _valid_receipt(tool, envelope, data):
        return None
    field = "cards" if tool == "kb_query" else "units"
    rows = data.get(field)
    if data.get("truncated") is not True or not isinstance(rows, list):
        return None
    refs = []
    for row in rows:
        if not _valid_row(row, body=False):
            return None
        refs.append({"ref": row["ref"], "unit_id": row["unit_id"]})
    return {
        "schema": data["schema"],
        "op_id": data["op_id"],
        "effect_state": "completed",
        "delivery": "preview",
        "truncated": True,
        "ready_to_apply": False,
        "continuation_hint": "Only references are visible. Private spill files are inaccessible.",
        field: refs,
    }


def project_private_preview(tool: str, envelope: object) -> dict | None:
    """Never forward host paths, raw previews or a second structured copy to the foreground."""
    if not isinstance(envelope, Mapping):
        return None
    if not any(
        isinstance(part, dict) and _bounded(tool, part)
        for part in (
            envelope, _text_payload(envelope),
            envelope.get("structuredContent"), envelope.get("structured_content"),
        )
    ):
        return None
    preview = unified_preview(tool, envelope)
    safe = preview or {"error_code": "invalid_kb_preview"}
    return {"isError": preview is None, "content": [{"type": "text", "text": json.dumps(safe)}]}


def unified_result(tool: str, envelope: object) -> dict | None:
    """Return a validated complete SDK receipt, never a bounded spill preview."""
    data = _text_payload(envelope)
    if (
        not data or not _valid_receipt(tool, envelope, data)
        or _bounded(tool, data) or _bounded(tool, envelope)
    ):
        return None
    query = tool == "kb_query"
    rows = data.get("cards" if query else "units")
    if not isinstance(rows, list) or not all(_valid_row(row, body=not query) for row in rows):
        return None
    if not query:
        requires = data.get("requires", [])
        if (
            type(data.get("ready_to_apply")) is not bool
            or not isinstance(requires, list)
            or not all(_valid_row(r, body=True) for r in requires)
            or not isinstance(data.get("unresolved", []), list)
        ):
            return None
    return data
