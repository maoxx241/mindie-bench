"""Bounded, read-only projection of MindIE-Agent's v3 knowledge MCP receipts."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping

UNIFIED_TOOLS = frozenset({"kb_query", "kb_explain"})
_CARD_GROUPS = ("cards", "foundation_cards", "reference_cards")
_SPILL_FIELDS = frozenset({"full_output_path", "ephemeral_spill", "spill", "preview", "_omitted_keys"})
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
    # Compact navigation may keep only the first pinned ref when a card is long.
    if not body and set(row) == {"ref"}:
        return True
    uid, revision = ref.split("@")
    if row.get("unit_id") != uid:
        return False
    if body or "revision" in row:
        if type(row.get("revision")) is not int or str(row["revision"]) != revision:
            return False
    return not body or (
        "_omitted_keys" not in row and isinstance(row.get("body"), str) and bool(row["body"].strip())
    )


def _preview_rows(rows: object, *, projected: bool) -> list[dict] | None:
    """The MCP server emits up to five non-applicable pins per spill group."""
    if not isinstance(rows, list) or len(rows) > 5:
        return None
    visible = []
    for row in rows:
        if not isinstance(row, dict) or not (pin := pinned_unit(row.get("ref"))):
            return None
        identity = {"ref": row["ref"], "unit_id": pin.split("@", 1)[0]}
        if projected:
            if row != identity:
                return None
        elif set(row) != {"ref", "ready_to_apply"} or row["ready_to_apply"] is not False:
            return None
        visible.append(identity)
    return visible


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
        bool(_SPILL_FIELDS & data.keys())
        or data.get("delivery") == "preview"
        or (tool == "kb_explain" and data.get("truncated") is True)
    )


def unified_page(tool: str, envelope: object) -> dict | None:
    """Recognize a budget-limited page of whole bodies, distinct from a private spill."""
    if tool != "kb_explain" or not isinstance(envelope, Mapping):
        return None
    data = _text_payload(envelope)
    if (not data or not _valid_receipt(tool, envelope, data)
            or set(envelope) - {"content", "isError", "structuredContent", "structured_content"}
            or set(envelope["content"][0]) != {"type", "text"}
            or "delivery" in data or data.get("truncated") is not True
            or data.get("budget_met") is not False or data.get("ready_to_apply") is not False
            or data.get("intent") not in ("apply", "reference")):
        return None
    # Never pass through a second preview, artifact path or clipped nested record.
    pending = [data]
    while pending:
        value = pending.pop()
        if isinstance(value, dict):
            if _SPILL_FIELDS.intersection(value):
                return None
            pending.extend(value.values())
        elif isinstance(value, list):
            pending.extend(value)
    usage = data.get("usage")
    counts = [data.get(k) for k in ("matched_count", "admitted_count", "omitted_count")]
    if (not isinstance(usage, dict) or not isinstance(usage.get("snapshot_digest"), str)
            or not re.fullmatch(r"sha256:[0-9a-f]{64}", usage["snapshot_digest"])
            or any(type(n) is not int or n < 0 for n in counts)
            or not counts[2] or counts[0] != counts[1] + counts[2]):
        return None
    size = len(envelope["content"][0]["text"].encode("utf-8"))
    if (size > 24 * 1024 or type(usage.get("estimated_tokens")) is not int
            or not 0 < usage["estimated_tokens"] <= (size + 3) // 4):
        return None
    units, requires = data.get("units"), data.get("requires")
    if not isinstance(units, list) or not isinstance(requires, list) or len(units) > counts[1]:
        return None
    rows = units + requires
    if not all(_valid_row(row, body=True) for row in rows):
        return None
    if len({row["ref"] for row in rows}) != len(rows):
        return None
    if counts[1] == 0 and any(row.get("ready_to_apply") is not False for row in requires):
        return None
    for name in ("budget_excluded", "known_ref_hits"):
        refs = data.get(name)
        if not isinstance(refs, list) or not all(isinstance(r, str) and r for r in refs):
            return None
    if {row["ref"] for row in units}.intersection(data["budget_excluded"]):
        return None
    return data


def unified_preview(tool: str, envelope: object) -> dict | None:
    """Allow only versioned reference identities across the private spill boundary."""
    data = _text_payload(envelope)
    if not data or not _bounded(tool, data) or not _valid_receipt(tool, envelope, data):
        return None
    if unified_page(tool, envelope) is not None:
        return None
    query = tool == "kb_query"
    groups = (*_CARD_GROUPS, "units") if query else ("units", "requires")
    if (
        data.get("truncated") is not True or groups[0] not in data
        or data.get("delivery") not in (None, "preview")
        or (("ready_to_apply" in data or not query) and data.get("ready_to_apply") is not False)
    ):
        return None
    pins = {}
    for group in groups:
        if group not in data:
            continue
        rows = _preview_rows(data[group], projected=data.get("delivery") == "preview")
        if rows is None:
            return None
        pins[group] = rows
    if query:
        hint = "Repeat kb_query with navigation_only=true and a smaller token_budget."
    elif len(pins["units"]) > 1:
        hint = "Call kb_explain once per missing ref from the original request. Keep intent and conditions."
    elif pins.get("requires"):
        hint = "Use kb_explain on requires[].ref in order, then repeat the original request."
    else:
        hint = "Only references are visible. Private spill files are inaccessible."
    return {
        "schema": data["schema"],
        "op_id": data["op_id"],
        "effect_state": "completed",
        "delivery": "preview",
        "truncated": True,
        "ready_to_apply": False,
        "continuation_hint": hint,
        **pins,
    }


def project_private_preview(tool: str, envelope: object) -> dict | None:
    """Never forward host paths, raw previews or a second structured copy to the foreground."""
    if not isinstance(envelope, Mapping):
        return None
    if unified_page(tool, envelope) is not None:
        return None
    # Single-block SDK receipts only. A second block must not bypass spill redaction
    # by making the normal text decoder reject the entire response.
    content = envelope.get("content")
    extra_blocks = isinstance(content, list) and len(content) > 1
    if not extra_blocks and not any(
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
    if not isinstance(rows, list):
        return None
    if query:
        for field in _CARD_GROUPS:
            cards = data.get(field, [])
            if not isinstance(cards, list) or not all(_valid_row(row, body=False) for row in cards):
                return None
    else:
        requires = data.get("requires", [])
        if (
            type(data.get("ready_to_apply")) is not bool
            or not all(_valid_row(row, body=True) for row in rows)
            or not isinstance(requires, list)
            or not all(_valid_row(r, body=True) for r in requires)
            or not isinstance(data.get("unresolved", []), list)
        ):
            return None
    return data
