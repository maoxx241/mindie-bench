"""Isolated MindIE-Agent SDK redaction for a prospective HF dataset.

Read JSON from stdin, scrub private roots and run the local and outbound
SDK scans in the parent's private temporary directory. Any residual finding
or scanner failure aborts the export. The parent enforces a 120 s timeout.
"""

import json
import sys
from pathlib import Path


def redact(request: dict) -> dict:
    root = Path(request["agent_root"]).resolve(strict=True)
    sys.path.insert(0, str(root))
    from mindie_agent.core import redact as sdk

    if Path(sdk.__file__).resolve() != root / "mindie_agent/core/redact.py":
        raise ValueError("unexpected Agent redaction module origin")

    rules: set[str] = set()
    text = request["text"]
    # Paths may contain JSON escapes or use the other platform's separators.
    paths = {x for value in request["private_paths"] for x in (value, value.replace("\\", "/"))}
    for index, location in enumerate(sorted(paths, key=lambda x: (-len(x), x))):
        literal = json.dumps(location, ensure_ascii=False)[1:-1]
        if literal and literal in text:
            text = text.replace(literal, f"[PRIVATE_PATH_{index}]")
            rules.add("private_path")

    def distinct_keys(pairs):
        if len(pairs) != len(dict(pairs)):
            raise ValueError("redaction would merge JSON keys")
        return dict(pairs)

    raw = json.loads(text, object_pairs_hook=distinct_keys)
    clean = sdk.redact_json_value(raw, on_finding=lambda finding: rules.add(finding.rule_id))
    # Distinct private keys may collapse to the same placeholder. Never silently
    # merge values or restore original keys after redaction.
    pending = [(raw, clean)]
    while pending:
        before, after = pending.pop()
        if isinstance(before, dict):
            if before.keys() != after.keys():
                raise ValueError("sensitive JSON field names cannot be exported")
            pending.extend((value, after[key]) for key, value in before.items())
        elif isinstance(before, list):
            pending.extend(zip(before, after, strict=True))
    if sdk.has_redaction_findings(clean):
        raise ValueError("unresolved local findings")

    serialized = json.dumps(clean, ensure_ascii=False, allow_nan=False)
    path = Path("candidate.json")
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(serialized)
    [outbound] = sdk.redact_outbound([path], gitleaks_bin=request["gitleaks"])
    if (
        outbound.blocked or outbound.findings or outbound.block_reason
        or outbound.scanner_layer != "outbound_dual" or not outbound.gitleaks_version
        or outbound.redacted_text != serialized
    ):
        raise ValueError("outbound scan failed or found remaining sensitive content")
    return {"clean": serialized, "rules": sorted(rules), "gitleaks_version": outbound.gitleaks_version}


if __name__ == "__main__":
    print(json.dumps(redact(json.load(sys.stdin))))
