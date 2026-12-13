"""Project a private MindIE-Agent corpus/3 feed, excluding dependent units as a closure."""

from __future__ import annotations

import re
from pathlib import Path

from mindie_bench.corpus import manifest, units
from mindie_bench.io import tree_hash, write_json


def _identities(uid: str, meta: dict) -> set[str]:
    values = {uid}
    for digest in (meta.get("content_digest"), meta.get("provenance", {}).get("source_digest")):
        if isinstance(digest, str) and re.fullmatch(r"(sha256:)?[a-f0-9]{64}", digest):
            values.add(digest.removeprefix("sha256:"))
    return values


def identifiers(source: Path) -> set[str]:
    return {key for uid, (_, meta) in units(source).items() for key in _identities(uid, meta)}


def project(source: Path, destination: Path, excluded: set[str]) -> str:
    """Copy authoritative units only. Never copy private raw evidence, docs, indexes or history."""
    selected = units(source)
    removed = {
        uid for uid, (_, meta) in selected.items()
        if excluded.intersection(_identities(uid, meta))
    }
    while True:
        inherited = {
            uid for uid, (_, meta) in selected.items() if removed.intersection(meta.get("inherits_from", []))
        }
        if inherited <= removed:
            break
        removed.update(inherited)
    destination.mkdir(mode=0o700)
    for name in ("nodes", "vocab", "evidence"):
        (destination / name).mkdir()
    write_json(destination / "corpus-manifest.json", manifest(source), exclusive=True)
    for identity, (path, _) in selected.items():
        if identity not in removed:
            target = destination / path.relative_to(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(path.read_bytes())
    return tree_hash(destination)
