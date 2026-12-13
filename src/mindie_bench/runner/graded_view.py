"""Project a private MindIE-Agent corpus/3 feed, excluding dependent units as a closure."""

from __future__ import annotations

import json
import re
from pathlib import Path

import yaml

from mindie_bench.evaluation.unified_knowledge import pinned_unit
from mindie_bench.io import tree_hash, write_json

FORMAT = {
    "schema": "mindie-corpus/3",
    "unit_schema": "mindie-graded-unit/1",
    "nodes_dir": "nodes",
    "vocab_dir": "vocab",
    "evidence_dir": "evidence",
}


def manifest(source: Path) -> dict:
    path = source / "corpus-manifest.json"
    if not path.is_file() or path.is_symlink() or (source / "nodes").is_symlink():
        raise ValueError("a regular mindie-corpus/3 manifest and nodes tree are required")
    data = json.loads(path.read_bytes())
    if (
        not isinstance(data, dict)
        or not FORMAT.items() <= data.items()
        or not isinstance(data.get("corpus_version"), str)
        or not data["corpus_version"].strip()
        or not (source / "nodes").is_dir()
    ):
        raise ValueError("invalid mindie-corpus/3 manifest or nodes directory")
    return dict(FORMAT, corpus_version=data["corpus_version"])


def units(source: Path) -> dict[str, tuple[Path, dict]]:
    """The SDK validates content. The projection owns path, ID and dependency checks."""
    manifest(source)
    selected = {}
    for path in sorted((source / "nodes").rglob("*")):
        if path.is_symlink():
            raise ValueError("knowledge nodes must not contain symlinks")
        if path.is_dir():
            continue
        if not path.is_file() or not path.match("unit-*.md"):
            raise ValueError("knowledge nodes accept unit Markdown only, never cached indexes")
        if path.stat().st_size > 262144:
            raise ValueError("knowledge unit exceeds the SDK byte limit")
        raw = path.read_text(encoding="utf-8")
        if not raw.startswith("---\n") or "\n---\n" not in raw:
            raise ValueError("knowledge unit requires authoritative frontmatter")
        metadata = yaml.load(
            raw.split("\n---\n", 1)[0][4:], Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader)
        )
        if not isinstance(metadata, dict) or metadata.get("schema") != FORMAT["unit_schema"]:
            raise ValueError("invalid knowledge unit metadata")
        identity, revision = metadata.get("id"), metadata.get("revision")
        node = path.parent.relative_to(source / "nodes").as_posix()
        if (
            type(revision) is not int or identity != path.stem
            or pinned_unit(f"mindie://{node}/{identity}@{revision}") is None
            or identity in selected
        ):
            raise ValueError("knowledge unit path, identity or revision is invalid or duplicated")
        parents = metadata.get("inherits_from", [])
        if not isinstance(parents, list) or not all(isinstance(ref, str) for ref in parents):
            raise ValueError("knowledge unit must have explicit parent identities")
        selected[identity] = (path, metadata)
    if any(
        ref not in selected for _, meta in selected.values() for ref in meta.get("inherits_from", [])
    ):
        raise ValueError("knowledge unit inherits from an absent parent")
    return selected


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
