"""Project a private MindIE-Agent corpus/3 feed, excluding dependent units as a closure."""

from __future__ import annotations

import json
import re
import stat
from pathlib import Path

from mindie_bench.corpus import manifest, units
from mindie_bench.io import tree_hash, write_json

VOCAB_FILES = ("ascend_compounds.yaml", "cjk_en_aliases.yaml", "stopwords.yaml")


def _vocabulary(source: Path) -> dict[str, bytes]:
    """Use the SDK's public tokenizer data. Never traverse a path supplied by a manifest."""
    root = source / "vocab"
    if root.is_symlink() or (root.exists() and not root.is_dir()):
        raise ValueError("expected a regular vocabulary directory")
    if not root.exists():
        return {}
    entries = {item.name: item for item in root.iterdir()}
    if not entries:
        return {}
    assets = {}
    for name in ("vocab-manifest.json", *VOCAB_FILES):
        path = entries.get(name)
        if path is None or not stat.S_ISREG(path.lstat().st_mode):
            raise ValueError(f"expected regular vocabulary member {name}")
        limit = 65536 if name == "vocab-manifest.json" else 2 * 1024 * 1024
        with path.open("rb") as stream:
            raw = stream.read(limit + 1)
        if len(raw) > limit:
            raise ValueError(f"vocabulary member exceeds SDK limit: {name}")
        assets[name] = raw
    spec = json.loads(assets["vocab-manifest.json"].decode("utf-8"))
    if (not isinstance(spec, dict) or spec.get("schema") != "mindie-vocab/1"
            or not isinstance(spec.get("version"), str) or not spec["version"].strip()
            or not isinstance(spec.get("files"), list) or len(spec["files"]) != len(VOCAB_FILES)
            or not all(name in spec["files"] for name in VOCAB_FILES)):
        raise ValueError("invalid public vocabulary manifest")
    return assets


def _identities(uid: str, meta: dict) -> set[str]:
    values = {uid}
    for digest in (meta.get("content_digest"), meta.get("provenance", {}).get("source_digest")):
        if isinstance(digest, str) and re.fullmatch(r"(sha256:)?[a-f0-9]{64}", digest):
            values.add(digest.removeprefix("sha256:"))
    return values


def identifiers(source: Path) -> set[str]:
    return {key for uid, (_, meta) in units(source).items() for key in _identities(uid, meta)}


def project(source: Path, destination: Path, excluded: set[str]) -> str:
    """Project authoritative units and public tokenizer data without evidence, indexes or history."""
    selected = units(source)
    vocabulary = _vocabulary(source)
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
    for name, raw in vocabulary.items():
        (destination / "vocab" / name).write_bytes(raw)
    for identity, (path, _) in selected.items():
        if identity not in removed:
            target = destination / path.relative_to(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(path.read_bytes())
    return tree_hash(destination)
