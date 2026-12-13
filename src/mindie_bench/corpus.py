"""Read the unified Agent corpus for offline selection, replay and mining.

[Role] Project the current manifest and Markdown nodes without starting an Agent.
[Invariants] Node identity, revision, contents and digests come from the same bytes.
[Timeouts & Locks] Bounded local reads. No external process or lock.
[Side-Effect Policy] Read-only. No import of product internals or private services.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import yaml


class UniqueLoader(getattr(yaml, "CSafeLoader", yaml.SafeLoader)):
    pass


def unique_mapping(loader, node, deep=False):
    result = {}
    for key, value in node.value:
        name = loader.construct_object(key, deep=deep)
        if not isinstance(name, str) or name in result:
            raise ValueError(f"invalid or duplicate YAML frontmatter key: {name}")
        result[name] = loader.construct_object(value, deep=deep)
    return result


UniqueLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, unique_mapping)


@dataclass(frozen=True)
class CorpusNode:
    path: Path
    sha256: str
    id: str
    revision: int
    title: str
    conditions: dict[str, object]
    keywords: tuple[str, ...]
    parents: tuple[str, ...]
    body: str

    @property
    def ref(self) -> str:
        return f"{self.id}@{self.revision}"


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


def _records(source: Path) -> dict[str, tuple[Path, dict, bytes, str]]:
    """The SDK validates content. The projection owns path, ID and dependency checks."""
    from mindie_bench.evaluation.unified_knowledge import pinned_unit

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
        content = path.read_bytes()
        raw = content.decode("utf-8").replace("\r\n", "\n")
        if not raw.startswith("---\n") or "\n---\n" not in raw:
            raise ValueError("knowledge unit requires authoritative frontmatter")
        frontmatter, body = raw[4:].split("\n---\n", 1)
        metadata = yaml.load(frontmatter, Loader=UniqueLoader)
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
        selected[identity] = (path, metadata, content, body)
    if any(
        ref not in selected for _, meta, _, _ in selected.values() for ref in meta.get("inherits_from", [])
    ):
        raise ValueError("knowledge unit inherits from an absent parent")
    return selected


def units(source: Path) -> dict[str, tuple[Path, dict]]:
    return {uid: (path, metadata) for uid, (path, metadata, _, _) in _records(source).items()}


def read_corpus(root: Path) -> dict[str, CorpusNode]:
    result = {}
    for uid, (path, meta, content, body) in _records(root.resolve(strict=True)).items():
        if (
            not isinstance(meta.get("title"), str) or not meta["title"].strip()
            or not body.strip() or not isinstance(meta.get("conditions"), dict)
            or not isinstance(meta.get("triggers"), dict)
        ):
            raise ValueError(f"invalid corpus node: {uid}")
        keywords = meta["triggers"].get("keywords")
        if not isinstance(keywords, list) or not all(isinstance(k, str) and k for k in keywords):
            raise ValueError(f"invalid keywords: {uid}")
        result[uid] = CorpusNode(
            path, hashlib.sha256(content).hexdigest(), uid, meta["revision"], meta["title"],
            meta["conditions"], tuple(keywords), tuple(meta.get("inherits_from", ())), body,
        )
    if not result:
        raise ValueError("corpus contained no nodes")
    return result
