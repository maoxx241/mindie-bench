"""Test the v3 feed boundary with real reference identities and inherited exclusions."""

import json

import pytest

from mindie_bench.corpus import units
from mindie_bench.io import tree_hash
from mindie_bench.runner.profile_builder import filtered_corpus


@pytest.fixture
def vocabulary(corpus):
    root, _ = corpus
    directory = root / "vocab"
    directory.mkdir(exist_ok=True)
    files = {
        "ascend_compounds.yaml": b"compounds: [aclgraph]\n",
        "cjk_en_aliases.yaml": "groups: [[显存, hbm]]\n".encode(),
        "stopwords.yaml": b"[a, the]\n",
    }
    files["vocab-manifest.json"] = json.dumps(
        dict(schema="mindie-vocab/1", version="1.0.0", files=list(files))
    ).encode()
    for name, data in files.items():
        (directory / name).write_bytes(data)
    return directory, files


def test_projection_preserves_only_tokenizer_members_and_binds_their_bytes(corpus, tmp_path, vocabulary):
    source, _ = corpus
    directory, files = vocabulary
    (directory / "unpublished.md").write_bytes(b"private")
    (directory / "history").mkdir()
    (directory / "history" / "secret").write_bytes(b"private")
    view = tmp_path / "view"
    original = filtered_corpus(source, view, {"unit-origin"})
    assert "unit-origin" not in units(view)
    assert {p.name: p.read_bytes() for p in (view / "vocab").iterdir()} == files
    assert tree_hash(view) == original
    (directory / "stopwords.yaml").write_bytes(b"[a, the, is]\n")
    assert filtered_corpus(source, tmp_path / "other", {"unit-origin"}) != original


@pytest.mark.parametrize("bad", ["link", "directory", "missing", "oversize", "schema", "path", "duplicate"])
def test_projection_rejects_incomplete_or_untrusted_vocabulary(corpus, tmp_path, vocabulary, bad):
    source, _ = corpus
    directory, files = vocabulary
    member = directory / "stopwords.yaml"
    manifest = directory / "vocab-manifest.json"
    if bad == "directory":
        directory.rename(tmp_path / "elsewhere")
        directory.symlink_to(tmp_path / "elsewhere", target_is_directory=True)
    elif bad in ("link", "missing"):
        member.unlink()
        if bad == "link":
            member.symlink_to(directory / "ascend_compounds.yaml")
    elif bad == "oversize":
        member.write_bytes(b"x" * (2 * 1024 * 1024 + 1))
    else:
        spec = json.loads(files[manifest.name])
        if bad == "schema":
            spec["schema"] = "unknown"
        else:
            spec["files"][0] = "../secret" if bad == "path" else spec["files"][1]
        manifest.write_bytes(json.dumps(spec).encode())
    with pytest.raises(ValueError, match="vocabulary"):
        filtered_corpus(source, tmp_path / "blocked", set())
    assert not (tmp_path / "blocked").exists()


@pytest.mark.parametrize("label", ["unit-origin", "0" * 64])
def test_projection_excludes_origin_descendants_and_private_evidence(corpus, tmp_path, label):
    source, _ = corpus
    for child, parent in (("child", "origin"), ("grandchild", "child")):
        path = source / f"nodes/fixture/unit-{child}.md"
        text = (source / "nodes/fixture/unit-analogy.md").read_text()
        path.write_text(text.replace("unit-analogy", f"unit-{child}").replace(
            "inherits_from: []", f"inherits_from: [unit-{parent}]"
        ))
    (source / "evidence").mkdir()
    (source / "evidence/secret.json").write_text("raw evaluation answer")
    (source / "docs").mkdir()
    (source / "docs/hidden.md").write_text("private")
    view = tmp_path / "view"
    filtered_corpus(source, view, {label})
    assert sorted(units(view)) == ["unit-analogy", "unit-stale"]
    assert not list((view / "evidence").iterdir())
    assert not (view / "docs").exists()
    assert json.loads((view / "corpus-manifest.json").read_text())["schema"] == "mindie-corpus/3"


@pytest.mark.parametrize("bad", ["id", "schema", "inheritance", "revision", "manifest", "link"])
def test_invalid_or_ambiguous_unit_never_enters_a_projection(corpus, tmp_path, bad):
    source, _ = corpus
    path = source / "nodes/fixture/unit-origin.md"
    text = path.read_text()
    if bad == "link":
        path.unlink()
        path.symlink_to(source / "nodes/fixture/unit-stale.md")
    elif bad == "manifest":
        (source / "corpus-manifest.json").unlink()
    else:
        before, after = {
            "id": ("unit-origin", "unit-analogy"),
            "schema": ("mindie-graded-unit/1", "invalid"),
            "inheritance": ("inherits_from: []", "inherits_from: [unit-missing]"),
            "revision": ("revision: 1", "revision: true"),
        }[bad]
        path.write_text(text.replace(before, after))
    with pytest.raises(ValueError):
        filtered_corpus(source, tmp_path / "blocked", set())
