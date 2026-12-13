"""Test the v3 feed boundary with real reference identities and inherited exclusions."""

import json

import pytest

from mindie_bench.runner.graded_view import units
from mindie_bench.runner.profile_builder import filtered_corpus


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
