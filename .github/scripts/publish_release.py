"""[Role] Publish a fully tested release from a verified private draft.

[Invariants] Public releases are never edited. A new tag is created only by the
final publish operation, after installed-wheel smoke and downloaded-asset validation.
An uncertain write is read back before any further action, never blindly replayed.
[Timeouts & Locks] Each network call is bounded; the reusable workflow serializes releases.
[Side-Effect Policy] Creates a draft, uploads artifacts, then publishes once.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path

from release_evidence import REPOSITORY, packages, validate_directory, validate_evidence
from release_transport import GitHub


def marker(revision):
    return f"<!-- mindie-release-source:{revision} -->"


def owned_draft(api, tag, revision, release_id):
    release = api.api(f"{api.prefix}/releases/{release_id}")
    if (release is None or not release["draft"]
            or release.get("tag_name") != tag
            or release.get("target_commitish") != revision
            or marker(revision) not in release.get("body", "")):
        raise ValueError("existing draft is not owned by this source transaction")
    return release


def remove_private_asset(api, tag, revision, release_id, asset_id):
    owned_draft(api, tag, revision, release_id)
    try:
        api.delete_asset(asset_id)
    except Exception:
        observed = owned_draft(api, tag, revision, release_id)
        if any(row["id"] == asset_id for row in observed["assets"]):
            raise
    observed = owned_draft(api, tag, revision, release_id)
    if any(row["id"] == asset_id for row in observed["assets"]):
        raise ValueError("private asset deletion was not observed")


def verify_remote(api, release, *, version, revision, expected):
    if release["tag_name"] != "v" + version or release.get("prerelease"):
        raise ValueError("release identity differs from the candidate")
    rows = release["assets"]
    assets = {row["name"]: row for row in rows}
    if len(assets) != len(rows) or any(row.get("state") != "uploaded" for row in rows):
        raise ValueError("release contains duplicate or unfinished assets")
    cached = {}

    def read(filename):
        if filename not in cached:
            cached[filename] = api.asset(assets[filename])
        return cached[filename]

    sums = validate_evidence(api.repository, version, revision, rows, read)
    for filename, digest in sums.items():
        if api.asset_digest(assets[filename]) != digest:
            raise ValueError(f"uploaded artifact digest mismatch: {filename}")
    if any(sums[name] != expected[name] for name in packages(version)):
        raise ValueError("uploaded package bytes differ from the tested candidate")
    if release["draft"]:
        if sums != expected or release.get("target_commitish") != revision:
            raise ValueError("private release differs from the tested candidate")
        return
    tag = api.api(f"{api.prefix}/git/ref/tags/v{version}")["object"]
    for _ in range(8):
        if tag["type"] != "tag":
            break
        tag = api.api(f"{api.prefix}/git/tags/{tag['sha']}")["object"]
    if tag["type"] != "commit" or tag["sha"] != revision:
        raise ValueError("published tag differs from the tested revision")


def publish(api, directory, *, version, revision):
    if api.repository != REPOSITORY:
        raise ValueError("only the benchmark repository can be published")
    directory = Path(directory)
    expected = validate_directory(directory, version, revision)
    files = sorted(directory.iterdir())
    tag = "v" + version
    release = api.release(tag)
    if release is not None and not release["draft"]:
        verify_remote(api, release, version=version, revision=revision, expected=expected)
        if release.get("immutable") is not True:
            raise ValueError("the existing public release is not immutable")
        return dict(status="already_published", tag=tag, revision=revision)
    api.require_new_version(version)
    expected_marker = marker(revision)
    if release is None:
        body_file = directory / "release-notes.md"
        try:
            release = api.create(tag, revision, body_file.read_text(encoding="utf-8")
                                 + "\n\n" + expected_marker)
        except Exception:
            release = api.release(tag)
            if release is None:
                raise
    release_id = release["id"]
    release = owned_draft(api, tag, revision, release_id)
    for row in release["assets"]:
        if row["name"] not in expected and row["name"] != "SHA256SUMS":
            remove_private_asset(api, tag, revision, release_id, row["id"])
    for path in files:
        release = owned_draft(api, tag, revision, release_id)
        existing = next((row for row in release["assets"] if row["name"] == path.name), None)
        if existing is not None:
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if existing.get("state") == "uploaded" and api.asset_digest(existing) == digest:
                continue
            # Reports may legitimately change when a failed run repeats the
            # same source. Only this transaction's still-private draft changes.
            remove_private_asset(api, tag, revision, release_id, existing["id"])
        try:
            api.upload(release_id, path)
        except Exception:
            observed = owned_draft(api, tag, revision, release_id)
            existing = next((row for row in observed["assets"] if row["name"] == path.name), None)
            if existing is None:
                raise
            with path.open("rb") as stream:
                if api.asset_digest(existing) != hashlib.file_digest(stream, "sha256").hexdigest():
                    raise
    release = owned_draft(api, tag, revision, release_id)
    verify_remote(api, release, version=version, revision=revision, expected=expected)
    api.create_tag(version, revision)
    try:
        api.publish(release["id"])
    except Exception:
        observed = api.api(f"{api.prefix}/releases/{release_id}")
        if observed is None or observed["draft"]:
            raise
    observed = api.api(f"{api.prefix}/releases/{release_id}")
    if observed is None or observed["draft"]:
        raise ValueError("formal publication was not observed")
    verify_remote(api, observed, version=version, revision=revision, expected=expected)
    if observed.get("immutable") is not True:
        raise ValueError("publication succeeded but immutable-release enforcement is missing")
    return dict(status="published", tag=tag, revision=revision)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("repository", "version", "revision", "assets"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.revision):
        parser.error("--revision must identify the tested commit")
    from release_key import SECRET
    if not os.environ.get(SECRET):
        raise ValueError("the main-only release deploy key is unavailable")
    print(json.dumps(publish(GitHub(args.repository), args.assets,
                             version=args.version, revision=args.revision), sort_keys=True))


if __name__ == "__main__":
    main()
