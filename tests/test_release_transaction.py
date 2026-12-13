"""Publication interleavings with local packages and real scorer workload measurements."""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / ".github/scripts"
sys.path.insert(0, str(SCRIPTS))
SPEC = importlib.util.spec_from_file_location("release_transaction", SCRIPTS / "publish_release.py")
publisher = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(publisher)
FIXTURE = Path(__file__).with_name("fixtures") / "release-transaction"
REVISION = "b616a38f77ca17573e4ed22ee23c08c09adefac7"
ROOT = SCRIPTS.parents[1]
VERSION = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
WHEEL = f"mindie_bench-{VERSION}-py3-none-any.whl"
SDIST = f"mindie_bench-{VERSION}.tar.gz"
REPO = "mindie-agent/mindie-bench"


@pytest.fixture(scope="session")
def measurement(tmp_path_factory):
    from mindie_bench.release import _run_case
    from mindie_bench.release_contract import ReleaseSuite

    suite = ROOT / "benchmarks/release.json"
    spec = ReleaseSuite.model_validate_json(suite.read_bytes())
    private = tmp_path_factory.mktemp("private")
    source = {"revision": REVISION, "dirty": False}
    return dict(
        schema_version="mindie-release-benchmark/2",
        repository=REPO,
        version=VERSION,
        source=source,
        source_after=source,
        suite=spec.suite,
        suite_sha256=hashlib.sha256(suite.read_bytes()).hexdigest(),
        tool=dict(name="mindie-bench", version=VERSION, source=source, source_after=source),
        environment=dict(
            platform=sys.platform,
            machine="fixture",
            os_release="fixture",
            runner_python="3.13",
            workload_python="3.13",
            cpu_count=1,
        ),
        started_at="2026-01-01T00:00:00Z",
        completed_at="2026-01-01T00:00:01Z",
        cases=[_run_case(c, repo=ROOT, python=sys.executable, private=private) for c in spec.cases],
        release_gate=True,
        blocking_reasons=[],
    )


@pytest.fixture
def bundle(tmp_path, measurement):
    from release_evidence import PLATFORMS, assemble

    from mindie_bench.release import _write_assets

    assets, smoke = tmp_path / "assets", tmp_path / "smoke"
    smoke.mkdir()
    _write_assets(assets, measurement)
    files = {}
    for name in (WHEEL, SDIST):
        raw = f"synthetic package {name}".encode()
        (assets / name).write_bytes(raw)
        files[name] = hashlib.sha256(raw).hexdigest()
    manifest = "".join(f"{digest}  {name}\n" for name, digest in files.items()).encode()
    (assets / "candidate-SHA256SUMS").write_bytes(manifest)
    for platform in PLATFORMS:
        (smoke / f"{platform}.json").write_text(
            json.dumps(
                dict(
                    schema="mindie-bench-wheel-smoke/1",
                    status="passed",
                    platform=platform,
                    repository=REPO,
                    version=VERSION,
                    revision=REVISION,
                    asset_sha256=files,
                    installed_modules_verified=True,
                    demo=["completed_pass"] * 3,
                )
            )
        )
    assemble(assets, smoke, VERSION, REVISION, hashlib.sha256(manifest).hexdigest())
    return assets


def write_sums(root):
    (root / "SHA256SUMS").write_bytes(
        "".join(
            f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n"
            for path in sorted(root.iterdir())
            if path.name != "SHA256SUMS"
        ).encode()
    )


class ReleaseAPI:
    repository = REPO
    prefix = "repos/" + repository

    def __init__(self):
        self.current = None
        self.payloads = {}
        self.events = []
        self.disconnect = None
        self.corrupt = None
        self.serial = 0

    def release(self, tag):
        return copy.deepcopy(self.current)

    def api(self, path):
        if self.current is not None and path == f"{self.prefix}/releases/{self.current['id']}":
            return copy.deepcopy(self.current)
        if "/releases?" in path:
            return []
        if "/git/ref/" in path:
            return {"object": {"type": "commit", "sha": REVISION}}
        raise AssertionError(f"unexpected API request: {path}")

    def create(self, tag, revision, body):
        self.events.append("create-draft")
        self.current = dict(
            id=1,
            tag_name=tag,
            target_commitish=revision,
            body=body,
            draft=True,
            prerelease=False,
            immutable=False,
            assets=[],
        )
        self.drop("create")
        return copy.deepcopy(self.current)

    def upload(self, release_id, path):
        assert self.current["draft"], "upload exposed partial public assets"
        assert self.current["id"] == release_id
        self.events.append("upload:" + path.name)
        self.payloads[path.name] = path.read_bytes()
        self.serial += 1
        self.current["assets"].append(
            dict(id=self.serial, name=path.name, size=path.stat().st_size, state="uploaded")
        )
        self.drop("upload")

    def delete_asset(self, asset_id):
        assert self.current["draft"], "a public artifact was changed"
        row = next(row for row in self.current["assets"] if row["id"] == asset_id)
        self.events.append("delete:" + row["name"])
        del self.payloads[row["name"]]
        self.current["assets"].remove(row)
        self.drop("delete")

    def asset(self, row):
        return self.payloads[row["name"]]

    def asset_digest(self, row):
        raw = self.asset(row)
        if row["name"] == self.corrupt:
            raw += b"corrupt"
        return hashlib.sha256(raw).hexdigest()

    def publish(self, ident):
        self.events.append("publish")
        self.current.update(draft=False, immutable=True)
        self.drop("publish")
        return self.release(self.current["tag_name"])

    def create_tag(self, version, revision):
        assert self.current["draft"]
        self.events.append("create-tag")

    def require_new_version(self, version):
        sys.modules["release_transport"].GitHub.require_new_version(self, version)

    def drop(self, stage):
        if self.disconnect == stage:
            self.disconnect = None
            raise TimeoutError("response lost after the remote effect")


def invoke(api, bundle):
    return publisher.publish(api, bundle, version=VERSION, revision=REVISION)


def test_complete_bundle_is_verified_before_it_becomes_public(bundle):
    api = ReleaseAPI()
    assert invoke(api, bundle)["status"] == "published"
    assert api.events[0] == "create-draft" and api.events[-1] == "publish"
    assert len(api.current["assets"]) == len(list(bundle.iterdir()))
    before = list(api.events)
    assert invoke(api, bundle)["status"] == "already_published"
    assert api.events == before


def test_untagged_private_draft_uses_its_created_id_when_tag_lookup_is_not_visible(bundle):
    class UntaggedDraftAPI(ReleaseAPI):
        def release(self, tag):
            if self.current and self.current["draft"]:
                return None
            return super().release(tag)

    api = UntaggedDraftAPI()
    assert invoke(api, bundle)["status"] == "published"
    assert api.events.count("create-draft") == api.events.count("publish") == 1


def test_cli_without_forwarded_key_fails_before_any_draft_transaction(bundle):
    env = dict(os.environ)
    env.pop("MINDIE_RELEASE_DEPLOY_KEY", None)
    flags = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS / "publish_release.py"),
            "--repository",
            REPO,
            "--version",
            VERSION,
            "--revision",
            REVISION,
            "--assets",
            str(bundle),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
        **flags,
    )
    assert result.returncode != 0
    assert "main-only release deploy key is unavailable" in result.stderr


@pytest.mark.parametrize("stage", ["create", "upload", "publish"])
def test_lost_response_reconciles_the_effect_instead_of_replaying_it(bundle, stage):
    api = ReleaseAPI()
    api.disconnect = stage
    assert invoke(api, bundle)["status"] == "published"
    assert api.events.count("create-draft") == api.events.count("publish") == 1
    assert len([event for event in api.events if event.startswith("upload:")]) == len(api.payloads)


@pytest.mark.parametrize(
    "mutation", ["absent", "wrong_candidate", "failed_demo", "wrong_os", "bad_install"]
)
def test_usability_must_match_every_platform_before_any_write(bundle, mutation):
    path = bundle / "usability-acceptance.json"
    cells = json.loads(path.read_bytes())
    if mutation == "absent":
        del cells["darwin"]
    elif mutation == "wrong_candidate":
        cells["linux"]["asset_sha256"][WHEEL] = "f" * 64
    elif mutation == "failed_demo":
        cells["win32"]["demo"][1] = "infra_failed"
    elif mutation == "wrong_os":
        cells["linux"]["platform"] = "darwin"
    else:
        cells["win32"]["installed_modules_verified"] = False
    path.write_text(json.dumps(cells))
    write_sums(bundle)
    api = ReleaseAPI()
    with pytest.raises(ValueError, match="installed-wheel evidence"):
        invoke(api, bundle)
    assert not api.events


def test_only_the_bench_repository_can_publish(bundle):
    api = ReleaseAPI()
    api.repository = "example/product"
    with pytest.raises(ValueError, match="only the benchmark"):
        invoke(api, bundle)
    assert not api.events


def test_an_incomplete_existing_formal_release_is_not_overwritten_or_reported_successful(bundle):
    api = ReleaseAPI()
    api.current = dict(
        id=1, tag_name="v" + VERSION, draft=False, prerelease=False, immutable=False, assets=[]
    )
    with pytest.raises(ValueError, match="artifacts are incomplete"):
        invoke(api, bundle)
    assert not api.events


def test_corrupt_uploaded_package_prevents_publication(bundle):
    api = ReleaseAPI()
    api.corrupt = WHEEL
    with pytest.raises(ValueError, match="artifact digest mismatch"):
        invoke(api, bundle)
    assert api.current["draft"] and "publish" not in api.events


@pytest.mark.parametrize("lost_delete_response", [False, True])
def test_retry_refreshes_only_the_owned_private_draft_and_reconciles_deletion(
    bundle, lost_delete_response
):
    api = ReleaseAPI()
    api.corrupt = WHEEL
    with pytest.raises(ValueError, match="artifact digest mismatch"):
        invoke(api, bundle)
    path = bundle / "usability-acceptance.json"
    report = json.loads(path.read_bytes())
    path.write_text(json.dumps(report))
    write_sums(bundle)
    api.corrupt = None
    api.disconnect = "delete" if lost_delete_response else None
    assert invoke(api, bundle)["status"] == "published"
    assert api.events.count("create-draft") == api.events.count("publish") == 1
    assert api.events.count("delete:usability-acceptance.json") == 1
    assert api.payloads["usability-acceptance.json"] == path.read_bytes()
    assert len(api.current["assets"]) == len(api.payloads) == len(list(bundle.iterdir()))


def test_missing_sdist_is_rejected_before_creating_a_draft(bundle):
    (bundle / SDIST).unlink()
    write_sums(bundle)
    api = ReleaseAPI()
    with pytest.raises(ValueError, match="artifacts are incomplete"):
        invoke(api, bundle)
    assert not api.events


def test_a_foreign_draft_cannot_be_adopted_by_the_publisher(bundle):
    api = ReleaseAPI()
    api.current = dict(
        id=1,
        tag_name="v" + VERSION,
        target_commitish="main",
        draft=True,
        prerelease=False,
        body="operator draft",
        assets=[],
    )
    with pytest.raises(ValueError, match="not owned"):
        invoke(api, bundle)
    assert not api.events


def test_an_uncreated_tag_404_does_not_hide_its_existing_draft(monkeypatch):
    transport = sys.modules["release_transport"]
    calls = []
    draft = dict(
        id=440168198,
        draft=True,
        tag_name="mindie-release-transaction-probe-20261110",
        target_commitish="7a9ec71f2753e7e0a038a24622f476afc26910a5",
    )

    def respond(argv, **kwargs):
        path = argv[2]
        calls.append(path)
        if "/releases/tags/" in path:
            return subprocess.CompletedProcess(argv, 1, b'{"status":"404"}', b"Not Found")
        return subprocess.CompletedProcess(argv, 0, json.dumps([draft]).encode(), b"")

    monkeypatch.setattr(transport.subprocess, "run", respond)
    api = transport.GitHub("mindie-agent/mindie-bench")
    assert api.release(draft["tag_name"]) == draft
    assert len(calls) == 2


def test_a_network_failure_is_not_permission_to_create_another_release(monkeypatch):
    transport = sys.modules["release_transport"]
    monkeypatch.setattr(
        transport.subprocess,
        "run",
        lambda argv, **kwargs: subprocess.CompletedProcess(argv, 1, b"", b"connection reset"),
    )
    with pytest.raises(RuntimeError, match="connection reset"):
        transport.GitHub(REPO).release("v" + VERSION)


def test_late_publication_of_an_older_version_cannot_replace_latest(bundle):
    api = ReleaseAPI()
    original = api.api
    api.api = lambda path: (
        [dict(tag_name="v999.0.0", draft=False, prerelease=False)]
        if "/releases?" in path
        else original(path)
    )
    with pytest.raises(ValueError, match="advance the highest formal version"):
        invoke(api, bundle)
    assert not api.events


def test_runner_audit_uses_the_actual_non_admin_ruleset_view():
    import release_policy

    rows = json.loads((FIXTURE / "public-rulesets.json").read_bytes())

    class PublicAPI:
        prefix = "repos/mindie-agent/mindie-bench"

        def api(self, path):
            return rows[path]

    assert release_policy.verify(PublicAPI(), workflow=True)["tag_creation"] == "restricted"
    with pytest.raises(KeyError, match="immutable-releases"):
        release_policy.verify(PublicAPI())
    create = next(
        row
        for row in rows.values()
        if isinstance(row, dict) and row.get("name") == "mindie-release-create"
    )
    create["enforcement"] = "disabled"
    with pytest.raises(ValueError, match="publication policy is missing or differs"):
        release_policy.verify(PublicAPI(), workflow=True)


def test_release_entry_requires_forwarding_the_environment_key(tmp_path):
    import release_policy

    workflows = tmp_path / ".github/workflows"
    workflows.mkdir(parents=True)
    path = workflows / "release.yml"
    declaration = (
        "on:\n  workflow_dispatch:\njobs:\n  release:\n"
        "    uses: ./.github/workflows/publish-release.yml\n"
    )
    path.write_text(declaration, encoding="utf-8", newline="\n")
    with pytest.raises(ValueError, match="explicitly forward"):
        release_policy.verify_entry(tmp_path, REPO)
    path.write_text(
        declaration + "    secrets:\n"
        "      MINDIE_RELEASE_DEPLOY_KEY: ${{ secrets.MINDIE_RELEASE_DEPLOY_KEY }}\n",
        encoding="utf-8",
        newline="\n",
    )
    release_policy.verify_entry(tmp_path, REPO)


@pytest.mark.parametrize(
    "defect",
    ["dirty_runner", "different_runner", "other_suite", "repeat", "omitted_case", "retired_schema"],
)
def test_recomputed_checksums_cannot_authorize_wrong_benchmark_evidence(bundle, defect):
    from mindie_bench.release import _write_assets

    report = json.loads((bundle / "benchmark-results.json").read_bytes())
    if defect == "dirty_runner":
        report["tool"]["source_after"]["dirty"] = True
    elif defect == "different_runner":
        for stage in ("source", "source_after"):
            report["tool"][stage]["revision"] = "a" * 40
    elif defect == "other_suite":
        report["suite_sha256"] = "a" * 64
    elif defect == "repeat":
        report["cases"][0]["attempts"][1]["repetition"] = 1
    elif defect == "omitted_case":
        report["cases"][0]["id"] = "unrelated"
    else:
        report["schema_version"] = "mindie-release-benchmark/1"
    _write_assets(bundle, report)
    write_sums(bundle)
    api = ReleaseAPI()
    with pytest.raises(ValueError):
        invoke(api, bundle)
    assert not api.events


@pytest.mark.parametrize(
    "defect", ["none", "bad_tag", "corrupt", "duplicate", "missing", "wrong_platform"]
)
def test_anonymous_public_downloads_recheck_the_protected_source(bundle, tmp_path, defect):
    from verify_public_release import verify_public_release

    if defect == "wrong_platform":
        smoke = bundle / "usability-acceptance.json"
        evidence = json.loads(smoke.read_bytes())
        del evidence["win32"]
        smoke.write_text(json.dumps(evidence))
        write_sums(bundle)
    names = sorted(p.name for p in bundle.iterdir())
    if defect == "duplicate":
        names.append(WHEEL)
    if defect == "missing":
        names.remove(SDIST)

    def run(argv, *, timeout):
        assert 0 < timeout <= 25
        if argv[1:3] == ["release", "view"]:
            return json.dumps(
                dict(
                    tagName="v" + VERSION,
                    isDraft=False,
                    isPrerelease=False,
                    assets=[{"name": name} for name in names],
                )
            )
        if "/git/ref/tags/" in argv[2]:
            return json.dumps({"object": {"type": "tag", "sha": "c" * 40}})
        assert argv[2].endswith("/git/tags/" + "c" * 40)
        return json.dumps(
            {"object": {"type": "commit", "sha": "f" * 40 if defect == "bad_tag" else REVISION}}
        )

    def download(url, dest, *, timeout):
        assert 0 < timeout <= 25
        assert url == f"https://github.com/{REPO}/releases/download/v{VERSION}/{dest.name}"
        data = (bundle / dest.name).read_bytes()
        if defect == "corrupt" and dest.name == WHEEL:
            data += b"changed"
        dest.write_bytes(data)

    output = tmp_path / "public.json"
    kwargs = dict(
        repository=REPO,
        version=VERSION,
        revision=REVISION,
        work_dir=tmp_path / "cdn",
        output=output,
        run_fn=run,
        download_url_fn=download,
    )
    if defect == "none":
        report = verify_public_release(**kwargs)
        assert report["status"] == "passed"
        assert set(report["assets"]) == set(names) - {"SHA256SUMS"}
    else:
        with pytest.raises(ValueError):
            verify_public_release(**kwargs)
        assert not output.exists()


def test_repeated_publication_requires_real_tag_identity(bundle):
    api = ReleaseAPI()
    invoke(api, bundle)
    before = list(api.events)
    api.api = lambda path: {"object": {"type": "commit", "sha": "a" * 40}}
    with pytest.raises(ValueError, match="published tag differs"):
        invoke(api, bundle)
    assert api.events == before


def test_built_packages_have_same_digest_at_every_install_boundary(tmp_path, monkeypatch):
    import check_candidate

    for name in (WHEEL, SDIST):
        (tmp_path / name).write_bytes(b"fixture")
    outputs = tmp_path.parent / f"{tmp_path.name}.out"
    monkeypatch.setenv("GITHUB_SHA", REVISION)
    monkeypatch.setenv("GITHUB_OUTPUT", str(outputs))
    monkeypatch.setattr(check_candidate, "version_for_checkout", lambda rev: VERSION)
    check_candidate.check(tmp_path, None)
    expected = dict(line.split("=") for line in outputs.read_text().splitlines())
    check_candidate.check(tmp_path, expected["sha256"])
    (tmp_path / WHEEL).write_bytes(b"unmeasured")
    with pytest.raises(ValueError, match="differ from the build"):
        check_candidate.check(tmp_path, expected["sha256"])


def test_dispatch_retains_ci_and_all_three_install_gates():
    import release_policy
    import yaml

    release_policy.verify_entry(ROOT, REPO)
    workflows = ROOT / ".github/workflows"
    publish = yaml.safe_load((workflows / "publish-release.yml").read_bytes())
    jobs = publish["jobs"]
    assert set(jobs["publish"]["needs"]) == {"candidate", "benchmark", "usability-gate"}
    assert jobs["publish"]["environment"] == jobs["credentials"]["environment"] == "mindie-release"
    assert jobs["candidate"]["needs"] == "credentials"
    assert jobs["benchmark"]["uses"] == "./.github/workflows/release-benchmark.yml"
    assert "publish" in jobs["verify-public"]["needs"]
    assert set(jobs["usability-gate"]["strategy"]["matrix"]["os"]) == {
        "ubuntu-latest",
        "macos-latest",
        "windows-latest",
    }
    for name in ("candidate", "credentials", "publish", "usability-gate", "verify-public"):
        steps = jobs[name]["steps"]
        checkout = [s["with"] for s in steps if s.get("uses", "").startswith("actions/checkout@")]
        assert checkout == [{"ref": "${{ github.sha }}", "persist-credentials": False}]
    host = yaml.safe_load((workflows / "verify-host-plugin.yml").read_bytes())["jobs"]["source-mcp"]
    assert set(host["strategy"]["matrix"]["host"]) == {"codex", "agy", "dsh"}
    command = next(s["run"] for s in host["steps"] if "host-accept" in s.get("run", ""))
    assert all(flag in command for flag in ("--agent-root", "--host", "--timeout", "--output"))
