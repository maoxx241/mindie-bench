"""Trial profile materialization and physically filtered corpus projection.

[Role]
Builds isolated per-trial home directories (`CODEX_HOME`, `CLAUDE_CONFIG_DIR`, `KIMI_HOME`,
`DSH_HOME`), MCP configurations (`mcp.json`), and physically filtered Markdown corpus views
for `G0`..`G3` ablation groups.

[Invariants]
- Personal credentials (`GITHUB_TOKEN`, `SSH_AUTH_SOCK`, cloud keys, host session IDs) are never
  inherited into `profile.env`.
- `filtered_corpus` physically excludes `same_origin_task_hashes` (when required by group/gradient)
  and rejects non-Markdown files (such as prebuilt `.sqlite` indexes) to prevent data leakage.
- Component Python executables preserve their virtualenv path (`Path.absolute()`) without
  dereferencing symlinks to the base system interpreter.

[Timeouts & Locks]
- Headless DSH profile initialization (`--dump-config`): `120.0s` subprocess timeout.

[Side-Effect Policy]
- Writes only inside `trial_dir / "profile"` and `trial_dir / "knowledge-private"` (`0o700`),
  with private, offline knowledge sessions.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

from mindie_bench.io import tree_hash, write_json
from mindie_bench.models import ExperimentConfig, Group, TaskSpec
from mindie_bench.runner.dsh_catalog import (
    assert_catalog_policy as assert_catalog_policy,
)
from mindie_bench.runner.dsh_catalog import (
    probe_dsh_catalog as probe_dsh_catalog,
)
from mindie_bench.runner.dsh_catalog import single_turn_patch
from mindie_bench.runner.host_platform import resolve_git_bash, subprocess_window_kwargs, which_native

# The pi-ai provider rejects a custom route model that does not advertise the
# requested effort. Declare the complete supported ladder, including `off`.
DSH_REASONING_EFFORTS = {"off": None, "low": "low", "medium": "medium", "high": "high", "xhigh": "xhigh", "max": "max"}
DSH_DEEPSEEK_COMPAT = {
    "supportsStore": False,
    "supportsDeveloperRole": False,
    "maxTokensField": "max_tokens",
    "requiresReasoningContentOnAssistantMessages": True,
    "thinkingFormat": "deepseek",
    "supportsStrictMode": True,
}


@dataclass
class Profile:
    root: Path
    env: dict[str, str]
    corpus: Path | None
    fingerprint: dict
    runtime_paths: list[Path]
    private_root: Path | None = None
    private_env: dict[str, str] = field(default_factory=dict)
    knowledge_servers: dict = field(default_factory=dict)


def bind_mcp_transport(profile: Profile):
    # Native hosts filter the environment inherited by MCP subprocesses.
    path = profile.root / "mcp.json"
    configured = json.loads(path.read_text(encoding="utf-8"))
    for server in configured["mcpServers"].values():
        server["env"].update(
            PATH=profile.env["PATH"],
            MINDIE_BENCH_GATEWAY=profile.env["MINDIE_BENCH_GATEWAY"],
        )
    write_json(path, configured)
    profile.fingerprint["mcp_config"] = configured


def filtered_corpus(source: Path, destination: Path, excluded: set[str]) -> str:
    from mindie_bench.runner.graded_view import project

    return project(source, destination, excluded)


def build_profile(
    trial_dir: Path,
    task: TaskSpec,
    group: Group,
    config: ExperimentConfig,
    *,
    corpus_override: Path | None = None,
    product_experiment: bool = False,
) -> Profile:
    root = trial_dir / "profile"
    root.mkdir(mode=0o700)
    private_root = trial_dir / "knowledge-private"
    private_root.mkdir(mode=0o700)
    home = root / "home"
    home.mkdir()
    directories = {
        "HOME": home,
        "USERPROFILE": home,
        "XDG_CONFIG_HOME": root / "config",
        "XDG_DATA_HOME": root / "data",
        "XDG_CACHE_HOME": root / "cache",
        "XDG_STATE_HOME": root / "state",
        "APPDATA": root / "config",
        "LOCALAPPDATA": root / "data",
        "CODEX_HOME": root / "codex",
        "CLAUDE_CONFIG_DIR": root / "claude",
        "KIMI_HOME": root / "kimi",
        "TMPDIR": root / "tmp",
        "TEMP": root / "tmp",
        "TMP": root / "tmp",
    }
    for directory in directories.values():
        directory.mkdir(exist_ok=True)
    # Do not inherit proxy credentials, GitHub tokens, SSH agents, Python import
    # paths, plugin state, cloud credentials, or the caller's native session ID.
    env = {name: str(path) for name, path in directories.items()}
    base_path = "/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin"
    if os.name == "nt":
        win_dirs: list[str] = []
        git_seeds: list[Path] = []
        git_bin = which_native("git")
        if git_bin:
            git_seeds.append(Path(git_bin).resolve())
        try:
            git_seeds.append(Path(resolve_git_bash()).resolve())
        except FileNotFoundError:
            pass
        for seed in git_seeds:
            if str(seed.parent) not in win_dirs:
                win_dirs.append(str(seed.parent))
            for parent in seed.parents[:3]:
                for sub in (("usr", "bin"), ("mingw64", "bin"), ("bin",), ("cmd",)):
                    candidate = parent.joinpath(*sub)
                    if candidate.is_dir() and str(candidate) not in win_dirs:
                        win_dirs.append(str(candidate))
        sys_root = os.environ.get("SystemRoot") or os.environ.get("WINDIR") or r"C:\Windows"
        win_dirs.extend([str(Path(sys_root) / "System32"), sys_root])
        base_path = os.pathsep.join(win_dirs)
        for win_key in ("SystemRoot", "WINDIR", "COMSPEC", "PATHEXT"):
            if win_key in os.environ:
                env[win_key] = os.environ[win_key]
    env.update(
        PATH=base_path,
        LANG="en_US.UTF-8",
        # zsh uses TMPPREFIX, not TMPDIR, for heredoc and here-string files.
        TMPPREFIX=str(root / "tmp" / "zsh"),
        GIT_CONFIG_NOSYSTEM="1",
        GIT_CONFIG_GLOBAL=os.devnull,
        PYTHONNOUSERSITE="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUTF8="1",
        DISABLE_AUTOUPDATER="1",
        CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1",
    )
    group_config = config.groups.get(group)
    knowledge_mode = group_config.knowledge_mode if group_config else "advisory"
    servers = group_config.mcp_servers if group_config else {}
    components = {server.component for server in servers.values()}
    if group == Group.G0 and (servers or (group_config and group_config.skills_path)):
        raise ValueError("G0 must contain no MindIE tools or skills")
    if config.remote and group != Group.G0:
        endpoints_payload = {
            "default_alias": "bench-slot",
            "endpoints": {"bench-slot": {"host": "bench-slot", "port": 22}},
        }
        for mindie_dir in (home / ".mindie", root / "config" / "mindie"):
            mindie_dir.mkdir(parents=True, exist_ok=True)
            write_json(mindie_dir / "endpoints.json", endpoints_payload)
    if len(components) != len(servers):
        raise ValueError("each unified MCP surface must be mounted exactly once")
    if (
        config.backend == "native" and group != Group.G0
        and task.task.evidence != "synthetic" and not config.agent_root
    ):
        raise ValueError("native evaluation requires a pinned unified agent_root")
    if group != Group.G0 and "remote-dev" not in components:
        raise ValueError(f"{group} requires an explicit remote-dev MCP component")
    if group == Group.G1 and ("knowledge" in components or (group_config and group_config.skills_path)):
        raise ValueError("G1 must contain no knowledge or skills")
    if group in {Group.G0, Group.G1} and knowledge_mode != "advisory":
        raise ValueError("explicit and oracle knowledge conditions require G2 or G3")
    if knowledge_mode == "explicit" and not group_config.skills_path:
        raise ValueError("explicit knowledge condition requires the installed domain skill")
    if group in {Group.G2, Group.G3} and "knowledge" not in components:
        raise ValueError(f"{group} requires the real knowledge MCP component")
    git_exe = which_native("git", path=env.get("PATH")) or which_native("git") or "git"
    excluded = set()
    corpus = None
    corpus_fingerprint = None
    corpus_commit = None
    retained_analogies = []
    if group in {Group.G2, Group.G3}:
        corpus_id = task.mindie_knowledge.corpus_id
        if corpus_id not in config.corpora:
            raise ValueError(f"missing explicitly selected corpus: {corpus_id}")
        declared = config.corpora[corpus_id]
        source = Path(declared.path).resolve()
        actual = subprocess.run(
            [git_exe, "-C", str(source), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=30,
            **subprocess_window_kwargs(),
        ).stdout.strip()
        dirty = subprocess.run(
            [git_exe, "-C", str(source), "status", "--porcelain"],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=30,
            **subprocess_window_kwargs(),
        ).stdout
        if actual != declared.commit or dirty:
            raise ValueError("corpus must be clean at its exact declared commit")
        from mindie_bench.runner.graded_view import identifiers

        same_origin = task.mindie_knowledge.same_origin_task_hashes
        analogical = task.mindie_knowledge.analogical_task_hashes
        declared_tasks = {*same_origin, *analogical}
        missing = sorted(declared_tasks - identifiers(source))
        if missing:
            raise ValueError(f"declared knowledge task IDs are absent from the source corpus: {missing}")
        excluded.update(same_origin)
        corpus = private_root / "corpus"
        corpus_fingerprint = filtered_corpus(corpus_override or source, corpus, excluded)
        retained_analogies = sorted(set(analogical).intersection(identifiers(corpus)))
        if retained_analogies != sorted(analogical):
            raise ValueError("declared analogical knowledge must remain in the filtered corpus")
        corpus_commit = declared.commit
    private_env = {"MINDIE_OFFLINE": "1"}
    if corpus is not None:
        private_env["MINDIE_KB_FEEDS_ROOT"] = str(corpus)
    runtime_paths = []
    model_catalog_sha256 = None
    if config.harness.model_catalog_path:
        catalog = Path(config.harness.model_catalog_path).resolve(strict=True)
        content = catalog.read_bytes()
        parsed = json.loads(content)
        entries = parsed["models"]
        if (
            not isinstance(entries, list)
            or sum(
                isinstance(entry, dict) and entry.get("slug") == config.harness.model
                for entry in entries
            )
            != 1
        ):
            raise ValueError("native model catalog does not contain the explicitly selected model")
        model_catalog_sha256 = hashlib.sha256(content).hexdigest()
        (root / "model-catalog.json").write_bytes(content)
    sdk_root = None
    if config.agent_root and group != Group.G0:
        sdk_root = Path(config.agent_root).resolve(strict=True)
        sdk_package = sdk_root / "mindie_agent"
        if sdk_package.is_symlink() or not (sdk_package / "__init__.py").is_file():
            raise ValueError("invalid MindIE-Agent source package")
        revision = subprocess.run(
            [git_exe, "-C", str(sdk_root), "rev-parse", "HEAD"],
            check=True, capture_output=True, text=True, timeout=30, **subprocess_window_kwargs(),
        ).stdout.strip()
        dirty = subprocess.run(
            [git_exe, "-C", str(sdk_root), "status", "--porcelain"],
            check=True, capture_output=True, timeout=30, **subprocess_window_kwargs(),
        ).stdout
        if dirty or any(config.component_revisions.get(c) != revision for c in components):
            raise ValueError("MindIE-Agent source must be clean and match the component revisions")
        # Import through a trial-local package link. Python otherwise needs a directory
        # listing grant on the whole checkout, exposing its full corpora and Git history.
        runtime_paths.append(sdk_package)
        for owner in (root, private_root):
            sdk_mount = owner / "sdk"
            sdk_mount.mkdir()
            (sdk_mount / "mindie_agent").symlink_to(sdk_package, target_is_directory=True)
    mcp = {}
    knowledge_servers = {}
    for name, server in servers.items():
        # Python discovers its virtual environment from the invoked executable
        # path. Resolving that symlink here silently selects the base runtime.
        command = Path(server.command).absolute()
        command.resolve(strict=True)
        if server.component != "knowledge":
            runtime_paths.append(command)
            if any(
                token in value
                for value in (*server.args, *server.env.values())
                for token in ("{corpus}", "{local_remote}")
            ):
                raise ValueError("only the private knowledge backend may reference the corpus")
        replacements = {
            "{corpus}": str(corpus or ""),
            "{profile}": str(private_root if server.component == "knowledge" else root),
        }

        def expand(value: str) -> str:
            for old, new in replacements.items():
                value = value.replace(old, new)
            return value

        configured = {
            "command": str(command),
            "args": [expand(arg) for arg in server.args],
            "env": {key: expand(value) for key, value in server.env.items()},
        }
        if sdk_root:
            surface = "kb" if server.component == "knowledge" else "remote"
            host = config.harness.name
            if server.args or server.env:
                raise ValueError("the selected SDK source owns MCP arguments and environment")
            sdk_mount = (private_root if surface == "kb" else root) / "sdk"
            configured["args"] = [
                "-B", "-P", "-m", "mindie_agent", "mcp", "serve", "--host", host, "--surface", surface,
            ]
            configured["env"] = {"PYTHONPATH": str(sdk_mount), "MINDIE_OFFLINE": "1"}
        if server.component == "knowledge":
            if "MINDIE_KB_HOME" in configured["env"]:
                raise ValueError("knowledge storage must be owned by the private trial")
            configured["env"].update(private_env)
            knowledge_servers[name] = configured
            mcp[name] = {
                "command": str(Path(sys.executable).absolute()),
                "args": ["-I", "-X", "utf8", "-m", "mindie_bench.runner.knowledge_stdio", name],
                "env": {},
            }
        else:
            mcp[name] = configured
    write_json(root / "mcp.json", {"mcpServers": mcp})
    skills_fingerprint = None
    if group_config and group_config.skills_path:
        source = Path(group_config.skills_path).resolve(strict=True)
        skills_fingerprint = tree_hash(source)
        shutil.copytree(source, root / "skills")
    oracle_files = {}
    if knowledge_mode == "oracle":
        for relative in group_config.oracle_context_files:
            path = corpus / relative
            if not path.resolve(strict=True).is_relative_to(corpus.resolve()):
                raise ValueError("oracle material escapes the filtered corpus")
            oracle_files[relative] = path.read_text(encoding="utf-8")
        oracle_text = "\n\n".join(
            f"Source: {relative}\n\n{text}" for relative, text in oracle_files.items()
        )
        if len(oracle_text.encode()) > 128 * 1024:
            raise ValueError("oracle context exceeds its explicit 128 KiB prompt budget")
        (root / "oracle-context.md").write_text(oracle_text, encoding="utf-8")
    write_json(root / "settings.json", {"disableAllHooks": True, "autoUpdatesChannel": "stable"})
    dsh_profile = None
    if config.harness.name == "dsh":
        dsh_profile = build_dsh_profile(
            root, env, config, mcp, servers,
            catalog_checkpoint=product_experiment,
        )
        runtime_root = Path(config.harness.executable).resolve(strict=True)
        node = which_native("node", path=env["PATH"]) or which_native("node")
        dsh_roots = [runtime_root]
        if len(runtime_root.parents) >= 2:
            dsh_roots += [runtime_root.parents[1], runtime_root.parents[1].parent]
        if node:
            dsh_roots.append(Path(node).resolve(strict=True))
        runtime_paths.extend(path for path in dsh_roots if path.exists())
    if config.harness.name == "kimi":
        from mindie_bench.runner.kimi_profile import build_kimi_profile

        build_kimi_profile(root, env, config)
        runtime_paths.append(Path(config.harness.executable).resolve(strict=True).parent)
    fingerprint = {
        "group": group.value,
        "sdk_bound": sdk_root is not None,
        "harness": config.harness.name,
        "knowledge_mode": knowledge_mode,
        "knowledge_conditions": {
            k: v for k, v in (task.mindie_knowledge.conditions or {}).items() if k != "query"
        },
        "oracle_context_sha256": (
            hashlib.sha256((root / "oracle-context.md").read_bytes()).hexdigest()
            if oracle_files
            else None
        ),
        "oracle_context_files_sha256": {
            name: hashlib.sha256(text.encode()).hexdigest() for name, text in oracle_files.items()
        },
        "model_catalog_sha256": model_catalog_sha256,
        "dsh_profile": dsh_profile,
        "skills_sha256": skills_fingerprint,
        "corpus_commit": corpus_commit,
        "corpus_view_sha256": corpus_fingerprint,
        "excluded_task_hashes": sorted(excluded),
        "retained_analogical_task_hashes": retained_analogies,
        "components": sorted(components),
        "server_components": {
            **{name: server.component for name, server in servers.items()},
        },
        "publication_policy": "local-only",
        "corpus_projection": "mindie-corpus/3 units without same-origin descendants or raw evidence",
        "mcp_config": json.loads((root / "mcp.json").read_text(encoding="utf-8")),
        "knowledge_access": "parent-owned MCP stdio; no foreground corpus or state file grant",
        "knowledge_backend_config_sha256": {
            name: hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
            for name, spec in knowledge_servers.items()
        },
    }
    return Profile(
        root,
        env,
        corpus,
        fingerprint,
        runtime_paths,
        private_root=private_root,
        private_env=private_env,
        knowledge_servers=knowledge_servers,
    )


def build_dsh_profile(
    root: Path,
    env: dict[str, str],
    config,
    mcp: dict,
    servers: dict,
    *,
    catalog_checkpoint: bool = False,
) -> dict:
    """Create an owned headless DSH profile with the benchmark MCP/model row."""
    import yaml

    dsh_home = root / "dsh-home"
    profile_dir = dsh_home / "profiles" / "bench"
    dsh_home.mkdir(mode=0o700, exist_ok=True)
    create_env = dict(env)
    create_env.update(
        DSH_HOME=str(dsh_home),
        DSH_PROFILE="bench",
        DSH_PROFILE_DIR=str(profile_dir),
        HOME=str(root / "home"),
    )
    completed = subprocess.run(
        [
            config.harness.executable,
            "--profile",
            "bench",
            "--from-default-profile",
            "headless",
            "--dump-config",
        ],
        env=create_env,
        cwd=root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
        **subprocess_window_kwargs(),
    )
    if completed.returncode != 0:
        raise ValueError("DSH profile initialization failed: " + (completed.stderr or "")[-2000:])
    if not (profile_dir / "package.json").is_file():
        raise ValueError("DSH profile initialization did not create package.json")
    # Every benchmark arm uses the standard native-tools host and the maximum
    # default thinking effort; content, retrieval and ablation groups differ,
    # not the execution mode.
    effort = config.harness.reasoning_effort or "max"
    is_deepseek = config.harness.api_protocol == "openai-completions" and (
        "deepseek.com" in (config.harness.provider_url or "").lower() or config.harness.model.startswith("deepseek-")
    )
    lines = [
        "- id: llm-pi-ai",
        "  name: '@deepseek-ai/dsh-llm-pi-ai'",
        "  config:",
        "    providers:",
        "      bench:",
        f"        api: {config.harness.api_protocol}",
        "        baseURL: !!js process.env.MINDIE_BENCH_GATEWAY + '/v1'",
        "        apiKeyEnv: MINDIE_BENCH_DUMMY_KEY",
        "        models:",
        f"          - id: {json.dumps(config.harness.model)}",
        "            reasoningEfforts: " + json.dumps(DSH_REASONING_EFFORTS),
        *(["            compat: " + json.dumps(DSH_DEEPSEEK_COMPAT)] if is_deepseek else []),
        "- id: agent-default-model",
        "  name: '@deepseek-ai/dsh-agent-default-model'",
        "  config:",
        "    provider: bench",
        f"    model: {json.dumps(config.harness.model)}",
        f"    reasoningEffort: {json.dumps(effort)}",
        "- id: tools",
        "  name: '@deepseek-ai/dsh-tools'",
        "  config:",
        "    mode: native",
        *single_turn_patch().splitlines(),
    ]
    insert_rows = []
    if catalog_checkpoint:
        checkpoint = Path(__file__).resolve().parent / "catalog_checkpoint.mjs"
        insert_rows += [
            "    - id: bench-catalog-checkpoint",
            "      name: " + json.dumps(str(checkpoint)),
        ]
    if mcp:
        for name, server in mcp.items():
            row_id = "bench-mcp-" + "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in name)
            insert_rows += [
                f"    - id: {row_id}",
                "      name: '@deepseek-ai/dsh-mcp-client'",
                "      config:",
                f"        serverName: {json.dumps(name)}",
                "        transport: stdio",
                f"        command: {json.dumps(str(server['command']))}",
                "        args: " + json.dumps([str(a) for a in server.get("args", [])]),
                "        env:",
                f"          PATH: {json.dumps(str(root / 'bin') + os.pathsep + env['PATH'])}",
                "          MINDIE_BENCH_GATEWAY: !!js process.env.MINDIE_BENCH_GATEWAY",
            ]
            for key, value in (server.get("env") or {}).items():
                insert_rows.append(f"          {key}: {json.dumps(str(value))}")
            insert_rows += [
                f"        cwd: {json.dumps(str(root))}",
                "        toolCallTimeoutMs: 600000",
                "        failOnStartupError: true",
            ]
    if (root / "skills").is_dir():
        insert_rows += [
            "    - id: bench-skills",
            "      name: '@deepseek-ai/dsh-skill-filesystem'",
            "      config:",
            "        providerName: bench",
            "        customSkillDirs:",
            f"          - {json.dumps(str(root / 'skills'))}",
        ]
    if insert_rows:
        lines.append("- insert:")
        lines.extend(insert_rows)
    (profile_dir / "cordis.patch.yml").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Validate the generated YAML without evaluating the !!js expressions.
    class Loader(yaml.SafeLoader):
        pass

    Loader.add_constructor("tag:yaml.org,2002:js", lambda loader, node: loader.construct_scalar(node))
    yaml.load((profile_dir / "cordis.patch.yml").read_text(encoding="utf-8"), Loader=Loader)
    env.update(
        DSH_HOME=str(dsh_home),
        DSH_PROFILE="bench",
        DSH_PROFILE_DIR=str(profile_dir),
        MINDIE_BENCH_DUMMY_KEY="broker-only",
    )
    checkpoint_info = None
    if catalog_checkpoint:
        checkpoint_info = {
            "row_id": "bench-catalog-checkpoint",
            "source": str(Path(__file__).resolve().parent / "catalog_checkpoint.mjs"),
            "output": str(root / "catalog-checkpoint.json"),
        }
        env.update(
            MINDIE_BENCH_CATALOG_CHECKPOINT_OUT=checkpoint_info["output"],
            MINDIE_BENCH_CATALOG_CHECKPOINT_DELAY_MS="1500",
        )
    return {
        "home": str(dsh_home),
        "profile": "bench",
        "patch_sha256": hashlib.sha256((profile_dir / "cordis.patch.yml").read_bytes()).hexdigest(),
        "catalog_checkpoint": checkpoint_info,
    }


def knowledge_prompt(profile: Profile) -> str:
    mode = profile.fingerprint.get("knowledge_mode", "advisory")
    if mode == "explicit":
        gesture = "$mindie-agent" if profile.fingerprint.get("harness") == "codex" else "/mindie-agent"
        return f"{gesture}\n\n"
    if mode == "oracle":
        return (
            "Controlled oracle-context condition: the following selected historical material "
            "is supplied directly to distinguish content utility from routing. Treat it as "
            "fallible reference material and verify applicability in the current environment.\n\n"
            + (profile.root / "oracle-context.md").read_text(encoding="utf-8")
            + "\n\nCurrent engineering request:\n"
        )
    return ""
