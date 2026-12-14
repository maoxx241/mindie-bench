# Running the system

## Zero-model demonstration

```sh
uv sync --locked --extra export
uv run mindie-bench demo --output reports/demo
uv run mindie-bench score --input reports/demo/run
```

This creates a small source repository, runs three independent synthetic G0
trials in real OS sandboxes, exercises parent-side CPU replay and an external
verifier, freezes receipts, and writes JSON/Markdown identity comparisons.
The fixture is prominently labelled synthetic. It measures no MindIE lift.
Existing run directories are never overwritten or resumed.

Use a dedicated evaluation server for execution. The public CI environment
installs the export extra and development dependencies. For product integration
use one clean MindIE-Agent checkout, its dependencies, and the exact commit in
[the unified template](../configs/unified.example.toml). The CPU source mirror
and physical devices have separate prerequisites.

## Three-host acceptance

Start with [the bank and budget](acceptance.md). A plan contains private
bindings for each audience, source commit, oracle, group, queue and repetition.

```sh
uv run mindie-bench task-plan --repo . --output runs/plan.json
```

The plan does not start a model or lease hardware. Keep it and every oracle
outside the submitted tree. Freeze the selected CLI versions, model deployments,
reasoning levels, skill hashes, feed digest, seed commitments and controller
commit before starting a queue. Use a new workspace and profile per cell.
Dispatch the independent queues concurrently within host and device limits.
Retain the first attempt, including a timeout. Never resume a partial cell
without establishing its terminal state.

The repository runner materializes historical source via
[`RepositoryIncident`](../src/mindie_bench/runner/repository_incident.py).
The [field loader](../src/mindie_bench/runner/field.py) prepares the public
service and traffic. Each receives only its symptom and operating boundaries.
Use the [native mount](../src/mindie_bench/runner/native_mount.py) for client
configuration and the [ACP driver](../src/mindie_bench/runner/drivers/agy_acp.py)
for Antigravity. These interfaces require a site controller that owns the
credentials, isolated workspace, host transport and private judge. The generic
`run` command below uses a separate harness configuration.
The [hardware race](../tasks/inference/qwen4_pd_decode/README.md) has its own
admission, monotonic clock and hidden replay.

### Auditing native receipts

Each queue directory contains a private `plan.json` with the host schedule
and task bindings. Inside each `<host>-<instance_id>-<group>/` store
`started.json`, the terminal `result.json`, the external `verdict.json` for a
judged submission, and the ordered MCP events in `tools.json`. Keep the ACP
usage updates in `agy.json` when final usage is unavailable. Absence of a
terminal receipt after a start is unknown. A missing start and result are
blocked. Keep stopped queues in the plan.

```sh
uv run mindie-bench task-metrics --input runs/replay-1 --input runs/replay-2 \
  --output runs/replay-metrics.json
uv run mindie-bench task-metrics --input runs/source-a --recheck runs/regrade-a \
  --output runs/source-metrics.json
uv run mindie-bench task-metrics --plan runs/original-plan.json \
  --input runs/source-a --input runs/source-b --input runs/source-c --input runs/source-d \
  --input runs/replay-1 --input runs/replay-2 --output runs/native-study.json
```

With `--plan`, pass every native queue in the order frozen by `task-plan`.
Keep the plan from before admission, including the original bindings if a
judge was later corrected. Use `--host dsh` for an independently frozen
DSH-only study. Model, effort, skills, product, KB feed and runner must match
across those queues. A missing queue is an error. Within each queue, pending
cells keep their original positions and each replay needs a distinct seed.
The three scenario breakdowns, per-task results and repository/replay
populations refer to the same cells. The hardware lane is reported separately.
The all-repetitions count requires a pass on every scheduled attempt of that
task. `paired.baseline` and `paired.treatment` summarize the same jointly
valid attempts. `paired.valid_tokens` includes wins, losses and ties when both
arms have complete usage. `paired.both_passed_tokens` restricts that comparison
to joint successes. Each field gives its own pair count. The top-level arm
totals still include unpaired spend. Keep the same tool exposure across runs.

Without `--plan`, multiple inputs denote independent repetitions of one matrix.
A replacement L2 judge needs its previous binding in `binding.json` and a
proof named `<host>-<instance_id>-<group>.json` for every affected original
submission. The scorer compares source, task and patch hashes, keeps the
original verdict and preserves the original costs. See the [receipt
tests](../tests/test_task_metrics.py) for the minimum record fields.

## Task eligibility

Use `task-audit --tasks tasks/zh-vague --tier l2 --output reports/l2.json` to inspect
registered proof tiers, seed overlap, repeated cases and prompt hints. Add
`--rechecks reports/rechecks` to require fresh zero-model L2 evidence under
each instance ID. The [task review](task-quality.md) explains the denominators,
difficulty calibration and independent performance gates. A successful inventory
can contain blocked tasks. Review their reasons before scheduling a matrix.

The local verifier exposes the selected `MINDIE_BENCH_CPU_PYTHON` under
`MINDIE_BENCH_PYTHON` for judges using only that variable. An explicit generic
interpreter retains precedence. Use executable paths, preserving venv links.

## Local handoff pilot

See [three-host study design](native-handoff.md) for `handoff-pilot`. It runs a
public synthetic handoff through signed-in CLIs only with `--execute`. Its local
profiles, permissions and model aliases make it unsuitable for sealed tasks.
The isolated `run` driver and its settings below are separate.

## Native experiment

Use [the CPU runtime](../tasks/cpu/README.md) for L2 repairs under `tasks/zh-vague`.
The [routing and retrieval evidence contract](../tasks/L1-L2-acceptance.md)
covers component metrics. Copy [the unified configuration](../configs/unified.example.toml)
to `experiment.toml`. Fill in the installed binary version, model, endpoint,
interpreter paths, checkout and full Git commit. The remote tool and knowledge
surfaces and the corpus must come from that revision. The model API key must already exist in the explicitly named environment variable. The
runner neither reads nor copies personal CLI login files.

```sh
uv run mindie-bench validate --tasks /absolute/tasks --config experiment.toml
uv run mindie-bench run --tasks /absolute/tasks --config experiment.toml \
  --tier l2 --groups G0,G1,G2 --repetitions 3 --concurrency 4 \
  --canary-first --output reports/controlled-run
```

Start a new task or harness configuration with one cell. `--canary-first` admits
the remaining matrix only after its first cell has a known business outcome;
for G3 it checks the first complete seed/evaluation lineage. A business failure
is a valid observation. Infrastructure failures and unknown attempts stop
dependent work without automatic replay.

Use exact model deployments, not moving aliases. Record provider-side sampling
or reasoning settings in the deployment identity. No universal `temperature`
flag is invented for CLIs/models that do not support one. Explicit prices are
optional: without them, dollar metrics remain unmeasured.
Model endpoints require HTTPS, except numeric loopback HTTP for a local relay.
The parent broker holds the selected credential; trial processes receive a
broker-only placeholder.
For native Codex aliases that require a custom catalog, set
`harness.model_catalog_path` to a UTF-8 JSON file with native
`{"models":[...]}` records. Export full records using
`codex debug models --bundled`; record the actual export CLI binary/version
as well as the execution CLI, and verify the latter accepts the catalog under
the real sandbox. A slug-only list is insufficient. The selected
model slugs must match the configured foreground route. The
catalog is copied into the fresh profile and its hash enters the fingerprint.
Cache writes are a subset of non-read input tokens; when present, they require
an explicit `cache_creation_usd_per_million` rate. Missing cache-write pricing
withholds the dollar estimate instead of silently charging the base input rate.

Native G1 requires a real remote-dev MCP server. G2/G3 also require a real
knowledge server. Native trials initialize each required server and inspect its
tool catalog before the model starts. G1 rejects observed knowledge tools
(`kb_*`, `knowledge_*`, `query`, `explain`) even when the declared requirements
list only remote tools. For the unified server, use its remote-only catalog
and verify file and CLI access separately. Declare exact component revisions.
`runtime_read_paths` must grant only the installed interpreters, libraries and
component source needed by those commands. Do not grant a whole home directory,
business source repository, or benchmark task tree.
Inspect granted runtimes for the task's fixed source, helper tests, Git history
and stale bytecode as well: a clean source snapshot cannot hide a solution in an
installed runtime. Record any task-specific image projection and rerun soundness
against that exact image.

The runner binds each MCP command to the pinned SDK and selected surface.
The parent starts the knowledge server in a private sandbox. Its foreground
stdio relay exposes the approved calls. The corpus, derived index and protocol
journal stay private. Use `knowledge_runtime_read_paths` for additional
knowledge-only dependencies. Grant the agent only its own working directory
and the required interpreters. No plugin installation is required.

On macOS the runner's Seatbelt policy supports native PTY allocation and
termios using the sandbox's PTY extension. The regression checks actual terminal
I/O and keeps an owned preexisting PTY, an outside secret and unauthorized
loopback inaccessible.

`skills_path` is a directory of native skill folders; each contains `SKILL.md`.
It is copied into the fresh Codex/Claude skill directory. Skill use remains
advisory. Put task-specific trigger expectations in L1 tasks rather than forcing
retrieval in all engineering tasks.
For a separate explicit activation condition, set
`groups.G2.knowledge_mode = "explicit"` (and likewise G3 when selected). This
adds an explicit request to query and explain relevant historical experience;
the default `"advisory"` condition leaves activation to the Agent.
`"oracle"` requires `oracle_context_files` selecting exact Markdown from the
physically filtered corpus. Oracle content is fingerprinted and labelled
separately; it cannot reintroduce excluded same-origin material.

## DSH headless harness

`harness.name = "dsh"` runs the installed launcher as a fresh headless profile.
The runner creates an owned `DSH_HOME/profiles/bench`, overrides the existing
`llm-pi-ai` row with an OpenAI Responses route through the benchmark broker, and
inserts the selected MCP servers and skill directory. The profile never reads a
personal DSH profile.

```toml
[harness]
name = "dsh"
executable = "/absolute/path/to/dsh"
expected_version = "0.2.0-rc.2"
model = "EXPLICIT_OPENAI_RESPONSES_MODEL"
provider_url = "https://provider.example/v1"
api_key_env = "MINDIE_BENCH_PROVIDER_KEY"
```

The broker receives DSH's `/v1/responses` request and forwards it with the
provider credential. The runner sets `MINDIE_BENCH_GATEWAY` and the profile's
`baseURL` evaluates it at load time; `apiKeyEnv` is the broker-only placeholder.
The headless JSON stream supplies the native session id, turn/step status,
tool calls/results, per-step token counters and the terminal turn reason.

The outer benchmark sandbox already confines the harness process, so the DSH
profile is launched with `DSH_PERMISSION_MODE=danger-full-access`; a nested DSH
Seatbelt would fail on macOS. Verify the executed CLI version and the
resolved model route in the native receipt. A missing terminal event or a
partial token ledger must remain visible in the results.

## Task contract

```toml
schema_version = "1.0"
[task]
instance_id = "a-real-bug"
domain_category = "graph_and_kernel_debugging"
evidence = "candidate"
[mindie_knowledge]
corpus_id = "ascend"
knowledge_gradient = "analogical"
same_origin_task_hashes = ["EXACT_SOURCE_PACKAGE_ID"]
analogical_task_hashes = ["RELATED_PACKAGE_ID"]
target_files = ["vllm_ascend/worker/model_runner.py"]
[budget]
max_turns = 25
max_npu_runs = 4
timeout_sec = 1080
[environment.l2]
repo_path = "../repositories/vllm-ascend"
base_commit = "REPLACE_WITH_EXACT_40_HEX_SOURCE_COMMIT"
replay_commands = ["npu-replay-test"]
```

Relative `repo_path` resolves against the task directory. `instruction.md` and
external `verifier/test.sh` are required. Only `environment/` public assets are
copied into the source snapshot; they cannot overwrite tracked source.
`oracle/gold_patch.diff` and `oracle/replay_rules.json` stay outside it.
The runner removes root `.claude`, `.codex`, `.kimi`, `.gemini`, `.agents`, and
`.mcp.json` configuration from its owned snapshot and records this projection in
the trial fingerprint. It preserves `AGENTS.md` and the original source
repository. Final patches exclude these projection deletions. Public assets
cannot reintroduce the reserved configuration paths.
Fresh Codex config sets top-level `project_root_markers = []`; workspace
`AGENTS.md` still applies, while discovery does not read private ancestor
instructions. Sandbox access remains restricted.

Replay rule JSON has `schema_version: "1.0"`, `checks` containing confined
`path` plus `contains`, `not_contains`, or `regex`, and `pass`/`fail` objects with
`stdout`, `stderr`, and `exit_code`. The external verifier should test actual
CPU-observable behavior, not just repeat the replay string matcher.

The verifier runs in the final workspace. It can use
`MINDIE_BENCH_WORKSPACE`, and for local L1/L2 tasks,
`MINDIE_BENCH_TRAJECTORY` for a read-only normalized tool trajectory.
Its last nonblank line may be:

```json
{"reward": 1.0, "speedup_ratio": 1.38, "max_abs_error": 0.0001, "cosine_similarity": 0.9999}
```

Return exit 0 for reward 1; return nonzero with explicit reward 0 for a wrong
solution. Exit nonzero without a valid result for a broken environment.
Performance numbers are verifier observations; none are inferred from logs.

Before agent admission, the runner records SHA-256 identities of `verifier/`,
`oracle/`, `task.toml` and any additional `oracle.protected_paths`. These files
stay outside the agent's write grants. The verifier checks them before and after
execution. Tasks can declare `[[oracle.probes]]` commands with an expected exit
code and stdout hash, using `{oracle}` to address the private judge bundle.
Changed protected files or a failed integrity control produce
`oracle_tampered`, reward zero and an explicit warning. An uncertain remote
operation retains its unknown outcome. Judges that import candidate Python
must also check their own comparator after importing and executing that code;
a separate clean-process probe cannot detect every in-process monkey patch.
The performance judge captures its synchronization, clock, comparator, graph
and allocator bindings before importing candidate code. `MeasurementGuard`
checks those bindings and Python code objects after candidate execution; the
timer continues to use the captured original synchronization and clock.

Performance tasks require an explicit `[performance]` contract. It names at
least two distinct private shape hashes, a rotating buffer count, sample count,
speedup thresholds and, where needed, a workspace cap. Timing helpers call
`torch.npu.synchronize()` before and after each host monotonic interval.
The judge must return nonce-bound evidence for its actual measurements:
`aclgraph_capture_compatible`, `memory_workspace_delta_mb` (decimal MB) and
`e2e_warm_server_speedup`. Graph acceptance requires actual capture and replay;
workspace uses synchronized allocator peaks; warm-service measurements must
execute the stated persistent workload. A tiny operator service does not
establish full-model throughput or real KV-cache headroom.

## Soundness and mining

```sh
uv run mindie-bench mine --corpus /absolute/public-corpus \
  --output tasks/new-candidates --limit 12
uv run mindie-bench mine --corpus /absolute/public-corpus \
  --recipe /absolute/recipe/recipe.json --output tasks/new-l2-task
uv run mindie-bench soundness --task /absolute/candidate-task \
  --config experiment.toml --tier l2 --output reports/soundness-attempt --promote
```

Discovery records the exact public source commit, package/block hashes, source
status, candidate domains and missing evidence in `candidate.json`.
The explicit recipe path compiles runnable L2 assets: full source module hashes,
public symptoms and a module entry point, independent CPU judge, gold repair and
private replay rules. It verifies Git blobs, asset hashes, supporting knowledge
passages and runtime identity. It never invents a correct verifier from prose.
Compiled tasks remain candidates until actual soundness passes. An optional
existing proof can promote only the exact matching task bytes/source revision.
Stale conditions require historical/current versions and a supplied current
counterexample; no-hit conditions require an explicitly frozen and judged scope.

Successful soundness records FAIL before and PASS after the gold patch, with
zero model calls. Promotion is explicit. The proof binds the task bytes and tier;
editing the task invalidates it. Synthetic fixtures stay synthetic.

## G3 local sequence

Mark separate seed and evaluation tasks with `task.role`, a shared
`task.cluster` and the same corpus. Choose distinct repairs. The runner
rejects evaluation patches identical to a seed solution. Prepare one private
lineage per repetition, cluster and corpus, excluding evaluation origins.
Within each lineage, evaluate seeds first and serialize changes to the feed.

A passing seed can add one local unit through the unified SDK. The worker
uses separate directories for distillation and fresh readback, checks the
pinned reference and verifies the Markdown body digest. It works offline.
The captured corpus digest must match before use by the held-out evaluation.
An unmet prerequisite blocks its dependents. Keep seed effort, capture status,
consumer retrieval and task outcome separately visible. Private readback
alone cannot establish that a later model used the seed.

## L3 remote prerequisites

Use an existing dedicated privileged Linux Ascend container for trusted
evaluation tasks, with:

- Python 3.11+, Git, bash, flock, bubblewrap, PID/network namespaces, and pidfd
  support. Missing primitives fail before any model request.
- Source at `remote.repo_path` containing each exact task base commit.
- Explicit runtime bind paths for the installed CANN/Python/NPU dependencies.
- The driver-compatible device and writable sysfs view. The worker uses separate
  PID, network, IPC and UTS namespaces without a user namespace, retains container
  capabilities, and binds the container's `/sys` read-write. Its `/tmp` and `/var`
  are private tmpfs mounts; runtime paths are read-only.
- An operator-validated, read-only `remote.probe_command` returning JSON:

```json
{"0":{"used_mb":0,"pids":[],"model":"Ascend910B"},
 "_environment":{"image_digest":"sha256:...","cann":"exact version",
 "torch_npu":"exact version","driver":"exact version","python":"exact version","kernel":"exact version"}}
```

No guessed `npu-smi` text parser substitutes for measured device allocation.
The probe must report actual allocated-device memory and owning PIDs. Native
NPU topology, mapping and probe correctness need their own real-machine evidence.
Set the admission threshold from the measured idle driver baseline, and still
require no owning PIDs. For example, some A3 environments retain several GiB of
driver memory while idle; the example's 500 MiB is not a universal threshold.

```toml
[remote]
host = "evaluation-host"
container = "dedicated-benchmark-container"
repo_path = "/repositories/vllm-ascend"
slots_root = "/tmp/mindie-bench-slots"
devices = [0, 1, 2, 3]
memory_limit_mb = 500
probe_command = ["/opt/bench/bin/npu-probe-json"]
runtime_read_paths = ["/usr/local/Ascend", "/opt/python"]
```

For native L3, add the runtime section from the unified template. Set
`remote.component_runtime.python`, `agent_root` and `revision` to a verified
SDK environment. Reserve distinct `master_port` and `hccl_port` values from
30000 through 45999. Heartbeat interval and TTL default to 10 and 180 seconds.
The controller owns each exclusive lease. Require a fresh device inventory
before and after use, identify processes by observed ownership, and retain
missing or conflicting telemetry for investigation. A driver version alone
does not identify a faulty host.

Each slot gets independent `ASCEND_CACHE_PATH`, `TORCHINDUCTOR_CACHE_DIR`,
`TRITON_CACHE_DIR` and `TMPDIR`, as well as leased `MASTER_PORT` and
`HCCL_IF_BASE_PORT`. A short TMPDIR alias in the slot's private mount namespace
points to its unique backing directory, so long trial paths do not break
multi-process Unix sockets. The paths and ports are recorded in
`slot_isolation.json`.

Declare `[environment.l3]` with the same exact source commit and the task's
`npu_model` / `npu_count`. Run with `--tier l3`; the device pool admits only
nonoverlapping allocations. Remote `flock` protects against other runner
instances. Agent/MCP endpoints must address `bench-slot` directly and use the
provided remote workspace. The SSH facade supports one-shot commands and
persistent noninteractive stdio RPC streams into that slot, so installed
remote-dev connections can send several requests before stdin EOF. These streams
are ephemeral state owned by the current trial. Input and each exchange's output
are bounded to 8 MiB; output is drained while input is written to avoid pipe
backpressure deadlocks. A terminal stream exit is reported only after both
stdout and stderr have been drained. Lost acknowledgements or worker errors stop
subsequent execute, stream, and quiesce writes; cleanup retains late frames
separately.
Device nodes come from the dedicated container, while device selection uses
`ASCEND_RT_VISIBLE_DEVICES` and cooperative leases. This is not a hostile-tenant
device-security boundary. Do not run untrusted code or share this container with
unrelated workloads.
L3 verifiers are self-contained bash scripts sent after agent quiescence.
Interactive SSH, tunnelling, SCP/SFTP, multi-host HCCL and native Windows workers
are outside this implementation.

`max_npu_runs` caps recognized test-command attempts at literal program positions,
including `pytest`, `torchrun`, `python -m pytest` and named test scripts.
One-shot SSH, direct SSH streams, remote RPC commands and the scorer share the
same bounded parser. Literal shell/SSH wrappers are inspected; quoted messages,
comments, compiler arguments and heredoc bodies are not test programs merely
because they mention a test name. Dynamic shell constructs and inline Python
retain explicit unresolved reasons. Reports therefore expose a lower-bound
command proxy, not complete NPU-test or kernel-launch counts. One submitted
compound command consumes at most one attempt; a recognized program still
counts if an earlier shell step fails or pytest only collects tests.

`remote_test_budget_invocations` counts admitted recognized remote commands.
`remote_test_invocations` counts native-reported matching tool attempts,
including failed or unfinished calls. These values can differ when one tool
call contains multiple SSH commands, fails before reaching the gateway, or has
an unfinished/rejected remote submission; neither means completed NPU tests.

## Offline scoring, freezing and comparison

```sh
uv run mindie-bench freeze --input reports/g0 --output baselines/exact-g0
uv run mindie-bench compare --baseline baselines/exact-g0 \
  --candidate reports/g2 --output reports/comparison
uv run mindie-bench score-slices --kind retrieval --k 3 --input observations.jsonl
```

Select one group per comparison input and the same task/tier/repetition matrix.
An identity comparison is allowed but establishes no improvement. Frozen
receipt hashes are verified on read. Do not collect unrelated experiment
directories into one scoring input.
`freeze` rejects unknown or infrastructure-failed attempts, and receipt loading
checks a supplied experiment manifest for missing cells. Synthetic/replay
baselines retain their evidence label. Preserve the complete original experiment
and its coverage; selecting only successful receipts does not turn an affected
cohort into a clean baseline.
Keep full per-group inputs, including G3 seed receipts. `compare` defaults to
`--role eval` internally; `--role seed` compares seed outcomes separately.
Pass rates, paired lift and the selected-role time ratio retain that role's
matched cells. The resource section additionally includes required G3 seed
tokens, delivery seconds and dollar costs; G0 seed work is not setup.

Inspect `seed_setup_complete`, `token_metering_including_seed_complete`,
`delivery_timing_including_seed_complete` and `cost_including_seed_complete`
alongside the observed lower bounds and `cost_per_resolved_task_including_seed`.
Missing required seeds or failed/unknown capture keep completeness false;
unpriced dollar fields stay null. Cluster/repetition seed coverage cannot infer
every missing individual seed task, so keep the complete run manifest or frozen
receipt inventory. The sum of delivery seconds includes each trial's work and
is not the concurrent scheduler's elapsed wall time.

Localization uses typed read/grep/edit observations and bounded literal
shell/Python access to target files, including SSH and `remote_bash`.
Command access records attempted execution separately from known success;
unresolved dynamic paths retain their reasons. A pending remote command can
be confirmed only by a later terminal observation with the same component,
target and job identity. Its original call remains unchanged.
First/last target-edit times are command-start proxies; source evidence becomes
available at the later confirmation time. Comparison retains max-turn penalties in
`localization_penalized_turns_ratio`, reports `localization_observed_pairs`,
and leaves `localization_speedup` null unless every matched valid pair has
observations on both sides. Do not interpret asymmetric visibility as a
localization improvement.

Slice rows require unique `sample_id` and consistent `evidence`. Retrieval rows
contain `ranked_ids` and nonempty `relevant_ids`; routing rows contain explicit
boolean `expected_trigger` and `actual_trigger`. These are secondary metrics.

## Local publication staging

```sh
uv run mindie-bench export-hf --input reports/demo/run --output dist/hf-demo \
  --agent-root /absolute/MindIE-Agent \
  --gitleaks /absolute/bin/gitleaks
```

The output includes JSON receipts, leaderboard data, Parquet, and an evaluation
manifest. Both first-party redaction and the fresh Gitleaks gate are required.
Native trial IDs become stable SHA-256 public identifiers before redaction;
private receipts retain their original IDs. The manifest describes this scheme.
After redaction, row count, unique public IDs and core task/outcome identity
must still match; a scanner pass does not establish data integrity. Missing
dependencies, identity corruption, scan findings, corrupt input or failed
Parquet readback leave no published output directory. This command does not
upload anything or restore a private value removed by the redactor.
The SDK redaction worker runs in a bounded subprocess. Keep private raw
inputs separate from the export and verify the destination before any upload.
