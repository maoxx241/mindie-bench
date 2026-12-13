# Releasing mindie-bench

The only publication target is `mindie-agent/mindie-bench`. Start the
`release.yml` workflow on protected `main` after the version-change pull
request merges and its push checks pass. Use the version in `pyproject.toml`
for both README badges, wheel download links and the two release notes in
`docs/releases/`. The workflow owns the version tag and public release.

## Publication checks

1. The local reusable workflow `publish-release.yml` checks out the dispatch
   SHA for every job. It verifies the deployed tag rules, `release-ready`, the
   PR checklist and completed main-branch CI. Credentials are confined to the
   `mindie-release` environment. A dry run checks the release key without
   creating a ref.
2. The candidate job installs locked dependencies and runs lint, LF checks,
   all non-device tests and the synthetic demo. It builds the wheel and
   source distribution once, checks for a clean Git tree and binds both
   packages to a checksum manifest. The manifest digest travels separately
   as a build-job output.
3. Linux, macOS and Windows workers independently verify the manifest and
   package bytes before installation. Each installs that wheel in a fresh
   environment outside the checkout. The smoke script checks the installed
   module inventory and file contents against the wheel, executes both CLI
   help routes and requires three completed demo passes without errors.
   Only a bounded summary leaves each worker.
4. The benchmark job measures the same commit with its locked runner.
   Publication requires the complete selected suite, successful required
   cases, consistent per-attempt measurements, matching source and runner
   revisions before and after measurement, a clean tree, and the three
   matching installation reports. Failed or missing evidence blocks the
   draft transaction.
5. The publisher rechecks deployed policy and source CI before writing.
   It downloads and verifies all draft assets before creating the protected
   tag. A lost response triggers a readback. Only a private draft bearing
   the exact source marker and commit can be repaired. The public release
   must be immutable and its tag must resolve to the measured commit.
6. A separate job resolves the tag again and anonymously downloads every
   file from its public HTTPS release URL. It validates both checksum sets
   and replays the evidence checks. Failure leaves a verification failure
   visible in Actions. Public releases are never edited by this workflow.

Repository administrators can audit all server controls with
`python .github/scripts/release_policy.py --repository mindie-agent/mindie-bench`.
The administrative `--apply` operation changes server settings. The Actions
token uses the read-only `--workflow` checks and verifies immutability on
the actual published release.

## Measured workload

Run from a clean Git checkout after `uv sync --locked`. Use a new directory
outside the checkout for the output. The runner records its own tracked
source separately from the workload.

```sh
version=$(uv run --no-sync python -c 'from importlib.metadata import version; print(version("mindie-bench"))')
uv run --no-sync mindie-bench release-run --repo . \
  --repository mindie-agent/mindie-bench --version "$version" \
  --suite benchmarks/release.json --output /tmp/bench-release-results
```

The release suite measures CPU retrieval scoring on a fixed ranking workload.
Each of five repetitions checks the expected recall before timing 10,000
operations. This workload establishes scorer functionality and latency.
Product gains need a separate matched ablation with real trials.

The suite contract in [release.json](../benchmarks/release.json) declares
required checks, repetitions and deadlines. Each command emits its observation
to `MINDIE_BENCH_RESULT_PATH`. A metric includes its name, unit, numeric value
and iteration count. Functional cases may omit metrics. Microbenchmarks and
end-to-end cases need measured samples. Required `fail`, `unknown` and
`unsupported` outcomes block publication. The runner stops on non-pass
outcomes. An external write whose effect cannot be determined remains
`unknown`.

`release-collect` validates selected platform reports against a manifest with
explicit source and runner revisions, versions and required case IDs. It
accepts only `mindie-release-benchmark/2`. Duplicate reports, missing target
platforms and inconsistent metric summaries fail the gate.

The public asset set is limited to the two packages, `release-notes.md`,
`benchmark-results.json`, `benchmark-results.md`, `benchmark-SHA256SUMS`,
`usability-acceptance.json` and `SHA256SUMS`. Raw workload output and logs
stay in `private/`. Never upload the full measurement directory.

## Unified Agent source checks

The separate read-only `verify-host-plugin.yml` workflow runs in the calling
unified Agent repository. The caller selects an exact 40-character bench
revision. Each host checks its generated plugin against the real local MCP
process for `all`, `remote` and `kb`. The workflow keeps results local to
the worker. A source check does not establish an installed release or any
model-performance gain.

For private sources run directly in a trusted local environment with an
existing Agent checkout. Install the locked bench environment and provide
Node.js for DSH.

```sh
for host in codex agy dsh; do
  uv run --no-sync mindie-bench host-accept --agent-root "$AGENT_ROOT" \
    --host "$host" --timeout 120 --output "$OUTPUT/$host.json"
done
```
