# Offline retrieval on engineering symptoms

This component check asks how often the unified knowledge engine surfaces a reviewed passage.
It runs on the controller. Keep the queries, labels, results and condition probes out of
candidate workspaces, tool prompts, the agent and its corpus. Task completion, model token
usage and hardware throughput are measured by the separate end-to-end trials.

## Run

Use Python 3.11 or later and install the runtime dependencies of the selected agent. From
the bench checkout, point `AGENT` at a clean MindIE-Agent Git checkout with its `corpora` tree.

```sh
uv run mindie-bench component-retrieval --agent-root "$AGENT" \
    --suite benchmarks/retrieval --output reports/knowledge
```

Choose an unused output directory. The isolated worker uses a temporary profile and disables
session deduplication. The controller writes `report.json` only after validating the complete
run. A miss is a measurement. Check the counts and condition results even on a zero exit code.

## Frozen inputs

[The engineering bank](../engineering/acceptance.toml) supplies the scored functional,
performance and accuracy task IDs from the repository, replay and hardware groups. The
controller checks [the original prompts](unified-prompts.json) against the public instructions,
stripping only surrounding whitespace. [The manifest](unified-targets.json) binds each task
to its prompt hash, hashes of public source files, a manually written observation, the hash of
the resulting query, a relevance judgement and any supporting passages.

The manifest pins the corpus and index built with MindIE-Agent
`15c3acaf789a8d8cd91998b3e7bbcaf89ab2d7c2`. The HCCL and disaggregated serving guides
now distinguish the RDMA timeout exponent from the KV pull deadline. The cited block
release passage for incident 83 remains unchanged. It covers a related mechanism
and does not establish cleanup of host objects. The offline query still uses the
original observation so previous rankings can be compared on the same input.
All 535 units, relevance judgements and condition probes remain in scope.
Rebuild an existing index with `mindie kb index` before using this revision.

The runner verifies the entire corpus tree hash, the SDK snapshot digest, the candidate
inventory and each cited document's SHA-256 and literal Markdown body excerpt. The measured
agent commit and package, query engine, worker, label and input hashes are recorded separately.
A different clean engine may be compared using exactly the same labelled corpus. On drift,
review the changed public evidence and passages against the new source revision, freeze a
new manifest before fetching rankings and retain the old results with their original hashes.

## Queries and judgements

- `original` issues each distinct literal symptom once. When several tasks share a symptom,
  the row lists all instance IDs and carries `ambiguous` with no assigned target. For example,
  the same short accuracy complaint occurs in several independent failures.
- `with_observations` issues the symptom, a newline and the corresponding manual summary.
  The summary uses only public observations, replay service and traffic files, or the hardware
  environment. It illustrates the value of information that an agent could gather itself.
- `direct` identifies passages that independently support a concrete check or a decision
  central to the task. `adjacent` covers related mechanisms with a documented gap. An
  `unlabelled` case lacks a verified passage. Ambiguous and unlabelled queries contribute
  to workload, latency and token estimates only.

These are incomplete relevance judgements. Several passages can support a single case.
Review the stored rationale and excerpts when interpreting a miss. The worker sends just the
query text to navigation with default budget and no conditions. No relevance labels are passed
to that call.

## Reading the measurements

- Each arm reports separate `direct` and `adjacent` counts. `knowledge` uses the first five
  primary navigation cards. `naive` ranks the same Markdown inventory, including headers,
  by distinct overlapping case-folded ASCII words and adjacent Chinese character pairs,
  dropping zeroes and breaking ties by unit ID.
- `hit1`, `hit3` and `hit5` count queries with any reviewed target at the cutoff. The first
  such rank counts once per query. `mrr5` includes misses as zero and is null for an empty
  group. Compare the two arms with `paired_at5`, which includes only unambiguous labelled
  cases present in both. The full arms have different denominators.
- Each returned top-five card is explained separately. `explained` requires an exact match
  of a target's revision and trimmed body. `ready` additionally requires the SDK to authorize
  application with matching conditions. An unrelated card cannot satisfy either measure.
  `body_delivery` separately counts exact bodies across all attempted explanations,
  including unrelated cards. A budget exclusion stays in the denominator. The per-card
  `minimum_tokens` records the SDK minimum for diagnosis. Usage fields sum estimated
  response tokens for component calls. The cost of explaining all five cards
  reflects this probe's work. Latency percentiles exclude setup and the separate controls.
- After ranking, `applicability` probes pinned references with complete conditions, missing
  conditions and one conflicting condition. Expect a ready body, a reference-only body and
  a blocked explanation respectively. These calls never earn retrieval credit.
