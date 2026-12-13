# Retrieval on current engineering prompts

This offline component diagnostic uses 25 frozen engineering prompts in
[`unified-prompts.json`](unified-prompts.json). The exact inputs were stripped of surrounding
whitespace before hashing. [`unified-targets.json`](unified-targets.json) binds each input to
its SHA-256 digest. Retiring or revising a source-repair task leaves this diagnostic unchanged.
It is independent of the active repair bank.
Keep its labels and output on the controller. Never add them to the agent, a candidate workspace,
a prompt or the knowledge corpus.

## Reproduce

Use Python 3.11+ with the MindIE-Agent runtime dependencies installed. In the bench checkout,
point `AGENT` at a MindIE-Agent source tree containing `corpora/`. The labelled corpus comes from
`e7f67720`. Repeat with a second checkout to compare engine changes against the same documents.

```sh
uv run mindie-bench component-retrieval --agent-root "$AGENT" \
    --suite benchmarks/retrieval --output reports/knowledge
```

The controller starts a clean Python process with a temporary user profile. It reads the corpus next to the imported engine. The report is stored at `reports/knowledge/report.json`. A changed knowledge snapshot, task prompt,
target document, candidate set or label count stops the run. Compare the snapshot and label hashes
between reports. Each report records the exact query-engine file hash so local patches are visible.
The JSON contains per-query rankings, checks and summaries. The exit status indicates a successful
measurement even when a target is missed or a diagnostic check fails.

## Denominators and interpretation

The author read supporting passages before measuring ranks and selected one known unit per covered
prompt. The rationale and file digests live in `unified-targets.json`. Five prompts have direct
support for the central mechanism. Nine have adjacent material such as a related interface or
diagnostic workflow. These two groups are exclusive. Another eleven lack a verified target and stay
in `unlabelled`. They provide no evidence for either positive or negative retrieval.

Each labelled prompt is evaluated with these three information sources.

- `none` supplies zero units by construction. It only sets a floor for retrieval.
- `naive` counts distinct overlapping ASCII terms (`[a-z0-9_]+` after case folding) and consecutive
  Chinese character pairs in the complete Markdown files, including front matter. It drops zeroes
  and breaks ties by ascending unit ID.
- `knowledge` calls `kb_query` in navigation mode with default budget and no supplied conditions.
  Only the returned primary cards count. Each of the first five is passed to `kb_explain` separately.
  A target counts toward `explained` when the returned revision's body matches the source body
  after trimming surrounding whitespace. `any_ready` counts prompts with at least one top-five
  explanation flagged as applicable.

Hit counts at 1, 3 and 5 use all labelled prompts in the group, including misses. MRR@5 averages
the reciprocal of the target rank, scoring ranks beyond five and missing targets as zero. The
labels are incomplete by design. A different first result may also be useful. The probe cannot
determine whether an agent adopted a suggestion, completed a task, or improved NPU throughput.

## Stress checks

- `original` uses the stripped instruction verbatim. The two `dev_*` suffixes reproduce a failure
  involving six-digit parameters. The two `check_*` suffixes exercise different lengths. Compare each
  variant against the original on the same prompts. Never count them as independent tasks.
- The K3, ACLGraph and MTP applicability triplets each test matching conditions, missing conditions
  and exactly one conflicting condition. The target should remain searchable in the first two,
  become applicable only in the first, and be excluded in the last. Each check also explains a
  pinned reference directly, so a pass can coexist with a low navigation rank.
- Five CANN error codes are queried with and without a context length. `top_contains_code` and
  `without_code` measure literal code presence per query. A repeated candidate counts once per
  query. Presence alone does not establish the right diagnosis.
