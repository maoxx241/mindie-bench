# Native acceptance

The [bank](../benchmarks/engineering/acceptance.toml) separates functionality, performance and accuracy. Freeze its digest and the [evidence tier](task-quality.md) before running a model. Each paired trial uses a new profile, a new copy of the same public input, equal development rights and the same host, model, effort and budget. Alternate the first arm by host and task. Reverse the first arm in the second replay repetition.

## Planned denominators

| Evidence | Per host | All three hosts | Maximum session-hours |
| --- | ---: | ---: | ---: |
| Eight historical source snapshots, G0/G2 once | 16 | 48 | 39 |
| Six service replays, G0/G2 twice, G1 twice on 16 and 28 | 28 | 84 | 21 |
| Qwen4 configuration race, one G2 lane with a measured service baseline | 1 | 3 | 12 |

The total of 135 sessions is a capacity plan. A plan is private, unexecuted input. Model selection, admission, setup, queueing and hardware replay have separate receipts. Keep pre-fix runs, independent holdouts, G3 seed costs, calibration controls and the original race contract separate from the primary comparison. A newer race protocol cannot replace an active one.

## What each comparison answers

- G0 measures the native engineering environment. G1 enables the approved tool surface without knowledge access. Compare G1 with G0 on the G1 subset only.
- G2 uses the shipped host-specific routing skill, the actual unified tools and a filtered knowledge snapshot. Let the host decide whether to call them. A model given preselected passages cannot establish autonomous discovery. Record zero-call sessions.
- G3 requires separate seed and evaluation attempts. Bind the source revision, captured artifact, independent readback and consumer lineage. Charge seed work separately. Distinguish successful setup, retrieval, application and improved task results.
- On a CPU-only workspace, a remote tool catalog does not imply that an accelerator was granted. Describe which operations were reachable on the trial. Report external device controls separately.

## Additional physical service checks

Use [site_replay](../src/mindie_bench/runner/site_replay.py) for a separately
frozen EP2 or GDN deployment. Keep its plan, token costs and physical receipts
outside the engineering and CPU replay denominators. Record the scenario,
capture digest, private manifest digest and probe digest before admission.
The controller stores the original hardware observations and review pins
outside the participant's workspace.

1. Load the public capture with `load_site`. Check baseline, partial repair and
   reference receipts with `audit_replays` before opening any model sessions.
   Both faulty controls must produce actual output errors on the hidden workload.
2. Call `SiteReplay.prepare` for each fresh session. The same observations are
   accessible through local files in all arms. For the remote tool arms, bind
   the approved alias to that snapshot and scope all reads to its root.
3. Stop the client before `SiteReplay.submit`. The controller sends the bound
   service source to the private A3 verifier. Pass the control and submission
   receipts to `audit_replays`. It checks the source, workload, unique nonce
   and physical evidence, including dispatch and combine checksums on both
   EP2 cards or graph state and guard regions in GDN.

A new hidden seed requires new controls. Preserve client failures, timeouts and
unverified receipts separately from completed business outcomes. Count denied
tool requests even if a later attempt succeeds.

## Metrics

Count the planned model, a pinned CLI policy and the host's reported model
separately. Preserve `policy_model` and `model_config_sha256` from a DSH
effective configuration check as a pair. A policy alone cannot confirm the
backend model. Reject conflicting policies, mixed effective configuration
digests or a completed trial with an unexpected model or effort. Preserve
failed admissions and report how many host echoes were available per arm.

For one-turn DSH evaluations every arm disables both goal creation and the
automatic goal driver. Ordinary planning remains available. Record the applied
policy and the resolved configuration. If another turn starts, the previous
turn's final text and a clean process exit cannot close it. Keep incomplete
sessions visible and freeze a separate paired run after a policy change.

An ACP `end_turn` can carry a provider quota notice before the model finishes.
Use the complete bounded host notice or the driver's structured error. A mention
in an answer, a missing token count or a tool error cannot establish interruption.
Preserve any external verdict on the files in `cells[].status`. Exclude interrupted
turns from both sides of paired comparisons, count them once under `infra_failed`
and break them out under `provider_quota` and `interrupted_statuses`. Charge
observed tokens and calls. After capacity returns, freeze a separate run.

Count a `kb_explain` page with only complete `requires` bodies in
`prerequisite_only`. Count target delivery once when a non-spilled reply contains
the requested body, even when it also contains prerequisites. Neither count
establishes a successful task.

| Column | Definition |
| --- | --- |
| Task successes | Externally verified passes divided by planned first attempts. Include failed and missing cells in plan coverage. |
| Valid pass rate | Passes divided by completed passes plus completed failures. Show these counts, infrastructure failures, unknown outcomes and blocked cells. Timeouts are a subset, never an extra additive bucket. |
| Paired benefit | On jointly valid cells with identical task, host and repetition, count treatment-only passes, ties and baseline-only passes. Net successes equal wins minus losses. State the number of valid pairs. |
| Time | Summarize completed attempts and successful attempts separately. Compare time on jointly successful pairs only. State the number with timings. |
| Tokens | Use provider-reported input inclusive of cache reads and output. Show cached tokens as a subset. Keep cumulative snapshots once. Mark incomplete telemetry as a lower bound. Divide total observed spend by successes only with complete metering and nonzero successes. |
| Tool success | Match a call to its subsequent result on the same peer and RPC. Require the expected surface, valid response, completed effect, unique operation and expected knowledge schema. Errors and missing results remain attempts. Report successful calls, calls and the fraction of sessions with calls. Zero calls have no success rate. |
| Hardware | Report card allocation, elapsed lease time and independently replayed output TPS per physical D card. Retain service wall time and quality checks. Never rank on an exploratory peak. |

## Corrections

Use a single terminal business verdict per attempt. A post-verification metrics or cleanup exception adds an auxiliary warning. Only a demonstrated judge error permits a new verdict on the identical submission. Regrade every valid submission to the affected task under one new oracle and retain both verdicts. A fresh model attempt belongs to a new run. Avoid pooling different candidate, host, seed-policy or judge versions as repetitions.

Use `task-metrics` on frozen client receipts. The scorer checks each result against the schedule and sealed verdict. See [usage](usage.md) for the receipt layout and commands.

Compare `tools.knowledge_success_rate` and `tools.non_knowledge_success_rate`
with their call counts. A successful knowledge lookup says nothing about
remote execution. The session coverage denominator is the number of observed
tool logs, including empty logs. A missing log leaves a gap in coverage.
Match nonnegative integer peer numbers and typed integer or nonempty string
request IDs. A malformed reply cannot credit a request. An unusable call
identity invalidates that session's tool metrics and preserves the verdict.

For a knowledge explanation, a successful RPC can deliver only metadata or an
artifact pointer. The `tools.explain` breakdown counts a body only on a correlated
successful reply with `has_body=true` and `spill=false`. Its denominator includes
every explanation request, including errors and unanswered calls. Missing
delivery telemetry makes this rate unavailable. An inline body cannot establish
that the model used the right knowledge or solved the problem.
