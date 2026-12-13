# CPU verifier runtime

The active CPU repair tasks live in [zh-vague](../zh-vague). This directory
provides a locked interpreter for the judge. Keep the source repository, task
oracles and reports outside the agent's read grants.

## Create the isolated runtime

The current recipe locks CPython 3.13.12, torch 2.10.0, NumPy 2.3.5 and their
transitive packages for macOS arm64. `runtime/uv.lock` includes the artifact
hashes. It deliberately does not install into the benchmark/component/native
host environment.

Use an explicitly installed Python 3.13.12 and a new owned destination:

```sh
python3 tasks/cpu/setup_runtime.py \
  --python /absolute/cpython-3.13.12/bin/python3.13 \
  --destination /absolute/new-owned-cpu-runtime
```

This runs `uv sync --locked`, records stdout/stderr, probes a genuine CPU
tensor and saves the interpreter/package/lock identity in
`runtime-manifest.json`. A destination that already exists is rejected; failed
setup evidence is retained. No global Python, personal profile or existing
benchmark environment is modified.

This lock is specific to macOS arm64. Other platforms need an explicitly
reviewed CPU-wheel lock and a new runtime/proof; do not silently select a
different wheel backend or relabel this proof.

## Recheck one registered L2 task

Use the repository configured in the task manifest with its pinned source
commit available. Run these commands from the bench checkout. Choose a new
output directory for each recheck.

```sh
export MINDIE_BENCH_CPU_PYTHON=/absolute/new-owned-cpu-runtime/venv/bin/python
id=mtp-draft-slot-mapping-capacity-zh-vague
uv run mindie-bench soundness --task "tasks/zh-vague/$id" --tier l2 \
  --config configs/example.toml --recheck --output "reports/rechecks/$id"
```

The controller checks the unmodified source and the reference patch with the
sealed verifier. The separate recheck leaves the registered receipt untouched.
See [the audit procedure](../../docs/task-quality.md) for full-bank coverage.
CPU tests cannot establish NPU throughput, HCCL behavior or model quality.
