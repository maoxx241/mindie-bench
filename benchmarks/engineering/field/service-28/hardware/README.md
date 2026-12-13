# Service 28 hardware calibration

Run this private control from a reviewed benchmark commit. It compares the checked-in baseline,
reference and alternative implementation with real BF16 FIA. Keep the fixture out of candidate
bundles. No candidate code or candidate workspace belongs on the live worker.

Use a single reserved idle A3 device. Check host and container process lists and reservations before
and after launch. The test also takes a nonblocking per-device file lock in the container before
initializing the runtime. Supply the assigned node, physical device index and trusted revision.

```bash
set -eu
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
git archive "$REVISION:benchmarks/engineering/field/service-28" \
    public/solution.py public/traffic.json gold.py equivalent.py judge.py hardware |
    tar -xf - -C "$stage"
a3farm live-npu hardware/test_fia.py --repo "$stage" --node "$NODE" --device "$DEVICE" \
    --tag "service28-$(date +%s)-$$"
```

Each `FIA_RESULT` line records a causal reference, a sample of the output and the maximum error
over all valid tokens, heads and 128 channels. Zero Q and K give uniform weights. When V at
position t is base + t, the expected mean at query j is base + (kv − q + j) / 2. The absolute
tolerance of 0.25 separates adjacent prefixes. Four saved inputs and five synthetic batches cover
BSND and TND, dense storage and page sizes 16, 32 and 64. The reserved-column pair exercises a
shared prefix and two different legal tails after the last active page.

Count preflight rejections separately. A mismatched packed length or an out-of-range table entry
never reaches the device. Each accepted call uses eager FIA, including the operator inputs from
the two npugraph_ex samples. This calibration does not establish graph capture, dynamic GE
replay, model accuracy or performance. Keep CPU trial verdicts and these hardware controls separate.
