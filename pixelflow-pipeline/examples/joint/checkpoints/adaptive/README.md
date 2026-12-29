# Static plane selection

The adaptive checkpoint changes two decisions in the static policy. The
first admits the shared pass. The second compares its complete program
against the tree result using work charged once per live producer. Both
decisions use the [extraction matrix](../../../../../pixelflow-search/src/egraph/decision.rs).

In the old policy, the shared pass cost four times the live class count
against a keep-tree cost of one. Every nonempty graph skipped refinement.
Enabling the pass alone left a comparison priced at twice the tree work
plus four times the node count, which still picked the tree.
The [interventions](gate-swaps.csv) on a 960×540 Rime frame left 25 input
planes in either single intervention. Changing both selected four planes.
All six index tables survived in every case.

The adaptive policy sets `run_shared.fixed` to 4,096 and
`keep_tree.classes` to one. The other terms of both rows are zero.
The shared pass runs on a tie, subject to the normal limits. The choice
row uses only the DAG column. The threshold was chosen on these workloads.
It lives in the checkpoint and has no special case in the compiler.

## Rule vocabulary

The [original ranker](82fc1656e0c18cdc/rank.json) retains the exact bytes
used in the measurements below. The [current ranker](rank.json) targets
the ordered rule IDs of `385c778850be41d4`. This migration copied all 81
old entries by canonical label, including 50 fitted gates. Inserting
`subtract-self`, `subtract-zero`, `add-difference`, `difference-add` and
`equal-branches` shifted the entries from `fma-fusion` onward. The appended
`NegMulAdd` operator keeps all prior operator indices intact and adds
`neg-fma-fusion` immediately after `fma-fusion`. The appended `IDot`,
`UDot`, `UIDot` and absolute-comparison operators likewise keep the earlier
indices. The rules `prune-proven-compare`, `prune-constant-if` and
`factor-decomposition` precede `differentiate`, and the six absolute
fusions (`abs-diff-fusion` through `abs-ge-fusion`) follow it. Each new
entry has no gate and receives the usual neutral priority of one.
No earlier measurements have been assigned to those rules.

The loader requires the exact current fingerprint, labels and operator
vocabulary. The [runner regression](../../train/attention/preunion/joint_sweep/direct/ranking/tests.rs)
checks the original ordered fingerprint and every migrated gate. The runner
and trace use stable rule IDs to select a gate even when a frame contains
just a subset of the rule declarations. The extra `pair-folds` operation
in product traversal has no fitted gate. Unknown operations fail loudly.
The larger rule set can change a budgeted search even with identical
weights. Use the original file with its matching compiler to reproduce
the historical runs.

## Replay on the training target

From the repository root, use an Apple Silicon host with the original CPU
target prices. The audit validates the rule vocabulary, ordered operations,
policy schema and 768-application allowance. It writes new archives in a
fresh directory. The timing pass checks them before recording observations.

```sh
set -eu
rows=$(mktemp -d)
cp pixelflow-pipeline/examples/joint/checkpoints/adaptive/*.json "$rows/"
export PIXELFLOW_SATURATION_CEILING_MS=15000
cargo run --locked --release -p pixelflow-pipeline --example joint_credit -- preunion rows-adaptive-audit "$rows"
for arm in original adaptive; do
    PF_COMPARE_BLOCK=0 cargo run --locked --release -p pixelflow-pipeline --example joint_credit -- preunion "rows-priced-static-${arm}-single" "$rows" > "$rows/$arm.jsonl"
done
```

The [original](static-original.json) and [adaptive](static-adaptive.json)
policies use the same hardware prices and [ranker](rank.json). Both must
be loaded. The ranker orders legal edits before union. A checkpoint on its
own only installs prices and extraction decisions.

## Prior measurements on the linked CPU scene

The handoff used the joint installer on the incremental extraction line
merged in [#1685](https://github.com/jppittman/pixelflow/pull/1685).
Five passes over 123 uniform sets with 12 workers measured binding and
rendering. [Median and p95](rime.csv) were 42.44 and 52.61 ms for old
static, 12.55 and 16.67 ms for adaptive and 11.75 and 14.69 ms for the
ordinary platform policy. This is why platform remains the default.
None of the adaptive frame hashes matched platform. Visual equivalence
was unverified and every timing was retained.

The [twelve 64×64 archives](shader-totals.csv) were unchanged between
original static and adaptive (`classes4096`). Median suite compilation
was 72.63 and 72.90 ms respectively. These counters and timings concern
the saved workloads. A live game may also pay for scene creation, input
handling, audio and presentation.
