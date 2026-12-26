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
