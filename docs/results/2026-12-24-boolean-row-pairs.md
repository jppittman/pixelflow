# Mixed Boolean derivatives over 94 compiler decisions

On an M2 Max, a two-row policy selected from training inputs reduced execution time by **11.36% over pinned main** and **10.25% over the untrained integration** across the twelve 64×64 shaders. Search caps matched. Compile wall time was **3.10× main** and **1.06× the integration**. This experiment changes no production defaults.

## Did the original fit learn guard placement × eviction?

The [first-order fit](2026-12-24-joint-timing.md) accepted both proposals at epoch zero on separate evidence. The only guard trial used stock eviction. None of the six eviction trials reached the guard row. The model had no pair parameter. Its projection happened to combine two independently favorable decisions.

The prior diagnostic on the evaluation shader `rime_lace` found a repeatable interaction. With the stock extraction gate, times per output were 6.479 ns at stock, 6.487 with guards alone, 6.463 with eviction alone and 4.328 together. The signed mixed contrast was −2.142 ns per output. Both settings together beat both single changes in all eight blocks with either extraction gate. The improvement on this shader is real. Its discovery by the original fit was fortuitous.

In the training census, only `rows/guarded_waves` reached both decisions. The new scan measured four distinct programs on it. Over twelve confirmation processes the signed contrast divided by baseline had a median of +0.05%, with six positive and six negative values. There was no consistent timing evidence for this pair here.

## Discovery

The [experiment](../../pixelflow-pipeline/examples/joint/intent.md#pair-interactions) treats a complete stock price row and its first pre-update proposal as a binary selector. For two selectors the mixed Boolean derivative of an observation is

    Dxy f = f00 XOR f10 XOR f01 XOR f11

For example, f can record whether a later row was visited, membership in a program identity or whether the program beat baseline by more than 2%. The last bit depends on measurements. Even a purely additive timing effect can cross that threshold. Use a separate signed difference in femtoseconds per output for the continuous objective

    I = T11 − T10 − T01 + T00

This measures how much the second selector changes the first selector's effect. Negative I can just mean that one change offsets damage from another. A useful joint choice must also beat both single choices and stock. The scan executes legal discrete compiler settings. It constructs no polynomial expansion and takes no derivative of a physical clock.

| Observation | Count |
|---|---:|
| Distinct pairs, one training context per pair | 4,371 |
| Both rows seen in the initial census on that context | 3,358 |
| Both rows seen somewhere in the four settings | 3,359 |
| Nonzero mixed derivative of at least one row's visitation bit | 34 |
| Noncancelling timing comparisons | 126 |
| Stable signed interactions | 21 |
| Stable interactions where both changes beat each single and stock by over 2% in all repeats | 3 |
| Favorable interactions also winning on additional training inputs | 1 |

The initial plan samples by visitation only from 31 training inputs. It uses the conditional register-reuse census for move ordering, except in the comparison with reuse itself. Without overlap it tries a case reaching at least one row to catch enabling edits. Metal exposes only run height through this harness. Its 93 comparisons cannot measure interactions with CPU scheduling. The scan covers all pairs in **one direction and one context each**. It cannot establish independence elsewhere.

Each noncancelling quartet had 12 interleaved discovery rounds. The 126 measurable pairs spanned 37 rows and coincided here with nonzero one-hot identity parity. All were repeated in 12 fresh processes with 16 rounds per arm, shuffled jobs and new order seeds. We call an interaction stable when every repeat has the discovery sign and magnitude at least 2% of its own baseline. This descriptive screen has no multiple-testing guarantee. The threshold and transfer rule are exploratory. The repeated timings are observations of the same programs.

For the 21 stable pairs we also checked all 247 other training contexts with prior joint exposure. We repeated all 72 noncancelling cases by the same protocol. The selection script keeps negative interactions with joint wins exceeding 2% over all three alternatives in every repeat, then ranks by additional training contexts meeting that test. No validation or evaluation timing enters the choice.

## What the first-order fit missed

On `sequence/rest`, changing only `interleave.pair` slowed the program. Changing only `interleave.single` kept its image. Together they cut paired execution time by **29.98%**. The mixed derivative also exposed changes in whether eviction and store decisions ran. In the earlier first epoch the pair-price proposal lost all four distinct trials. The single-price proposal never changed code. The trainer rejected both.

Six of sixteen additional co-visited training kernels also produced consistent joint wins. Four had worse median performance with both changes. Six had cancelling timing contrasts. We froze just these two price rows on the stock integration. This selects one global pair by measured effects, without fitting a context-dependent interaction model.

## Evaluation

The [balanced comparison](../../pixelflow-pipeline/examples/joint_eval/compare.py) reused both prior release workers with identical hashes, matching source expressions, argument slots and search caps. It used six orderings, 216 fresh processes, 31 batches of 32 calls each. The aggregate is the geometric mean of per-shader medians of paired execution-time ratios. These evaluation shaders have been inspected in previous experiments. They were excluded from the selection code. The result is exploratory.

| Comparison | Execution time | Compile time | Different images |
|---|---:|---:|---:|
| Untrained integration vs main at `8f10d92ea` | −1.10% | +192.07% | 7 |
| Frozen pair vs main | −11.36% | +209.74% | 8 |
| Frozen pair vs untrained integration | −10.25% | +6.14% | 7 |

Dropping `rime_lace` leaves a 7.52% reduction vs main. Dropping any one timing repeat leaves an 11.27–11.43% reduction. The frozen pair and stock integration have the same 12 extracted expressions and 49,152 output words. Relative to main, both differ on 2,103 words, with maximum absolute change 0.00001622. No output-equality filter selected training examples. This measures individual shaders. Full-frame performance remains unmeasured.

An independent [four-way ablation](../../pixelflow-pipeline/examples/joint_eval/pair_ablation.py) ran 384 fresh processes over eight balanced blocks. Pooling identical programs within each block yielded the following changes against untrained integration. The [width probe](../../pixelflow-pipeline/examples/joint_eval/check_widths.py) compared emitted machine code to the same compiler with each width forced.

| Setting | Execution time | Vectors per iteration on all seven affected shaders |
|---|---:|---:|
| Stock | baseline | 2 |
| Pair price alone | +8.86% | 1 |
| Single price alone | 0% | 2 |
| Both | −10.06% | 4 |

The [selector](../../pixelflow-codegen/src/emit/select.rs) minimizes the [prices](../../pixelflow-search/src/egraph/decision/interleave.rs) of legal widths. The pair price now counts conditional arms. The single price is 1 + 4 × definitions + 4 × trips. The four-vector price stayed at 1. Changing two competitors allowed the third to win. This is a real interaction inside one scheduling decision. It does not establish a learned interaction across guard placement and allocation.

For example, Julia went from 4.77 to 9.82 ns per output with the pair price alone, stayed at the same code with the single price alone, and took 3.93 ns with both. Six shaders beat all three alternatives by over 2% in every block. Five kept identical code. `rime_frost_crystals` regressed by 4.04% vs stock in the primary comparison.

## Reproduction

Use the [original setup](2026-12-24-joint-timing.md#reproduction) to prepare the fit and the two comparison workers. The archived fit contains the original stock table, first proposal, setup and traces. For new measurements, choose a fresh output directory on a Mac with Metal. Run from the integration root, with `OUT` pointing to the original setup.

```sh
set -eu
ulimit -s 32768
E=pixelflow-pipeline/examples
P="$E/joint"
J="$E/joint_eval"
F="$OUT/fit"
R="$(mktemp -d)"
export CARGO_TARGET_DIR="$OUT/integration" RUSTC_WRAPPER=
cargo build --locked --release -p pixelflow-pipeline --features metal-schedule-bench --example joint_credit
measure_quartets() {
  "$CARGO_TARGET_DIR/release/examples/joint_credit" mixed \
    "$F/proposal-0.tsv" "$R/$1.tsv" "$R/$2.jsonl"
}
python3 -B "$P/plan.py" "$F" "$R/jobs.tsv"
measure_quartets jobs scan
python3 -B "$P/confirm.py" "$R"
for i in $(seq 0 11)
do
  measure_quartets "confirm-$i" "repeat-$i"
done
python3 -B "$P/interactions.py" "$R" "$F"
measure_quartets transfer transfer
python3 -B "$P/confirm.py" "$R" transfer
for i in $(seq 0 11)
do
  measure_quartets "other-$i" "other-$i"
done
python3 -B "$P/transfer.py" "$R" "$F"
python3 -B "$J/compare.py" "$R/pair.tsv" "$R/comparison" \
  --main "$OUT/upstream/release/examples/joint_eval" \
  --integrated "$OUT/integration/release/examples/paired_eval"
python3 -B "$J/verify.py" "$R/comparison"
python3 -B "$J/pair_ablation.py" "$F/stock.tsv" "$R/comparison" "$R/ablation"
python3 -B "$J/check_widths.py" "$R/comparison" "$R/ablation" "$R/widths"
```

Timing noise can change which interactions survive. The width check is specific to the interleave result. Use the archived `pair.tsv` for that check if a new fit selects a different pair.
