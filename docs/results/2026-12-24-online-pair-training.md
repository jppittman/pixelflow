# Learning mixed decision effects inside the trainer

The second-order fit identified a repeatable interaction between exploration and extraction on one training kernel. It rejected that combination across the corpus. **No cross-stage pair survived in the frozen model.** The two surviving pair updates price different vector groupings at the same scheduling step.

## Twelve evaluation shaders

The raw second-order checkpoint exceeded the pinned main budget on `rime_lace`. Its application cap rose from 80,000 to 200,000, iterations from 50 to 100 and minted classes from 2,000 to 5,000. The check stopped the comparison. Following the preset protocol, we restored all 13 budget rows to stock in both matrices, changing only `exploration.rapid.loss` in second order and `exploration.classical.loss` in first order. All three caps then matched main on all twelve shaders. The results below are for those constrained matrices.

| Comparison | Execution time | Compile time | Faster shaders |
|---|---:|---:|---:|
| First order vs pinned main | −0.10% | +15.61% | 6/12 |
| Second order vs pinned main | **−14.36%** | **+244.34%** | 11/12 |
| Second order vs first order | −13.97% | +200.32% | 12/12 |

The second-order policy reduced execution time at equal search caps. The compile wall times differed substantially. Median compile times across shaders were 3.76 ms on main, 4.22 ms with first order and 11.20 ms with second order. Most of the second-order compile time went to selection. Leaving out one timing block at a time gave reductions of 14.25–14.53% vs main. Excluding `rime_lace` left a 10.90% reduction. `rime_frost_crystals` regressed 3.94%. Against main, 2,632 of 49,152 output words differed, with maximum absolute difference 0.00002784. No nonfinite mismatches were observed.

A separate six-order comparison removed only the interleaving updates while retaining the five independent non-budget row updates. With the pair removed, the policy used 4.43% less execution time than main. With the pair present it used 14.01% less than main and **10.00% less than the removal control**. This is an ablation of the observed policy. The policy obtained by retraining without pair updates can differ.

In 384 fresh processes, changing the pair price alone increased execution time by 10.23%. Changing only the single price left all images identical. Changing both reduced time by 10.27% with identical programs treated as ties. Forcing each legal width independently reproduced the seven changed programs at two, one, two and four vectors per iteration respectively for the four corners. Six got faster. All twelve extracted terms and outputs agreed across the two endpoint policies.

## What survived

The audit counted 4,371 pairs each epoch, 10,270 four-way comparisons including repeats, 1,148 requiring clocks. In 297 cross-stage pair and epoch combinations the four programs left a measurable contrast. Four candidate cases cleared the signed timing criteria but failed the incumbent Boolean derivative test. Three pairs passed confirmation in the first epoch. None passed in the second.

Independent repeats on the triggering training inputs gave the following results. Joint advantage is relative to the best of the other three settings. The last column requires the Boolean and both timing tests.

| Pair | Kernel | Median signed contrast / baseline | Median joint time change | Qualified repeats |
|---|---|---:|---:|---:|
| Interleave pair × single | sequence/warped | −27.39% | −15.52% | 12/12 |
| Carry tie × eviction | probe/bands | −7.77% | −7.78% | 11/12 |
| Extraction choice × binding priority | sequence/warped | −4.55% | −2.83% | 8/12 |

Extraction choice × binding priority won against both single changes and the incumbent on that input in all 12 checks. Its addition to the interleaving policy reduced the mean training improvement from 3.97% to 3.68% across all 36 inputs. The trainer correctly rejected that global addition under its objective. Guard placement × eviction passed the complete test only once in 72 first-epoch retests on six training inputs. Its second-epoch direction cancelled by program identity on all six.

The chosen first-epoch union contained the two interleaving rows and six marginal rows. Its mean training time dropped 4.75% vs 1.41% for the same epoch's marginal proposal. Epoch two retained that incumbent. Both validation checkpoints were identical but their measured means ranged from 4.64% faster to 2.78% slower than stock, largely due to a single `pixels/terraces` measurement. The validation selector chose the faster observation. These are noisy validation estimates and one training seed. The independent shader runs test the frozen policy. Reproducibility of learned weights across training sessions remains open.

## How the test works

The [earlier screen](2026-12-24-boolean-row-pairs.md) selected one pair outside the training loop. The [online trainer](../../pixelflow-pipeline/examples/joint/intent.md#learning-pair-interactions-during-the-fit) now recomputes mixed effects around the actual incumbent and uses its selection to generate the next epoch's price vectors. A selector changes one complete row across the entire compilation. The output is a fixed table of 486 integer coefficients. There is no pair scan at rendering time.

Both modes started with the same stock prices, seed 20261224, 36 training kernels, eight validation kernels and two epochs. The extra [probes](../../pixelflow-pipeline/examples/joint/probes.rs) increased stock exposure to both guard placement and eviction from one to six training kernels. The validation probe remained outside all price updates. The first 435 marginal interventions matched in kernel, row, other sampled prices and order seed. Later choices can diverge as the incumbent changes. This comparison matches training inputs and epoch count. Second order spends substantially more offline compute.

Each epoch tries every pair of 94 rows. It uses a single proposal direction per row. The first context comes from visitation and marginal influence, with no timing sign preference. For a noncancelling first context it tries up to six training inputs. A first-case cancellation can hide an interaction elsewhere. Three of the training inputs exercise Metal run height. That adapter exposes only one row. The 93 pairs involving it cannot give cross-stage evidence in this harness.

For a fixed input and the four legal compiler configurations, let b be the Boolean observation that a program is over 2% faster than the incumbent. The [update](../../pixelflow-pipeline/examples/joint/train/second.rs) requires all three conditions.

1. The Boolean mixed derivative b00 XOR b10 XOR b01 XOR b11 is one.
2. T11 − T10 − T01 + T00 is more negative than 2% of T00.
3. T11 beats the best of the other three measured times by more than 2%.

The first condition intentionally misses some useful combinations when precisely one single change and the combination both win. Integer timing differences supply the sign and magnitude. A positive case triggers two more trials. Rank proposals by the sum of median confirmed gains. Each proposed addition then competes on all 36 training kernels before joining the pair projection. Compare the incumbent, individual updates, pair updates and their union. Use the winner for the next epoch. Freeze by mean relative execution time against stock on the eight validation kernels. Stock can win.

The [audit](../../pixelflow-pipeline/examples/joint/mixed_audit.py) labels stages only after training. It classifies guard placement, interleaving, sweep and induction as scheduling, distinct from allocation. It reports both cross-stage and within-stage pairs. Counterfactual tables remove the indicated proposals while replaying the remaining accepted endpoint choices. These are fixed-policy diagnostics. Retraining can follow a different path.

## Measurement and integrity

The original two second-order attempts stopped when a reference kernel changed from 2.157 to 10.010 ns. Neither attempt supplied any training labels to the final run. The [interleaved lattice benchmark](../../pixelflow-pipeline/src/jit_bench/lattice.rs) now checks the original calibration before and after each timed two- or four-program intervention. It rejects the whole group on a shift greater than 50%, logs the rejection, and aborts after eight consecutive failures. Replicas with cancelling identities need no timing. Sequence, tile and GPU measurements keep their respective timing paths.

The twelve CPU evaluation shaders were excluded from both fits, their candidate ranking and checkpoint selection. The suite has been examined previously, so this is a repeat benchmark. The [comparison](../../pixelflow-pipeline/examples/joint_eval/compare.py) uses the same two release binaries as the prior study, including the upstream macro expansion. The main worker is pinned at `8f10d92ea`. Each shader uses six balanced process orders and 31 batches of 32 calls in each process. The aggregate is a geometric mean of per-shader medians of paired time ratios at 64×64 on an M2 Max. Search ceilings and compile wall time are separate measures. This study does not measure full frames or web performance.

The checked run stopped in epoch two after eight failed clock checks. We verified the medians and derivatives of the already bracketed 8,905 quartets and 1,155 trials. The resume worker used a longer backoff on the same eight-attempt limit. It matched prices, actions, seeds and corpus, reconstructed the complete prefix and independently measured the missing jobs. All rejected groups were excluded. Fresh-process confirmations also discarded workers that failed the clock test. A final replay reproduced every fit file byte for byte.

First-order training took 15.7 seconds. The checked second-order fit consumed about 400 seconds of process wall time including the resume, excluding earlier failed runs, rebuilds and diagnosis.

## Reproduction

Build the paired workers using the [original instructions](2026-12-24-joint-timing.md#reproduction), keeping their target directories. Use a fresh working directory, a Mac with Metal and a quiet machine.

```sh
set -eu
ulimit -s 32768
E=pixelflow-pipeline/examples
J="$E/joint_eval"
R="$(mktemp -d)"
export RUSTC_WRAPPER= CARGO_TARGET_DIR="$OUT/integration"
cargo build --locked --release -p pixelflow-pipeline --features metal-schedule-bench --example joint_credit
FIT="$CARGO_TARGET_DIR/release/examples/joint_credit"
for mode in first second
do
  "$FIT" "$mode" "$R/$mode" 20261224 2 6 16
done
python3 -B "$E/joint/audit.py" "$R/first" "$R/first.tsv"
python3 -B "$E/joint/mixed_audit.py" "$R/second" "$R/audit"
for mode in first second
do
  python3 -B "$J/controls.py" "$R/$mode/stock.tsv" "$R/$mode/frozen.tsv" "$R/$mode"
done
python3 -B "$J/compare.py" "$R/second/fixed.tsv" "$R/results" \
  --reference "$R/first/fixed.tsv" --main "$OUT/upstream/release/examples/joint_eval" \
  --integrated "$OUT/integration/release/examples/paired_eval"
python3 -B "$J/verify.py" "$R/results"
python3 -B "$E/joint/recheck.py" "$FIT" "$R/second" "$R/confirmation"
```

With `--reference`, the historical `stock` column in the raw comparison files contains the supplied frozen reference. The manifest records its hash. For a removal diagnostic apply the same budget control to `without-cross.tsv` or `without-pairs.tsv` in a fresh directory and pass its `fixed.tsv` as the reference. A new fit may produce different checkpoints even with the same seed because the reward comes from hardware.
