# Which compiler choices earned the speedup?

On this ARM64 Mac, the matched-credit fit took **7.73% less execution time than the previous learner** on twelve 64×64 shaders. It still took **2.19% more time than the frozen static weights**. Keep the static checkpoint for this set. No default was changed.

The clearest win was learning to change two loop prices together. That decision applied to every shader. The three decisions learned from the expression made the result **1.30% slower** than keeping only the constant decisions. They changed seven images and lost on all seven. This is one fit on a small corpus with repeated reuse of the same evaluation suite across experiments. It provides little evidence for generalization.

## Held-out execution

The primary comparison used upstream `d49fe65d0`, the earlier constrained static prices, and the new model. Each row below compares the exact same new checkpoint with a reference in the same run. A negative number means less time. The compile column includes query construction, selection and native emission.

| Reference | Execution time change | Faster / identical code / slower | Compile time ratio |
|---|---:|---:|---:|
| Upstream main | −12.73% | 8 / 2 / 2 | 3.208× |
| Static weights | +2.19% | 2 / 0 / 10 | 0.926× |
| Previous DAG learner, reloaded on this build | −7.73% | 8 / 1 / 3 | 1.129× |
| Integrated compiler defaults | −11.82% | 8 / 3 / 1 | 1.086× |
| Same new learner with structural bits zeroed | +1.30% | 0 / 5 / 7 | 0.979× |

Static itself took 14.93% less execution time than main. Median compilation across shaders was 3.72 ms for main, 11.32 ms for static and 10.26 ms for the new fit. Encoding and installing the head took a median 144 µs. The unmodified integrated defaults already took 2.94× main's compile time by paired geometric mean. The head explains only part of the compile gap. **Equal search limits do not imply equal wall time.**

All six process orders were measured per shader with 31 batches of 32 executions per process. Each three-way comparison used 216 fresh processes. Use the geometric mean of per-shader median paired ratios and count equal machine images as ties. Ratios measured in separate pairings need not divide exactly. The raw new-versus-main result was −12.84%. Dropping one repetition at a time put the raw new-versus-static gap between +1.98% and +2.39%. Removing `rime_lace` gives −9.15% versus main and +2.35% versus static with ties. These checks describe timing sensitivity on this suite.

All arms used identical source and binding bytes and actual 64×64 extraction. For five shaders the limits were 80,000 applications, 50 iterations and 2,000 minted classes. Six used 200,000, 100 and 5,000. One used 265,600, 100 and 6,640. There were no timeouts. All 12 stayed in the results. Against main, 3,226 of 49,152 output words changed, with maximum absolute difference 0.00001622. Against static, 1,808 changed with maximum 0.00002784. These are scalar shader measurements. They do not measure full Vesper frames or browser rendering.

### Execution time by shader

| Shader | Static vs main | Matched vs main | Matched vs static |
|---|---:|---:|---:|
| `psychedelic_3ch_fused` | -10.72% | -12.74% | -0.82% |
| `pbr_3sphere_3light` | -9.24% | +0.52% | +10.05% |
| `rime_lace` | -44.61% | -43.92% | +0.43% |
| `julia_set` | -22.71% | -21.77% | +0.32% |
| `kaleidoscope_fold` | -20.69% | -20.07% | +0.78% |
| `metaballs` | -6.87% | -5.84% | +1.09% |
| `smoothstep_vignette` | -5.07% | Same code | +2.88% |
| `torus_slice` | -7.80% | Same code | +9.21% |
| `rime_snowflake` | -24.30% | -25.23% | -2.05% |
| `rime_fern` | -4.54% | -0.79% | +3.31% |
| `rime_frost_crystals` | +3.11% | +4.97% | +1.35% |
| `vesper_fractal_tree` | -13.98% | -13.42% | +0.48% |

## Which decision mattered?

After freezing the head, remove each of the two learned constant updates separately. For each update, run its four settings with every other selector, including subsequent changes on overlapping rows, left in the final context. Across eight blocks each setting occupies each position twice and has balanced predecessors. Verify all installed prices, the input, the final emitted endpoint, each search limit and the measured output. Pool identical code per block before taking ratios.

| Constant price changes retained | Neither | First only | Second only | Both |
|---|---:|---:|---:|---:|
| `interleave.pair`, `interleave.single` | 1.000 | 1.0765 | 1.000 | 0.8906 |
| `allocation.rematerialize`, `allocation.retie` | 1.000 | 0.9902 | 0.9999 | 0.9905 |

For interleaving, seven programs changed. On six, the joint setting beat the best other setting by over 2% in at least five of eight blocks. On `rime_frost_crystals` the joint setting lost by about 4%. The remaining five emitted identical code under all settings. All four settings preserved the selected expression and output on all twelve shaders.

`julia_set` illustrates why the single-change estimates fail. The median times below are per output. We identified grouping by matching machine code against separate forced-width compiles.

| Pair price changed | Single price changed | Vectors per trip | ns/output |
|---|---|---:|---:|
| No | No | 2 | 4.734 |
| Yes | No | 1 | 9.546 |
| No | Yes | 2 | 4.687 |
| Yes | Yes | 4 | 3.841 |

On all seven affected shaders, raising the cost of the two-vector option made one vector preferable. Raising the one-vector cost as well exposed the four-vector schedule. The single-price change by itself emitted exactly the same code as the starting program. The frozen static table already contains both interleave prices.

The allocator pair had no comparable held-out joint wins. The effect of both updates together was close to rematerialization alone. These measurements preserve the later query-specific flip on rematerialization. Turning off that constant update can therefore turn rematerialization on for particular inputs. The two direction effects cannot be added.

## What was learned

The experiment starts at `9f55ac7c5`. The implementation is `52c4dc707`. It retains the existing legal compiler and uses the 512-bit ordered source DAG query with a constant and a parity column for each of the 94 rows. The later experimental packed proposal scheduler stays off. The rule and binding live priorities were available during training. Neither was selected in this fit.

1. Hold the 13 platform search-limit rows fixed throughout collection, fitting and evaluation. Import the [previous experiment](2026-12-24-dag-attention.md)'s exact candidate values for the other 81 rows. The earlier training labels never enter the fit. An initial diagnostic with a different proposal stream was set aside before fitting.
2. Probe the same starting policy with one row changed or with all four settings of two rows. The stock census reached 93 rows on 36 training inputs. Move ordering was dormant. We probed it on reuse sites without forcing a different reuse policy. The three guided training cases retain their own 24-application environment. Other cases retain their original budgets. The training corpus includes Metal, named rows, tiled, temporal and scalar inputs.
3. The bounded screen visited 358 single contexts. 80 free rows were observed in the single probes and 21 changed programs. All 3,240 free pairs entered the screen. Only 147 distinct pairs needed hardware timings. There were 468 timed quartets and 3,294 algebraic cancellations. The first cancellation can end the search for a pair on the first input. This can miss interactions elsewhere. There were up to six contexts, 16 timing rounds and 22 clock block retries in collection.
4. Use the [mixed Boolean derivative](../../pixelflow-pipeline/examples/joint/train/second.rs) of the 2% improvement predicate, signed timing contrast, a joint improvement over each corner and two confirmation trials to nominate joint directions. %guided/envelope% nominated the interleave pair with 17.97% median gain over its best alternative. %probe/bands% nominated the allocator pair with 3.38%. A clock measurement supplies an observation. The derivative applies to the Boolean predicate.
5. The [matched trainer](../../pixelflow-pipeline/examples/joint/train/attention/matched.rs) used 35 single observations above threshold and the two joint observations to propose seven edits. A constant and one structural query bit compete for each. Recompile both the current policy and each proposed change with all earlier accepted choices active. For each trial sum relative execution savings once per affected input. Unchanged programs receive zero. Accept the larger of the two median totals across three repetitions only above 20,000 summed ppm, about 0.056 percentage points averaged over 36 cases. This is a greedy measured update. The nomination screen is fixed at the initial policy. It can miss an edit that becomes useful after an earlier change.
6. Of 789 update comparisons, 417 had identical code. Five edits survived. Both pairs won as constants. Bit 131 controls `exploration.peel.skip` and `costs.extraction.run_shared`. Bit 177 flips `allocation.rematerialize` on top of its constant. The eviction and guard candidates failed. On the 12 shaders the first bit fired only on `rime_fern`, the second on six shaders, giving three distinct policies. The expression-dependent changes cost the most versus the constant head on `torus_slice` (+9.90%).
7. Save the head and bias-only control before independent measurement. Fresh mean savings versus integrated defaults were 5.52% on the 36 training cases and 0.32% on eight validation cases. The bias-only control saved 1.08% on validation. No validation or evaluation result selected a checkpoint. The 12 shaders were evaluated after freezing, followed by the diagnostic removals.

The [independent replay](../../pixelflow-pipeline/examples/joint/matched_audit.py) reconstructed proposals, supports, repeated totals and both checkpoints. The [four-setting replay](../../pixelflow-pipeline/examples/joint_eval/check_bias.py) checked the installed coefficients and timing ratios. Fourteen targeted library tests, twenty trainer tests including the Metal test and one evaluation wiring test passed. Production defaults are unchanged.

## Reproduce on an ARM64 Mac with Metal

Use the experiment checkout and set EVIDENCE to the extracted directory. Training uses fresh hardware observations and can produce different checkpoints. To reproduce evaluation of the frozen model, use the archived heads/dag.json instead of fitting again. The measured run reused the fixture macro from 8f10d92ea with the d49fe65d0 comparator. The runner checked the resulting source and input digests on every process.

```sh
set -eu
ulimit -s 32768
export RUSTC_WRAPPER=
OUT="$(mktemp -d)"
export CARGO_TARGET_DIR="$OUT/integrated"
E=pixelflow-pipeline/examples
J="$E/joint_eval"
cargo build --release --locked -p pixelflow-pipeline --features metal-schedule-bench --example joint_credit
TRAIN="$CARGO_TARGET_DIR/release/examples/joint_credit"
"$TRAIN" collect-matched "$OUT/train" 20261224 1 6 16 --directions "$EVIDENCE/original-proposal.tsv"
"$TRAIN" fit-heads "$OUT/train" "$OUT/heads"
python3 -B "$E/joint/matched_audit.py" "$OUT/train" "$OUT/heads" "$EVIDENCE/original-proposal.tsv"
git worktree add --detach "$OUT/base" d49fe65d0
mkdir -p "$OUT/base/$J"
cp "$E/joint_eval.rs" "$OUT/base/$E/"
cp "$J/main_backend.rs" "$OUT/base/$J/backend.rs"
(cd "$OUT/base" && CARGO_TARGET_DIR="$OUT/upstream" cargo build --locked --release -p pixelflow-pipeline --example joint_eval)
MACRO="$(find "$OUT/upstream" -name 'libpixelflow_compiler-*.dylib')"
python3 -B "$J/build_paired.py" "$MACRO"
python3 -B "$J/compare.py" "$OUT/heads/dag.json" "$OUT/run" --reference "$EVIDENCE/static.tsv" \
    --main "$OUT/upstream/release/examples/joint_eval" --integrated "$CARGO_TARGET_DIR/release/examples/paired_eval"
python3 -B "$J/verify.py" "$OUT/run"
python3 -B "$J/attention_audit.py" "$OUT/run"
```

For the diagnostic on the archived fit, use that checkpoint in the comparison. The removal command requires both constant changes to have been learned.

```sh
python3 -B "$J/pair_ablation.py" --remove-bias "$OUT/run" "$OUT/loops" interleave.pair interleave.single
python3 -B "$J/check_bias.py" "$OUT/run" "$OUT/loops"
python3 -B "$J/check_widths.py" "$OUT/run" "$OUT/loops" "$OUT/widths"
python3 -B "$J/pair_ablation.py" --remove-bias "$OUT/run" "$OUT/allocator" allocation.rematerialize allocation.retie
python3 -B "$J/check_bias.py" "$OUT/run" "$OUT/allocator"
```
