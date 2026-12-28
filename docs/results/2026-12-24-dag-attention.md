# Does the ordered DAG help the compiler choose a policy?

On twelve held-out 64×64 shaders, GF(2) attention cut execution time by **5.27% against upstream**. The earlier static table cut it by **14.07%**. On the same compiler, attention took **9.98% longer to execute than static**, with three wins, eight losses and one identical image. Keep the static control. There is no equal-wall-time win here.

The measured integration is `a3cc8e681`, including joint frame storage from the side branch. The upstream comparator is `d49fe65d0`. The later packed proposal scheduler is a separate opt-in change. None of these shader measurements use that scheduler. The shaders exercise the scalar compiler. This comparison cannot credit changes to the frame storage planner, GPU, or full Vesper scenes.

## Paired measurements

All arms used the same source and input bytes, 64×64 extraction and per-input ceilings. Each arm paid for selection and native emission in a fresh process. Attention also paid for encoding the DAG and installing the policy, median 143 µs. Checkpoint loading and Rust compilation were outside the timer. The limits are production limits, which can be much larger than 768 applications. None of the three arms received a shorter search allowance.

| Policy | Execution time vs upstream | Faster shaders | Median compile | Geometric mean compile ratio |
|---|---:|---:|---:|---:|
| Upstream | Reference | — | 3.74 ms | 1.00× |
| Earlier static weights | −14.07% | 11/12 | 11.26 ms | 3.46× |
| DAG attention with pair terms | −5.27% | 10/12 | 8.61 ms | 2.85× |

On an M2 Max we rotated through all six process orders. Each execution timing has 31 samples of 32 warmed lattice calls. We use the median paired ratio for each shader and the geometric mean across shaders. Compile medians are absolute times, so their ratios need not equal the geometric means. A byte-identical executable counts as a tie on the same input. With raw timing noise included the attention penalty against static is 10.13%. Omitting any one order leaves the attention result against upstream between −5.36% and −5.08%. This checks order sensitivity within one run. Independent machines and training seeds could give different results.

| Shader | Static vs upstream | Attention vs upstream | Attention vs static |
|---|---:|---:|---:|
| psychedelic_3ch_fused | -8.89% | +6.24% | +16.68% |
| pbr_3sphere_3light | -8.14% | -8.42% | -0.79% |
| rime_lace | -43.79% | -26.03% | +32.16% |
| julia_set | -21.76% | -3.14% | +21.35% |
| kaleidoscope_fold | -20.23% | -0.33% | +24.96% |
| metaballs | -3.96% | -6.28% | -2.14% |
| smoothstep_vignette | -2.30% | -1.11% | +1.19% |
| torus_slice | -8.84% | -8.16% | same |
| rime_snowflake | -24.74% | -0.60% | +31.04% |
| rime_fern | -4.26% | -18.14% | -13.85% |
| rime_frost_crystals | +4.52% | +14.25% | +9.33% |
| vesper_fractal_tree | -14.30% | -5.02% | +10.47% |

Attention produced ten different sets of active rows on the twelve inputs. Relative to the earlier fixed weights, seven extracted expressions, eleven executable images and six output arrays changed. Relative to upstream, 9,704 of 49,152 output words differed, with maximum absolute difference 0.02278256 on frost crystals. No nonfinite mismatch occurred. Finite differences stayed in the timing comparisons. Output diagnostics do not establish visual parity.

## What received credit

The 512-bit source query encodes ordered operator paths, literals, parameters, subexpressions, shared readers and named bodies. It excludes shader IDs, timing and runtime uniform values. Each of 94 rows has a learned binary column including a bias. The parity of its intersection with the query selects one of two price vectors for the whole compile. The rule and binding rows can also change the ordering of live candidates via a fixed key projection. The model learns the query factor. It does not learn arbitrary per-match keys or update the source query after each rewrite.

One complete training run used seed 20261224, 36 training inputs, eight validation inputs and no evaluation shaders as labels. We measured final execution under matched interventions. For two row selectors the four outcomes supply Boolean error bits and integer timing weights. Their mixed derivative is the XOR of the four bits. The exact change of the recorded loss includes the product of both selector changes and that derivative. The search tests individual columns and joint flips along shared query bits. It accepts only verified reductions of this loss. The hardware clock supplies measurements, and the derivative acts on the fitted loss.

- All 94 rows were visited. Of 436 single probes, 78 yielded distinct programs or schedules across 28 rows.
- All 4,371 row pairs were considered across sampled contexts. Of 5,076 records, 512 required uncancelled timing comparisons covering 188 distinct pairs. Five joint-only wins passed the separate confirmation. An unmeasured pair supplies no evidence of independence.
- The loss had 153 terms covering 32 rows. Thirteen updates reduced weighted error from 4,504,005 to 762,285. Eight moved two columns together, six across stages. Nineteen rows activated on training inputs, sixteen with expression bits. For the held-out comparison we clamped the thirteen budget rows to the platform defaults.
- There is evidence for joint effects involving extraction readiness and rematerialization. This run does not establish a learned guard-placement and eviction interaction. Joint updates can also reduce independent residuals.
- Eight-case validation averaged **+10.16%** against the integrated default, driven by a **+93.96%** regression on redundant. The attention result is the prespecified fit, with no checkpoint selection on the twelve shaders.

## Controls and the failure to choose vector grouping

Each line is a separate six-order comparison with the full attention policy. Negative values favor attention. The six comparisons together used 1,296 process records.

| Comparison with full attention | Execution time of attention vs control |
|---|---:|
| Earlier static checkpoint | +9.98% |
| Static table fitted from these very same timing records | +9.47% |
| Zero source query with learned biases | −1.81% |
| Fit using only first-order measurements | −3.96% |
| Keep DAG row choices and remove live rule and binding priorities | +0.05% |
| Earlier upstream at 8f10d92ea | −5.46% |

The matched static table alone cut execution by 13.38% against current upstream. Removing lace reverses the source-query advantage to a 0.88% penalty. Live priorities changed two images and added 12.4% compile time. This gives little evidence of a general gain from the current key projection.

Forcing both interleaving rows on was beneficial in two training cases. In the recorded loss, the pair contributed 227,058 units of improvement on two_planes and 149,778 on warped. Yet the combined loss charged net regressions of 367,767 and 3,364,622. Several comparisons measured interleave.pair with interleave.single off. Those penalties still entered the sum when both were on. The fit left both off in these cases. Summing overlapping measurements can give the wrong sign for a composed policy. These loss units are not direct end-to-end speedups.

The next discriminating test is to use the derivative for proposing edits, then remeasure the complete proposed policy on the affected training inputs before accepting it. Keep the held-out shaders out of that decision.

## Reproduction

Use the measured revision a3cc8e681 in an isolated checkout on native Apple Silicon. Copy pair_loss.py and the revised attention_audit.py from the package analysis directory into the joint and joint_eval directories respectively. These two reporting scripts postdate the measurements. The package includes the fixed table, learned columns, raw timing groups, mixed derivative replay and the per-shader machine images. Use the package README for offline verification. Training uses hardware and may produce different columns. These commands use a fresh temporary upstream checkout and the same fixture macro on both sides. The original run reused the fixture macro built at 8f10d92ea. The comparator checked source and input digests against d49fe65d0 before accepting every measurement.

```sh
set -eu
export RUSTC_WRAPPER=
OUT="$(mktemp -d)"
E=pixelflow-pipeline/examples
J="$E/joint_eval"
export CARGO_TARGET_DIR="$OUT/integrated"
cargo run --locked --release -p pixelflow-pipeline --features metal-schedule-bench \
  --example joint_credit -- attention "$OUT/fit" 20261224 1 6 16
python3 -B "$E/joint/mixed_audit.py" "$OUT/fit" "$OUT/pairs"
python3 -B "$E/joint/head_audit.py" "$OUT/fit" "$OUT/fit/heads"
python3 -B "$E/joint/pair_loss.py" "$OUT/fit/heads" interleave.pair interleave.single
git worktree add --detach "$OUT/base" d49fe65d0
mkdir -p "$OUT/base/$J"
cp "$E/joint_eval.rs" "$OUT/base/$E/"
cp "$J/main_backend.rs" "$OUT/base/$J/backend.rs"
(cd "$OUT/base" && CARGO_TARGET_DIR="$OUT/upstream" cargo build --locked --release \
  -p pixelflow-pipeline --example joint_eval)
MACRO="$(find "$OUT/upstream" -name 'libpixelflow_compiler-*.dylib')"
python3 -B "$J/build_paired.py" "$MACRO"
python3 -B "$J/compare.py" "$OUT/fit/heads/dag.json" "$OUT/repeat" \
  --reference "$OUT/fit/frozen.tsv" --main "$OUT/upstream/release/examples/joint_eval" \
  --integrated "$OUT/integrated/release/examples/paired_eval"
python3 -B "$J/verify.py" "$OUT/repeat"
python3 -B "$J/attention_audit.py" "$OUT/repeat"
```

This reproduces the matched-data control. For the earlier fixed table substitute the archived static.tsv at the reference argument. The training clock retried 35 rejected groups in the successful run. Earlier interrupted attempts were excluded. The same five graphics test failures occurred before and after integrating frame storage, three selected-program digests and two noise checks. The assertions are unchanged.
