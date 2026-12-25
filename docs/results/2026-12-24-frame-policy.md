# Can the fitted compiler choose which frame tables to keep?

**Yes. Keep this checkpoint experimental.** The compiler learned to skip one index table on a named reduction while retaining tables on the other three packed CPU inputs. That choice helped in isolation. The combined fit still lost to the frozen static prices on all twelve scalar shaders.

## One model through the frame

The [frame path](../COMPILER_PATHS.md#one-selected-model-per-cpu-frame-compilation) starts with one ordered 512-bit query of the packed source DAG. It selects coefficient rows at compile time. A frozen GF(2) rank table scores individual rewrite proposals in the existing legal search. Its budget query and binding keys are distinct from the whole-expression query. The 43 named-operand interactions provide a fixed prior on this ARM64 build. Only the selector columns were fitted here.

[Cofactors](../../pixelflow-search/src/runtime/tiles/cofactor.rs) prove reader demand. [Index offers](../../pixelflow-search/src/runtime/tiles/indices.rs) enter the same [extraction](../../pixelflow-search/src/egraph/extract/storage.rs) as direct computation and spatial storage. Each distinct guarded root gets its own extraction. Only selected producers compile. The chosen rows also reach producer and residual search, cache pricing, calls, tiling, guards, interleaving and allocation. At bind time the selected CPU plan produces immutable snapshots. No learning or new search occurs there.

In this historical run the explicit path bypassed AOT and JIT entries. The [later image decision](2026-12-24-rime-search-inventory.md) exposes loaded code to both policies. Permanent keys for arbitrary callbacks remain outside the experiment. Demand above five predicate atoms stays conservative. Separate proposals can still overcharge shared producers. Metal and WebGPU continue to use spatial storage. The Metal training harness now measures all four combinations of two choices and compares actual source and grid.

## What the trainer learned

The [matched experiment](2026-12-24-matched-credit.md) now includes three training scenes and a fourth validation scene. Each scene binds four changing values and renders at 64×32 on one worker. Cancellation compares guards, slots, binding layout, producer images, residuals and sampled outputs. Differences remain in the measurements. The normal configured scene API reproduced the explicit fit on all four scenes. A separate high-read-price control removed all five tables, confirming that the decision reaches execution.

* The census reached 93 of 94 rows over 39 training cases. Thirteen limit rows stayed fixed. The initial screen covered all 3,240 pairs among 81 adjustable rows using the same price directions as the previous experiment. Of these, 152 pairs reached timing in at least one context. There were 478 timed quartets and 3,344 algebraic cancellations. A screen can stop early, so this is sparse coverage of contexts.
* The mixed Boolean derivative acts on the measured improvement predicate. Signed timing contrast and two repeats check nominations. Four pairs cleared that screen. Only the interleave pair survived the combined-policy test. It applies unconditionally. Allocation retie plus table placement looked useful on the masked input and failed in the combined context.
* Nine nominations competed as constant or query-conditioned changes with prior accepted changes in place. The trainer made 1,089 comparisons, including 681 unchanged programs. The chosen structural bits were 131 for peel skipping, 155 for materialization and 347 for eviction. The initial candidate screen stays fixed as decisions accumulate. There is no learned per-match credit for every row.
* Mean relative gain was 3.99% on training and −0.38% on nine validation inputs. Removing the structural bits gave −0.62% on validation. The independent replay reconstructed the nominations, decisions and frozen columns from the raw records. Timing calibration rejected and retried 12 blocks in collection and two in fitting.

### Did table placement itself help?

The [four-way check](../../pixelflow-pipeline/examples/joint/frames.rs) used 16 fresh processes with 64 balanced iterations per process. Each iteration measured four changing binds and renders per arm. The following numbers are medians of within-process time ratios on the named training scene. All four programs differed. Their sampled outputs agreed.

| Change | Median execution change | Faster launches |
|---|---:|---:|
| Only the placement row versus the frame prior | −6.39% | 15/16 |
| Add placement to the other learned decisions | −5.79% | 16/16 |
| Other decisions alone versus the frame prior | +7.03% | 0/16 |
| All decisions versus the frame prior | +0.55% | 5/16 |

A second run after the named-row correction, concurrent with other scene compilation, showed −9.26% for adding placement to the other decisions (13/16 faster), and −10.58% for the full policy versus the prior (14/16). The effect size is sensitive to context and load. The placement change removes one eight-entry table. The other three inputs retained identical implementations when this row alone was toggled. These observations establish a local effect. They do not establish a general speedup.

## Twelve 64×64 scalar shaders

The scalar suite evaluates the same frozen selectors over its scalar prior. It does not run frame storage. Two three-arm comparisons used 216 fresh processes each, all six launch orders, 31 samples of 32 executions, identical input bytes and the actual extraction extent. The table uses geometric means of paired per-shader median ratios, counting identical machine images as ties. The holdout is excluded from fitting and has been reused across experiments.

| Reference | Execution time change | Faster / tied / slower | Compile ratio |
|---|---:|---:|---:|
| Main at d49fe65d0 | −10.91% | 6 / 4 / 2 | 3.254× |
| Frozen static weights | +4.11% | 0 / 0 / 12 | 0.948× |
| Previous matched fit on this build | +1.81% | 3 / 2 / 7 | 0.957× |

Median compile took 3.826 ms for main, 11.395 ms for static and 10.608 ms for this fit. Median query and policy installation took 149 µs. All arms respected the same limits. Wall times differed. Four different sets of selectors fired. The fit changed eight machine images versus main. Across 49,152 scalar outputs the maximum absolute difference was 0.00001622 against main and 0.00002784 against static. Every shader counted. Leaving out one repetition at a time put the gap to static between +4.09% and +4.12%.

## Rime and the scope of each checkpoint

The actual 960×540 packed input set 34/128 operator bits, 125/128 wiring bits, 64/64 neighborhood bits, 64/64 sharing bits and 128/128 subtree bits. This is a lossy presence sketch. The last four groups together used **381/384 positions**, compared with a median of 52 and maximum of 168 on training data. At that occupancy many different structures can produce identical evidence. The fit activates all five adjusted rows together. Exactly zero training cases activated that set. A whole-frame query is particularly weak evidence for a local placement or eviction here.

The first configured control spent more than five minutes preparing its scene before I ended the run. Two samples put it in shared DAG repricing of a spatial producer. The explicit policy was carrying the named NEON residual into anonymous row extraction as well. Commit `a0f223b95` scopes those weights like the ordinary compiler. It keeps the selected scheduling coefficients, callbacks and packed ranks and honors explicit all-row wire tables. A new test covers those distinctions. After the fix, the four small deployment checks and the high-price controls reproduced all choices, table sizes and output checks. The fit and initial four-way timings predate this scope correction. The scalar harness calls `compile_term_with_schedule`, which is separate from the corrected row entry. No coefficients were refit against Rime.

The corrected platform-budget control continued past the first slow plane but still had no first frame after five minutes. I stopped it. There is no full-budget timing comparison. The profile now showed the ordinary, unsigned shared pricer, still in whole-DAG repricing. Removing the misapplied weights was necessary for consistency and insufficient to solve startup.

### Separate 768-application comparison

I replayed the historical allowance using the existing application matrix in a fixture-only adapter. It sets the intercept to 768 applications per saturation run and the two scale terms to zero for both checkpoints. Production defaults were unchanged. The selector columns were trained under the ordinary allowances. This smaller-budget replay tests transfer and is not a retraining result.

Both processes used the **same executable**, scene, audit settings, 43 wire costs and packed proposal ranker. The control zeroed the 94 selector columns in a copy of the fitted JSON. The logs show 282 packed rank bindings per arm. Frame placement considered six index offers. The control kept six with 40 tables and 1,164 entries. The fit kept five with 35 tables and 1,134 entries. Spatial counts were unchanged. The actual committed choice responds to the checkpoint. This comparison switches all fitted rows, so it cannot attribute a timing difference solely to the dropped projection.

On an ARM64 Mac, 12 workers rendered the 960×540 seeded Belfry scene with 25 timed frames per phase after three warmups per phase, alternating launch order within pairs. These are CPU bind and render measurements. Presentation, validation and file writes are excluded. The fixture uses the same warp adapter and on-demand SVG compilation on both sides. One preparation per arm took 93.38 s and 92.85 s. Other compilation overlapped preparation. The platform-limit job was stopped before the frame timing window.

| Phase | Prior median / p95 ms | Fitted median / p95 ms | Median paired change | Fitted wins |
|---|---:|---:|---:|---:|
| Flight | 15.84 / 23.86 | 16.12 / 25.00 | +3.78% | 11/25 |
| Impact | 26.21 / 36.43 | 25.91 / 36.55 | −3.38% | 16/25 |
| Aftermath | 27.46 / 40.32 | 26.68 / 36.11 | −1.18% | 17/25 |
| Frost | 22.82 / 30.83 | 22.45 / 36.20 | −2.08% | 15/25 |

All 100 paired frames matched byte for byte and were distinct from one another. The median paired time change was −0.81% with 59 wins. It was −3.57% when the prior ran first and −0.01% when the fit ran first. The latter order won 25/50. One process pair and this order sensitivity give **inconclusive evidence for a speedup**.

For the next fit, measure large caller graphs and their producers on separate training scenes at the intended budget. Check whether query occupancy and coactivation overlap deployment. Test a local decision query that preserves ordered ports and sharing when the global sketch fills up. Keep an unseen full scene for evaluation.

## Checks and scope

The [index projection handoff](../../pixelflow-search/src/runtime/tiles/indices.rs) landed locally as `a83b34f1c` from `e00995ec8`. A replay of the archived Rime measurements confirms 100 paired saved digests and timings and both retained final images. That earlier comparison changed projection availability on a different integration snapshot. It reported aftermath 41.64 → 17.35 ms. It cannot quantify the value of the newly trained rows.

In the broader library run after applying the handoff, 1,212 tests passed and 18 were ignored. Two graphics noise checks and three pinned optimizer digests failed. The same five tests failed on the supplied baseline. Expected values were left unchanged. Focused checks for the integration covered 75 core, 10 graphics, three search, six packed runner, 17 codegen and 22 joint trainer tests including live Metal. The wasm32 codegen check passed with warnings and the emission boundary script passed. Browser frame times and an AOT-art build remain unmeasured.

The evidence includes a binary-safe patch from `372dcf456`, a Git bundle with prerequisites in `compiler-verify`, frozen weights, timing records, plan logs, validation scripts and isolated Rime fixture build scripts. No Vesper source edits or game saves are part of the changes. The Rime build scripts depend on the local fixture and its compiled Rust dependencies. The recorded data and offline audits are self-contained.

## How to set a caller budget

A consumer that already supplies its own model can override the application row explicitly after projection. Both arms of the 768 experiment did this. The change affects search opportunities and does not grant permission to change mathematical semantics.

```rust
let source = cpu_scene_kernel(&color);
let mut model = policy.frame_model(source.term());
let limit = &mut model.exploration.applications;
limit.fixed = 768;
limit.classes = 0;
limit.minted = 0;
let scene = CpuScene::compile_with_search(&lattice, &color, params, sampling, &model)?;
```

Here `CpuScene` and `cpu_scene_kernel` come from `pixelflow_graphics::render::scene` and `policy` is a `pixelflow_codegen::dag_attention::Policy`. The limit applies per saturation run, so total scene work can be much larger. Automatic loading via `PF_FRAME_POLICY` uses the platform limits. The example supplies a model explicitly. There is no per-frame selection or fitting.

## Reproduction

Use a release build on ARM64 macOS with Metal. Set `EVIDENCE` to the unpacked evidence directory. Use an empty output directory for new measurements. `PF_PRICING` is read when building. `PF_FRAME_POLICY` is read when the host first requests a configured CPU scene. Restart the process to change checkpoints. Training and measurement commands below run from the PixelFlow workspace.

```sh
set -eu
ulimit -s 32768
export RUSTC_WRAPPER= PF_PRICING=learned
OUT="$(mktemp -d)"
export CARGO_TARGET_DIR="$OUT/target"
cargo build --release --locked -p pixelflow-pipeline --features metal-schedule-bench --example joint_credit
TRAIN="$CARGO_TARGET_DIR/release/examples/joint_credit"
HEADFILE="$EVIDENCE/heads/dag.json"
PF_PATH_AUDIT=1 PF_FRAME_POLICY="$HEADFILE" "$TRAIN" verify-frame-policy "$HEADFILE"
for i in {0..15}
do
  "$TRAIN" ablate-frame-policy "$HEADFILE" calls.materialize "$i"
done > "$OUT/ablation.jsonl"
python3 -B "$EVIDENCE/analysis/ablation.py" "$OUT/ablation.jsonl"
"$TRAIN" collect-matched "$OUT/train" 20261224 1 6 16 --directions "$EVIDENCE/original-proposal.tsv"
"$TRAIN" fit-heads "$OUT/train" "$OUT/heads"
python3 -B pixelflow-pipeline/examples/joint/matched_audit.py "$OUT/train" "$OUT/heads" "$EVIDENCE/original-proposal.tsv"
```

New hardware observations can change the fit. See the [paired worker instructions](2026-12-24-matched-credit.md) for the scalar benchmark. Use the saved fit against `static.tsv` and `earlier.json`. The measured pair used the already built d49fe65d0 worker and the same captured macro as the earlier experiment. The checked inputs, caps and emitted digests are in each manifest and the per-process records.

To verify the archived results without compiling, use the following commands inside the evidence directory.

```sh
set -eu
shasum -a 256 --quiet -c SHA256SUMS
python3 -B analysis/matched_audit.py corpus heads original-proposal.tsv
python3 -B analysis/verify.py main-static
python3 -B analysis/verify.py earlier
python3 -B analysis/ablation.py frames.jsonl
python3 -B analysis/ablation.py scoped-frames.jsonl
python3 -B analysis/input_support.py
python3 -B analysis/frame_replay.py
python3 -B verify_handoff.py
```
