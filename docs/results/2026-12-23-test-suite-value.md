# What the test suite costs, and what it buys

**Status:** Closed. Measured 2026-12-23 against `1cd26bc`; the changes marked
*done* are in the commit that adds this page. Policy:
[which tests run where](../process/TESTING.md).

## Result

| | Before | After |
|---|---|---|
| `cargo test --workspace`, built, 4 cores | 5m23s | **52s** |
| nextest, all features, wall | 245s (CI) | **30s** (4 cores, local) |
| CPU-seconds in tests | 977 | **114** |
| Tests over 2 s | 59 | **10** |
| Rebuild with nothing changed | 5s | **0.3s** |
| Cold build | 4m05s | 4m36s |
| Failures | 0 | 0 |

"Before" for nextest and per-test numbers is one presubmit run's Linux log, so
those two columns are different machines; the `cargo test` row is one machine.
1.6% of the tests were 73% of the time.

## How value was judged

- **Lines only it reaches**: an instrumented build, each of 40 slow tests
  profiled alone, against the other 3,750 and each other. All 40 together reach
  1.7% of covered lines that nothing else does (1,944 of 113,116, many of them
  the tests' own).
- **What it caught**: 68 failed test jobs in the 90 days of logs GitHub keeps,
  34 of them with a failing test. This undercounts: authors run tests before
  pushing, and nextest stops at the first failure.
- **The oracle.** Line coverage says nothing about whether the answer was
  right. A sweep against an independent reference can reach no new line and
  still be the best test here, so a zero in that column is not a verdict.

## The slow tests

Seconds are per test under nextest.

| Test | Before | Now | Only it reaches | Protects | Recommendation |
|---|--:|--:|--:|---|---|
| `palette_render_matches_direct_pack` | 50.5 | 0.01 | 13 | palette colors survive the packed render path | **Done:** one compiled kernel, rebound per color |
| `pict_render_pipeline_matches_direct_pack` | 25.3 | 0.01 | 24 | the same for PICT colors | **Done:** same |
| `glyph_exact_area`, three `Programs` tests | 120 | 3.8 | 0 | glyph programs against exact area, an outside reference | **Done:** merged; they measured one thing three times. Keep |
| `every_ascii_glyph_drawn_by_…_the_builders_pixels` | 48.0 | 5–7 | 52, all its own | two glyph paths agree | **Done: postsubmit.** Presubmit holds both paths to the exact area. Delete with the builder |
| `each_word_of_a_bit_matrix_product_varies_on_its_own` | 40.2 | 5.3 | 0 | operand placement, all 64 combinations of variance, per ISA tier | Keep. The slowest left, and the first to thin if the budget tightens |
| `aggregate_counts_reconcile` | 37.1 | 4.1 | 58 | that totals equal the sum of their parts | **Shrink.** 77,000 rule applications to check addition; a small rule set would do |
| `branch_and_bound_agrees_with_exhaustive_enumeration` | 36.9 | 0.2 | 229 | the optimal extractor is optimal | **Done:** enumerates to 10⁵ rather than 4·10⁶ |
| `a_kernel_past_the_old_u16_width_declares_keys_and_links` | 33.3 | 1.8 | 39 | the 64-bit control plane | Keep. Its cost is a quadratic uniform lookup in production code; fix that |
| `a_uniform_past_u16_is_read_at_its_value` | 32.6 | 2.9 | 0 | the same, through the JIT | Keep; same cause |
| `every_count_s_program_optimizes_estimate_free` | 31.4 | 2.8 | 24, all its own | no reciprocal estimate in coverage | Keep for now. It inspects the optimizer's output, which the as-if contract discourages, and the exact-area sweep checks the consequence |
| `font_glyphs_past_ascii_at_5_and_64_px` | 19.5 | 2.0 | 4 | area at sizes and glyphs the main sweep skips | Keep. One of two slow tests that has failed in CI |
| `quad_tangent_point_is_finite` | 18.4 | 0.02 | 0 | no NaN at a tangency | **Done:** compiled once, not 12,000 times |
| `pict_rewrite_rules_preserve_semantics` | 14.4 | 3.5 | 235 | every PICT rewrite is sound | Keep |
| `comparison_cells_on_odd_partial_and_padded_domains` | 14.2 | 0.9 | 5 | tail and padding lanes | Keep |
| `v2_grid_fingerprints_are_pinned` | 13.7 | 2.4 | 34 | an archived registration's rule order | **Delete** when `math::inflate` is retired. Not postsubmit: renaming a rule moves it, and postsubmit proposes reverts |
| three more `math::inflate` grid tests | 16.2 | 3–5 | 54 | that experiment's composed rule sets | **Done: postsubmit.** Delete with `inflate` and `TemplateRewrite::compose`, which only it calls |
| `random_contours_on_and_off_the_quarter_grid` | 10.6 | 1.2 | 0 | area on random outlines | Keep |
| `literal_zero_steps_…`, three | 25.4 | 1.7 | 9 | the closed form where a term vanishes | Keep |
| FreeType oracle, two | 10.1 | 4.1 | 0 | our ink against a rasterizer with no code in common | **Done: now all 99 glyph-size pairs.** 18 ran before |
| `exhaustive_round_trip_over_all_f32_bit_patterns` | never ran | 16.5 | n/a | `Dyadic` is exact for every `f32` | **Done: postsubmit**, on every core |
| `control_lane_timeout_returns_error` | 3.5 | 0.03 | 0 | a sender past its backoff gets an error | **Done:** 20 ms backoff ceiling |
| `ctrl_c_interrupts_yes_flood` | 3.3 | 2.5 | 143 | Ctrl-C under a PTY flood, end to end | Keep |
| `a_scripted_review_…_recorded_data` | 4.0 | 2.3 | 17 | desloppify's prompts, by transcript | Keep |
| `jev_waits_its_own_backoff_…` | 1.6 | 1.6 | 0 | retry backoff | **Shrink:** sleeps in real time; inject the clock |
| `adversarial_slow_receiver_resilience` | 1.3 (8.0 on macOS) | 1.3 | 55 | backpressure under a slow receiver | **Shrink:** sleeps in real time |
| `color_chrome_sphere` | 2.8 | 0.7 | 0 | a 1080p scene is not black | **Shrink:** a throughput number in a test. It is the other slow test that has failed in CI, so keep the assertions, at 400×300 |

## Everything else

3,750-odd tests, none over about a second, by crate:

| Crate | Tests | CPU s before | now | What the time buys | Recommendation |
|---|--:|--:|--:|---|---|
| `pixelflow-graphics` | 328 | 491 | 33 | pixels against exact area, FreeType and goldens | Keep |
| `pixelflow-core` | 268 | 110 | 14 | lattice laws, baked kernels against scalar Rust | Keep |
| `pixelflow-search` | 523 | 145 | 13 | rule soundness, extraction, the Guide | Keep. |
| `core-term` | 713 | 29 | 12 | ANSI, grid, PTY. The best value here: 17 ms each | Keep |
| `pixelflow-pipeline` | 320 | 39 | 8 | research tooling, not product code | Keep while the Guide is active. **Deleted:** `gate1_ir_op_trace_emits_…`, which asserted which ops the optimizer emits (as-if contract). `gate2` and `gate4` hold the same kernels to their values |
| `pixelflow-runtime` | 175 | 31 | 7 | event loop, input, presentation | Keep |
| `pixelflow-codegen` | 320 | 55 | 7 | emitted code against scalar values, per tier. Three of the 21 tests that failed in CI | Keep |
| `desloppify` | 96 | 9 | 6 | the review tool | Keep |
| `pixelflow-compiler` | 377 | 14 | 5 | `kernel!` parsing, refusals and values | Keep |
| `pixelflow-ir` | 445 | 43 | 5 | term representation, folding, derivatives | Keep |
| `actor-scheduler` | 201 | 4 | 4 | lane priority, backpressure | Keep |
| `pixelflow-svg`, `-ml`, `xtask` | 19 | 7 | 1 | | Keep |

## CI

- **The ISA smoke test ran none of the closed form's tests.** Its filter named
  `fonts::loop_blinn::`, the module had moved, and libtest passes a run of zero
  tests. All 25 run at both tiers now, and matching nothing is a failure.
- **It also rebuilt inside each level** (2m30s of 13m40s): `-p` selects
  different features from the build it had just made. It filters that build now.
- **`core-term` was rebuilt on every cargo command**, its build script watching
  an icon that is not there.
- **`Behavior contracts` repeated 12 tests the Test job had run.** What it added
  was a failure when one is renamed or deleted, which review sees in the diff.
  **Deleted.** The tests themselves are untouched.
- **`through_joint_and_zoom` looked flaky and was not.** It failed six jobs,
  `main` included, to the same error in five of them: it held at AVX-512 and
  not at AVX2, so the runner's CPU chose the result. It has not failed since
  2026-12-16. The smoke set left it out, which is how it reached `main`. All of
  `pixelflow-graphics` is in the smoke set now, since it costs about ten
  seconds a tier.
- **`it_should_deliver_output_and_child_exit_through_the_troupe` is flaky.** It
  failed four macOS jobs on 2026-12-12 with no output from a child that exits
  at once. Nothing in the test explains it, so output lost at exit is possible.
  Find out which.
