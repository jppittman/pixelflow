# What `pixelflow` exposed for the pipeline (2027-01-01)

Since #1760 the pipeline has lived at `pixelflow/src/pipeline`, and the `pipeline`
feature made compiler internals public so that 27 binaries under `src/bin` could
reach them. The tools are now modules behind one `pipeline` binary.

```bash
cargo run --release -p pixelflow --features pipeline --bin pipeline -- <tool> [args]
```

## Closed

| Surface | Was | Now |
|---|---|---|
| `pixelflow::ir` | public under `pipeline` | crate-private |
| `pixelflow::search` | public under `pipeline` | crate-private |
| `pixelflow::codegen` | public under `pipeline` | crate-private |
| `pixelflow::lattice::materialize` | public under `pipeline` | crate-private |
| `pixelflow::pipeline` | public under `pipeline` | crate-private |
| `Kernel::dag`, `Kernel::rooted` | public always; no user outside the crate | crate-private |

## Still public, and why

- `__private::run_pipeline_tool` (feature `pipeline`): a binary is a separate
  crate, so it needs one entry point.
- `__private::CountingAlloc` (feature `profiling`): only a binary can install the
  global allocator.
- `Kernel::from_parts`, `Kernel::buffer_data`, `RecordKernel::from_parts`: the
  pipeline calls them, and so does the code `kernel!` generates in user crates.

The features `native-api` and `provenance-journal` now gate private code only.
`pixelflow-core`'s dev-dependency still asks for `native-api`.

Method for methods on public types: a search by name for public items that the
pipeline mentions and no other crate does. A method with a common name could be
missed.

## Update: the unreached items are deleted

About 4,600 lines that no build reached are gone. The counts, table and list
below are the state *before* that deletion.

Two whole modules nothing calls are kept, as experiments whose removal has not
been decided: `search/math/separation.rs` and
`search/runtime/tiles/uniform_strip.rs`.

`lib.rs` still expects `dead_code` and `unused_imports`. What is left is mostly
reached only by tests or the pipeline. Item-level expectations do not work for
all of it: some items are used only by the Metal backend, so an `expect` that
holds on Linux is unfulfilled on macOS and the reverse.

## Unreached code the closing uncovered

While the modules were public the compiler could not say what nothing called.
With `--all-features` it now reports 172 items that nothing reaches, tests
included, and 1221 that only tests reach. `lib.rs` expects `dead_code` and
`unused_imports` so the build stays clean. That expectation also hides new dead
code; deleting this code is what would let it go.

| File under `pixelflow/src` | Nothing reaches | Only tests reach |
|---|---|---|
| `pipeline/factor_pgo.rs` | 14 | 111 |
| `pipeline/global_refinement.rs` | 0 | 101 |
| `pipeline/egraph_search.rs` | 13 | 64 |
| `codegen/web/wasm.rs` | 0 | 61 |
| `pipeline/action_value.rs` | 3 | 56 |
| `pipeline/bitsliced_extract.rs` | 1 | 50 |
| `pipeline/circuit_eval.rs` | 0 | 45 |
| `pipeline/finite_compiler_passes.rs` | 0 | 44 |
| `search/runtime/tiles/frontier.rs` | 0 | 39 |
| `search/runtime/tiles/applications.rs` | 1 | 31 |
| `pipeline/collapse_bench/mod.rs` | 3 | 26 |
| `pipeline/budget_value.rs` | 6 | 22 |
| `codegen/dag_attention.rs` | 1 | 24 |
| `lattice/materialize.rs` | 0 | 25 |
| `search/egraph/witness.rs` | 12 | 12 |
| `pipeline/action_value/episode.rs` | 0 | 23 |
| `pipeline/self_hosted_engine.rs` | 0 | 23 |
| `codegen/wgsl.rs` | 0 | 22 |
| `pipeline/collapse_bench/predict.rs` | 15 | 7 |
| `pipeline/jit_bench/lattice.rs` | 0 | 21 |
| `codegen/packed/projection.rs` | 0 | 20 |
| `search/egraph/extract.rs` | 1 | 19 |
| `search/math/separation.rs` | 19 | 0 |
| `pipeline/jit_bench.rs` | 2 | 15 |
| `pipeline/training/split.rs` | 0 | 16 |
| `pipeline/tropical_refinement.rs` | 0 | 16 |
| `search/runtime.rs` | 3 | 12 |
| `codegen/web/mod.rs` | 0 | 14 |
| `pipeline/journal.rs` | 12 | 2 |
| `pipeline/unified_optimizer.rs` | 0 | 14 |
| `search/runtime/tiles.rs` | 1 | 13 |
| `pipeline/pareto_family.rs` | 0 | 12 |
| `ir/dyadic.rs` | 0 | 11 |
| `pipeline/collapse_bench/corpus.rs` | 0 | 11 |
| `search/egraph/growth.rs` | 8 | 3 |
| `search/egraph/policy.rs` | 0 | 11 |
| `search/nnue/factored.rs` | 7 | 4 |
| `codegen/dag_query.rs` | 0 | 10 |
| `lattice/manifold/cache.rs` | 0 | 10 |
| `search/egraph/graph/runner.rs` | 0 | 10 |
| `codegen/dag_attention/local/members.rs` | 0 | 9 |
| `pipeline/interaction_census.rs` | 0 | 9 |
| `ir/expr.rs` | 2 | 6 |
| `pipeline/poly.rs` | 1 | 7 |
| `search/egraph/decision/coefficients.rs` | 0 | 8 |
| `codegen/dag_attention/batch.rs` | 0 | 7 |
| `codegen/dag_attention/local.rs` | 0 | 7 |
| `codegen/dag_attention/local/platform.rs` | 0 | 7 |
| `pipeline/collapse_bench/row.rs` | 0 | 7 |
| `search/runtime/tiles/uniform_strip.rs` | 7 | 0 |
| `codegen/mod.rs` | 3 | 3 |
| `codegen/packed.rs` | 1 | 5 |
| `ir/internal_test_support.rs` | 4 | 2 |
| `lattice/materialize/indices.rs` | 0 | 6 |
| `pipeline/training/r2g.rs` | 1 | 5 |
| `search/egraph/labeler.rs` | 0 | 6 |
| `codegen/metal/mod.rs` | 5 | 0 |
| `lattice/manifold/cache/resident.rs` | 0 | 5 |
| `search/egraph/mod.rs` | 1 | 4 |
| `search/egraph/optimizer.rs` | 0 | 5 |
| `search/runtime/temporal.rs` | 0 | 5 |
| `codegen/jit_cache.rs` | 3 | 1 |
| `ir/kernel.rs` | 4 | 0 |
| `ir/operations.rs` | 1 | 3 |
| `ir/passes.rs` | 1 | 3 |
| `pipeline/shader_bench.rs` | 2 | 2 |
| `pipeline/training/mint.rs` | 1 | 3 |
| `search/egraph/saturate.rs` | 0 | 4 |
| `search/nnue/guide/mod.rs` | 0 | 4 |
| `search/saturate_pass.rs` | 0 | 4 |
| `codegen/jit_cache/images.rs` | 0 | 3 |
| `ir/store.rs` | 1 | 2 |
| `pipeline/decision_credit.rs` | 0 | 3 |
| `search/contraction/rows/predictor.rs` | 0 | 3 |
| `search/egraph/insert.rs` | 0 | 3 |
| `search/egraph/rule_order.rs` | 0 | 3 |
| `search/math/inflate.rs` | 0 | 3 |
| `search/representation.rs` | 0 | 3 |
| `codegen/isa/mod.rs` | 0 | 2 |
| `ir/bindings.rs` | 2 | 0 |
| `ir/dag.rs` | 2 | 0 |
| `lattice/manifold.rs` | 0 | 2 |
| `pipeline/training/guide_linear.rs` | 2 | 0 |
| `search/egraph/graph/matrices/production.rs` | 0 | 2 |
| `search/egraph/quotient.rs` | 0 | 2 |
| `search/nnue/guide/linear.rs` | 2 | 0 |
| `search/nnue/mod.rs` | 0 | 2 |
| `search/runtime/tiles/cofactor.rs` | 0 | 2 |
| `search/runtime/tiles/indices.rs` | 0 | 2 |
| `search/runtime/tiles/work.rs` | 0 | 2 |
| `codegen/backend.rs` | 0 | 1 |
| `codegen/emit/mod.rs` | 1 | 0 |
| `codegen/linker/dynamic_link.rs` | 0 | 1 |
| `codegen/metal_cost.rs` | 0 | 1 |
| `codegen/neon_rows.rs` | 0 | 1 |
| `codegen/packed/profile.rs` | 0 | 1 |
| `ir/key.rs` | 1 | 0 |
| `ir/optimize.rs` | 0 | 1 |
| `lattice/manifold/cache/tiles.rs` | 0 | 1 |
| `pipeline/training/bezier_family.rs` | 1 | 0 |
| `search/contraction/rows/panel.rs` | 0 | 1 |
| `search/egraph/anytime.rs` | 0 | 1 |
| `search/egraph/cost.rs` | 0 | 1 |
| `search/egraph/graph.rs` | 0 | 1 |
| `search/egraph/provenance.rs` | 0 | 1 |
| `search/egraph/traversal.rs` | 0 | 1 |
| `search/math/mod.rs` | 0 | 1 |
| `search/nnue/guide/bilinear.rs` | 1 | 0 |
| `search/runtime/tiles/invocation.rs` | 0 | 1 |

## Items nothing reaches

- `codegen/dag_attention.rs:91`: function `parse_prices` is never used
- `codegen/emit/mod.rs:896`: function `emission_count` is never used
- `codegen/jit_cache.rs:218`: function `stats` is never used
- `codegen/jit_cache.rs:373`: function `placed_key` is never used
- `codegen/jit_cache.rs:594`: function `linked_tile` is never used
- `codegen/metal/mod.rs:74`: field `2` is never read
- `codegen/metal/mod.rs:988`: function `profile_runs` is never used
- `codegen/metal/mod.rs:1003`: function `profile_schedules` is never used
- `codegen/metal/mod.rs:1012`: function `measure` is never used
- `codegen/metal/mod.rs:1093`: function `compare_pixels` is never used
- `codegen/mod.rs:339`: struct `Trial` is never constructed
- `codegen/mod.rs:351`: struct `RunPair` is never constructed
- `codegen/mod.rs:361`: struct `ScheduleBatch` is never constructed
- `codegen/packed.rs:70`: method `plan` is never used
- `ir/bindings.rs:231`: methods `len` and `is_empty` are never used
- `ir/bindings.rs:240`: methods `len` and `is_empty` are never used
- `ir/dag.rs:225`: method `heap_bytes` is never used
- `ir/dag.rs:675`: method `heap_bytes` is never used
- `ir/expr.rs:545`: method `heap_bytes` is never used
- `ir/expr.rs:937`: function `compute_dag_depth` is never used
- `ir/internal_test_support.rs:31`: enum `Consing` is never used
- `ir/internal_test_support.rs:39`: method `push` is never used
- `ir/internal_test_support.rs:51`: function `dag_no_sharing` is never used
- `ir/internal_test_support.rs:71`: function `dag_naive_sharing` is never used
- `ir/kernel.rs:252`: method `peek` is never used
- `ir/kernel.rs:262`: struct `KernelHeapMeasure` is never constructed
- `ir/kernel.rs:271`: associated items `new` and `add` are never used
- `ir/kernel.rs:281`: associated items `new` and `add` are never used
- `ir/key.rs:174`: method `heap_bytes` is never used
- `ir/operations.rs:267`: method `heap_bytes` is never used
- `ir/passes.rs:3416`: struct `LowerDwrt` is never constructed
- `ir/store.rs:47`: struct `StoreStats` is never constructed
- `pipeline/action_value.rs:776`: struct `ForkCensus` is never constructed
- `pipeline/action_value.rs:788`: function `compute_fork_census` is never used
- `pipeline/action_value.rs:1042`: function `evaluate_pairs_at_horizon` is never used
- `pipeline/bitsliced_extract.rs:372`: function `quadratic_masks` is never used
- `pipeline/budget_value.rs:37`: struct `PositionFeatures` is never constructed
- `pipeline/budget_value.rs:49`: associated function `extract` is never used
- `pipeline/budget_value.rs:115`: struct `EpisodeStep` is never constructed
- `pipeline/budget_value.rs:137`: function `label_episode_horizons` is never used
- `pipeline/budget_value.rs:521`: function `pearson_r` is never used
- `pipeline/budget_value.rs:548`: function `evaluate_early_stopping` is never used
- `pipeline/collapse_bench/mod.rs:579`: function `run_corpus` is never used
- `pipeline/collapse_bench/mod.rs:610`: function `write_jsonl` is never used
- `pipeline/collapse_bench/mod.rs:628`: function `read_jsonl` is never used
- `pipeline/collapse_bench/predict.rs:38`: constant `L1I_BYTES` is never used
- `pipeline/collapse_bench/predict.rs:43`: constant `MIN_RESOLVABLE` is never used
- `pipeline/collapse_bench/predict.rs:46`: struct `Predictor` is never constructed
- `pipeline/collapse_bench/predict.rs:58`: function `dyn_of` is never used
- `pipeline/collapse_bench/predict.rs:68`: function `predictors` is never used
- `pipeline/collapse_bench/predict.rs:137`: function `l1i_pressure` is never used
- `pipeline/collapse_bench/predict.rs:287`: struct `SignScore` is never constructed
- `pipeline/collapse_bench/predict.rs:295`: methods `decided` and `accuracy` are never used
- `pipeline/collapse_bench/predict.rs:299`: methods `decided` and `accuracy` are never used
- `pipeline/collapse_bench/predict.rs:313`: function `report` is never used
- `pipeline/collapse_bench/predict.rs:582`: struct `Comparison` is never constructed
- `pipeline/collapse_bench/predict.rs:597`: function `comparisons` is never used
- `pipeline/collapse_bench/predict.rs:632`: function `score_comparisons` is never used
- `pipeline/collapse_bench/predict.rs:653`: function `sign_score` is never used
- `pipeline/collapse_bench/predict.rs:670`: function `distinct` is never used
- `pipeline/egraph_search.rs:1638`: struct `HigherOrderStats` is never constructed
- `pipeline/egraph_search.rs:1662`: method `add_assign` is never used
- `pipeline/egraph_search.rs:1688`: enum `CandidatePolicy` is never used
- `pipeline/egraph_search.rs:1698`: struct `CandidateDraw` is never constructed
- `pipeline/egraph_search.rs:1706`: function `select_distinct_candidates` is never used
- `pipeline/egraph_search.rs:1803`: struct `ExtractionStart` is never constructed
- `pipeline/egraph_search.rs:1812`: struct `CompoundSearch` is never constructed
- `pipeline/egraph_search.rs:1819`: enum `PairUse` is never used
- `pipeline/egraph_search.rs:1828`: struct `QuadraticSearch` is never constructed
- `pipeline/egraph_search.rs:1847`: function `run_exhaustive_9_extraction` is never used
- `pipeline/egraph_search.rs:2006`: function `run_quadratic_31_extraction` is never used
- `pipeline/egraph_search.rs:2335`: function `run_first_order_from_extraction` is never used
- `pipeline/egraph_search.rs:2477`: method `add_assign` is never used
- `pipeline/factor_pgo.rs:323`: function `huber_loss_and_grad` is never used
- `pipeline/factor_pgo.rs:335`: struct `Adam` is never constructed
- `pipeline/factor_pgo.rs:345`: struct `MiniBatchAdam` is never constructed
- `pipeline/factor_pgo.rs:431`: struct `LearnedOpWeights` is never constructed
- `pipeline/factor_pgo.rs:438`: associated items `new`, `predict`, and `fit` are never used
- `pipeline/factor_pgo.rs:446`: associated items `new`, `predict`, and `fit` are never used
- `pipeline/factor_pgo.rs:455`: associated items `new`, `predict`, and `fit` are never used
- `pipeline/factor_pgo.rs:3103`: function `unpack_u16_features` is never used
- `pipeline/factor_pgo.rs:3110`: struct `SemanticLinearModel` is never constructed
- `pipeline/factor_pgo.rs:3122`: methods `predict` and `fit` are never used
- `pipeline/factor_pgo.rs:3127`: methods `predict` and `fit` are never used
- `pipeline/factor_pgo.rs:3470`: struct `EvalMetrics` is never constructed
- `pipeline/factor_pgo.rs:3486`: function `compute_metrics` is never used
- `pipeline/factor_pgo.rs:3563`: function `pearson` is never used
- `pipeline/jit_bench.rs:550`: method `get` is never used
- `pipeline/jit_bench.rs:1152`: field `expr_index` is never read
- `pipeline/journal.rs:150`: struct `SourceVersion` is never constructed
- `pipeline/journal.rs:170`: associated items `current` and `hash_input` are never used
- `pipeline/journal.rs:235`: associated items `current` and `hash_input` are never used
- `pipeline/journal.rs:260`: function `environment_fingerprint` is never used
- `pipeline/journal.rs:278`: struct `ArtifactId` is never constructed
- `pipeline/journal.rs:286`: associated functions `of` and `with_identity` are never used
- `pipeline/journal.rs:297`: associated functions `of` and `with_identity` are never used
- `pipeline/journal.rs:312`: struct `ConfigHash` is never constructed
- `pipeline/journal.rs:332`: associated function `compose` is never used
- `pipeline/journal.rs:365`: struct `JournalEntry` is never constructed
- `pipeline/journal.rs:376`: associated items `new` and `append` are never used
- `pipeline/journal.rs:387`: associated items `new` and `append` are never used
- `pipeline/poly.rs:37`: method `name` is never used
- `pipeline/shader_bench.rs:985`: function `held_shader_64` is never used
- `pipeline/shader_bench.rs:996`: function `held_pair_64` is never used
- `pipeline/training/bezier_family.rs:271`: method `degree` is never used
- `pipeline/training/guide_linear.rs:773`: function `linear_to_model` is never used
- `pipeline/training/guide_linear.rs:911`: method `to_model` is never used
- `pipeline/training/mint.rs:108`: function `label_normalization` is never used
- `pipeline/training/r2g.rs:1166`: method `to_model` is never used
- `search/egraph/extract.rs:1144`: method `as_str` is never used
- `search/egraph/growth.rs:111`: multiple methods are never used
- `search/egraph/growth.rs:124`: multiple methods are never used
- `search/egraph/growth.rs:135`: multiple methods are never used
- `search/egraph/growth.rs:144`: multiple methods are never used
- `search/egraph/growth.rs:150`: multiple methods are never used
- `search/egraph/growth.rs:156`: multiple methods are never used
- `search/egraph/growth.rs:165`: multiple methods are never used
- `search/egraph/growth.rs:177`: multiple methods are never used
- `search/egraph/mod.rs:19`: function `search_count` is never used
- `search/egraph/witness.rs:172`: enum `Stage` is never used
- `search/egraph/witness.rs:183`: methods `winner`, `loser`, and `stage_of` are never used
- `search/egraph/witness.rs:192`: methods `winner`, `loser`, and `stage_of` are never used
- `search/egraph/witness.rs:203`: methods `winner`, `loser`, and `stage_of` are never used
- `search/egraph/witness.rs:313`: struct `TermMiss` is never constructed
- `search/egraph/witness.rs:322`: struct `InducedChoices` is never constructed
- `search/egraph/witness.rs:346`: function `induce` is never used
- `search/egraph/witness.rs:514`: function `post_order_term` is never used
- `search/egraph/witness.rs:581`: function `cost_if_well_founded` is never used
- `search/egraph/witness.rs:598`: function `reachable_under` is never used
- `search/egraph/witness.rs:616`: function `arena_of` is never used
- `search/egraph/witness.rs:624`: function `well_founded_term` is never used
- `search/math/separation.rs:10`: type alias `Block` is never used
- `search/math/separation.rs:11`: constant `MAX_EXACT` is never used
- `search/math/separation.rs:14`: constant `LIMITS` is never used
- `search/math/separation.rs:22`: enum `Refusal` is never used
- `search/math/separation.rs:36`: type alias `Check` is never used
- `search/math/separation.rs:39`: struct `Certificate` is never constructed
- `search/math/separation.rs:60`: function `integer` is never used
- `search/math/separation.rs:68`: function `admit` is never used
- `search/math/separation.rs:90`: function `lit` is never used
- `search/math/separation.rs:97`: function `restrict` is never used
- `search/math/separation.rs:104`: function `arithmetic` is never used
- `search/math/separation.rs:141`: function `derive` is never used
- `search/math/separation.rs:152`: function `jet` is never used
- `search/math/separation.rs:168`: struct `Evidence` is never constructed
- `search/math/separation.rs:172`: function `row_proof` is never used
- `search/math/separation.rs:239`: function `determinant` is never used
- `search/math/separation.rs:245`: function `fragment` is never used
- `search/math/separation.rs:251`: function `dot` is never used
- `search/math/separation.rs:270`: function `discover` is never used
- `search/nnue/factored.rs:82`: associated items `new`, `get`, `is_empty`, `has_templates`, `has_root_op`, and `root_op_set` are never used
- `search/nnue/factored.rs:110`: associated items `new`, `get`, `is_empty`, `has_templates`, `has_root_op`, and `root_op_set` are never used
- `search/nnue/factored.rs:122`: associated items `new`, `get`, `is_empty`, `has_templates`, `has_root_op`, and `root_op_set` are never used
- `search/nnue/factored.rs:128`: associated items `new`, `get`, `is_empty`, `has_templates`, `has_root_op`, and `root_op_set` are never used
- `search/nnue/factored.rs:134`: associated items `new`, `get`, `is_empty`, `has_templates`, `has_root_op`, and `root_op_set` are never used
- `search/nnue/factored.rs:143`: associated items `new`, `get`, `is_empty`, `has_templates`, `has_root_op`, and `root_op_set` are never used
- `search/nnue/factored.rs:261`: method `is_empty` is never used
- `search/nnue/guide/bilinear.rs:386`: method `fingerprint` is never used
- `search/nnue/guide/linear.rs:207`: method `fingerprint` is never used
- `search/nnue/guide/linear.rs:371`: method `fingerprint` is never used
- `search/runtime.rs:595`: method `placed_key` is never used
- `search/runtime.rs:1926`: function `saturation_cache_stats` is never used
- `search/runtime.rs:2179`: function `is_egraph_representable` is never used
- `search/runtime/tiles.rs:43`: function `scheduled_operations` is never used
- `search/runtime/tiles/applications.rs:651`: function `repeated_with_model` is never used
- `search/runtime/tiles/uniform_strip.rs:12`: enum `Route` is never used
- `search/runtime/tiles/uniform_strip.rs:23`: enum `Refusal` is never used
- `search/runtime/tiles/uniform_strip.rs:39`: struct `Comparison` is never constructed
- `search/runtime/tiles/uniform_strip.rs:48`: associated items `coefficients`, `select`, `can_win`, and `compile` are never used
- `search/runtime/tiles/uniform_strip.rs:55`: associated items `coefficients`, `select`, `can_win`, and `compile` are never used
- `search/runtime/tiles/uniform_strip.rs:76`: associated items `coefficients`, `select`, `can_win`, and `compile` are never used
- `search/runtime/tiles/uniform_strip.rs:86`: associated items `coefficients`, `select`, `can_win`, and `compile` are never used
