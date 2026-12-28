# pixelflow-pipeline

**Is.** Measures [optimizer](../pixelflow-search/intent.md) decisions against
a baseline at specified kernels, targets and shapes. Trains experimental models.

## Owns
- [BenchSession](src/jit_bench.rs) calibrates a sentinel and identity
  overhead before warm sampling. Throughput uses independent batches. Latency
  feeds lane zero to both next origins. Scanline times one row of independent groups.
- [Collapse benchmarks](src/collapse_bench/intent.md) time a complete
  emitted call at its fixture extent. Keep cold compilation, warm execution
  and static predictions separate. [Reference reuse](examples/ref_reuse_cost.rs)
  varies unit size and reuse. [Latency prior](examples/measure_latency_prior.rs)
  examines individual operation prices.
- [Lattice timing](src/jit_bench/lattice.rs) interleaves full calls and stores
  at one shape with equal repetitions and randomized order. [Pareto](examples/exp16_pareto_family.rs)
  evaluates frozen choices on a second interval.
- [ProductionBaseline](src/global_refinement.rs) uses the target model and
  lattice. The [runtime entry](../pixelflow-search/src/runtime.rs) seeds
  conditional alternatives for both full and budgeted searches. Keep the
  witness before derivative lowering and emit in the caller's uniform slots.
  The [corpus test](examples/exp18_action_value_rollouts.rs) checks runtime
  agreement and separation of the 12 [held-out](examples/support/lattice_fixtures.rs)
  and 15 [training](examples/support/lattice_training.rs) expressions.
- [Budgeted episodes](src/action_value/episode.rs) share one application loop
  across snapshots, sibling continuations and evaluation. Each horizon restarts
  from the same state. Count commits after the forced move until the budget
  or frontier runs out. The [control](examples/exp18_action_value_rollouts.rs)
  learns circuit costs. Production extraction can observe the same graph
  without expanding it.
  The [hardware experiment](examples/support/fork_bench.rs) prices matched
  continuations with that extractor. Its second timing window is held out.
  Compare proxy, measured and label-shuffled fits before considering a
  change to production search.
- [Training](src/training/intent.md) owns corpus, split and guide experiments.
  [Journal](src/journal.rs) records revision, diff, corpus, weights,
  environment including the detected ISA target (tier and optional features), and protocol via `ConfigHash`.
  [SchemaIdentity](src/schema.rs) ties a format to its schema.
- [Circuit matrices](src/factor_pgo.rs), [search](src/egraph_search.rs) and
  [evaluation](src/circuit_eval.rs) share operand roles. In `mul_add(x, y, x)`,
  `x` is both factor and addend. Compare scores on the same DAG since emission
  may intern equivalent nodes from distinct classes.

## Never
- No production crate depends on this harness. Search order, selection of
  equivalent expressions and backend scheduling have [different experimental
  controls](../docs/MASTER_PLAN.md#three-different-jobs-for-learning).
- Never turn a sessionless result into a timing label. Normalize raw
  `LocalNs` by sentinel drift before subtracting identity overhead in
  `SessionNs`. Keep the mode and calibration with the result.
- No inferred performance win from an emitted instruction count alone.

## Contract
[Library](src/lib.rs) exposes `jit_bench`, `collapse_bench`, `journal`,
`schema`, `alloc_probe`, `shader_bench`, `poly` and the default `training`
feature. [Manifest](Cargo.toml) defines tool-specific features, including
profiling. [Compile cost](src/bin/bench_jit_compile_cost.rs) and
[extraction witnesses](src/bin/extraction_witnesses.rs) have separate jobs.

## Enforced by
- [Clock tests](src/jit_bench.rs) check normalization order, per-lane
  plausibility and refusal to mint an unprotected label. [Journal tests](src/journal.rs)
  verify ISA, working-tree identity and refusal to append to an LFS stub.
- [Binary declarations](../scripts/check-bin-declarations.sh) and
  [provenance feature scope](../scripts/check-provenance-journal-scope.sh)
  guard the boundary. [ISA harness](../xtask/src/main.rs) exercises tiers.
- [Derivative separation](tests/separation.rs) verifies a rank certificate issued by [search](../pixelflow-search/src/math/separation.rs).
  The [shared caller experiment](tests/separation/callers.rs) measures alternatives separately from that proof.

## Behind
December 2026. [Historical training instructions](NNUE_TRAINING.md) describe
an extraction head absent from the current trainers. Some comments still
name `gen_bench_corpus` and `quarantine`. Use the manifest and [claims
ledger](../docs/results/2026-09-07-claims-ledger.md) before reusing results.

## Decided in
[Optimizer laws](../docs/DENOTATION.md#8-the-optimizer-and-the-as-if-contract) ·
[Benchmark correction](../docs/compiler/2026-09-07-benchmark-correction.md) ·
[Harness audit](../docs/results/2026-08-05-bench-harness-integrity-audit.md) ·
[Proposed rewrite scoring](../docs/compiler/2026-12-23-rewrite-rules-are-kernels.md#learn-which-directions-to-discover) · [Module index](../docs/MODULES.md)
