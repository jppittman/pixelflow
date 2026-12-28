# pixelflow-pipeline/src/collapse_bench

**Is.** The [pipeline's](../../intent.md) benchmark for one compiled
collapse call at the kernel's bake extent, recorded alongside the code
and traffic that produced its time.

## Owns
- [Corpus](corpus.rs) encodes named kernels, families, extents and
  buffer data as versioned text fixtures. [collapse_cost](../bin/collapse_cost.rs)
  captures real glyph workloads and synthetic pressure cases once so
  comparison builds read identical inputs.
- [CollapseSession](mod.rs) calibrates a sentinel, resamples every eight
  kernels and visits a fixed shuffle. It compiles before the timed loop,
  warms the code and records median, minimum, IQR and drift-corrected
  median from 15 samples, with calls per sample.
- [Row](row.rs) keeps measurement, emitted features, target, shape and
  build metadata together. In schema `collapse-cost-v4` its `tier` names
  the whole target, as `avx512+gfni`. Each row records peak physical leases by
  file and selected loop carries. Each scope separates copies and all
  rematerializations from the subset that read the constant pool.
  [Allocation comparisons](../../examples/allocation_credit.rs) preserve the
  individual scopes and pair their records with the measured native image. [Predictors](predict.rs) score closed-form
  hypotheses by rank correlation and sign agreement on paired changes.

## Never
- `compile_as_baked` runs [runtime optimization](../../../pixelflow-search/src/runtime.rs)
  then [emission](../../../pixelflow-codegen/src/emit/intent.md). A decline
  or compile error aborts comparison. No substitution of an unoptimized body.
- Take tier and vector width from the JIT. `features_of` refuses estimated
  fold trips for dynamic counts. Keep predictions distinct from timing and
  compare rows of one schema and matching workload.

## Contract
[Entry points](mod.rs) include `run_corpus`, `CollapseSession::measure`,
`features_of`, `write_jsonl` and `read_jsonl`. Use `Stat` for the statistic
and `predict::report` for the comparison. [Corpus gaps](../bin/corpus_gaps.rs)
uses the same fixture format. Session timing shares [drift normalization](../jit_bench.rs).

## Enforced by
- [Corpus round trip](corpus.rs) protects fixture fidelity. [Session tests](mod.rs)
  check visit permutation and compilation of a synthetic kernel.
- [EmitTraffic](../../../pixelflow-codegen/src/emit/traffic.rs) distinguishes
  known and estimated trips. `predict::points` rejects a schema mismatch,
  and [a test](predict.rs) holds it to refusing a `v3` row.

## Behind
- December 2026. Despite its name, `compile_as_baked` bypasses the
  [production row compiler](../../../pixelflow-codegen/src/pipeline.rs)
  and its NEON product choice. [CPU baking](../../../pixelflow-core/src/lattice/backend/cpu.rs)
  can also choose a staged plan. A fixture time describes the measured
  collapse body alone.
- `features_of` sums emitted scope counts times known trips
  for instructions, memory operations and bytes. It also assumes scope 1
  is a row and combines deeper scopes. `dyn_of` uses the latter summary
  with whole SIMD groups, losing inner-fold multiplicities and tails for
  `dyn_traffic` and `dyn_emitted_ops`. `Trips::of` rejects sub-vector widths.
- `points` pools passes by ref, tier and kernel and takes the first row's
  features. Keep extents, build identity and profiles fixed within a group.

## Decided in
[Allocation study](../../../docs/archive/plans/2026-09-01-register-allocation-escape-hatches.md) ·
[Schedule cost proposal](../../../docs/compiler/2026-09-01-schedule-cost-model-denotation.md) ·
[Behavioral testing](../../../docs/process/2026-10-13-tests-check-the-as-if-contract.md) ·
[Module index](../../../docs/MODULES.md)
