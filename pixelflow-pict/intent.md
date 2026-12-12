# pixelflow-pict

**Is.** A zero-dependency, deterministic pairwise (2-way) covering-array
generator shared exclusively as a dev-dependency by combinatorial test suites
across the workspace.

## Owns
- The greedy one-row-at-a-time AETG/PICT covering-array algorithm (`pairwise`).
- Input validation for factor and level counts (`n >= 2`, every factor `>= 1`).
- Generator unit tests covering uniform arities, mixed arities, compactness,
  and determinism.

## Never
- No external or workspace dependencies: `Cargo.toml` stays zero-dependency so
  any crate can depend on it under `[dev-dependencies]` without cycles.
- No production consumer: this crate is for `[dev-dependencies]` only.
- No randomness or non-determinism: identical `level_counts` always produce the
  same rows in the same order.
- No domain-specific logic (no ANSI, color, or e-graph types).

## Contract
`src/lib.rs`: `pub fn pairwise(level_counts: &[usize]) -> Vec<Vec<usize>>`.
Returns rows assigning one level index per factor such that every pair of
levels across every pair of distinct factors appears in at least one row.

## Enforced by
- `src/lib.rs` `generator_tests`: exhaustive pair-coverage checks across
  uniform and mixed arities, compactness bound against the cross product, and
  determinism checks.
- Consumers in `[dev-dependencies]`: `core-term/src/ansi/pict_sgr_tests.rs`,
  `pixelflow-graphics/src/render/pict_color_tests.rs`, and
  `pixelflow-search/src/math/pict_rewrite_tests.rs`.
- Workspace lints (`[lints] workspace = true`) and `[lib] bench = false`.

## Behind
- None.

## Decided in
`AGENTS.md` (repository domain boundaries and minimal dependencies).
