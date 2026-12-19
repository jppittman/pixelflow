# Factoring a finite action, December 17, 2026

## What the caller states

A value has c components with the same commutative monoid on each
component. An [action](../../pixelflow-core/src/lattice/quotient/action.rs)
supplies expressions for the components of R(t)v. It declares a period m
and promises that R(0) is the identity, R(s+t) is the composition of
R(s) and R(t), and R(t) preserves the operation and the neutral element.
Those promises concern the mathematical action. The compiler does not
infer them from floating-point instructions. The method must be pure and
use only its arguments. A false law can change the answer.

The [rotation example](../../pixelflow-core/examples/rotations/field.rs)
uses ordinary sums of two-component vectors, with R(t) rotating by
−2πt/m. The [tests](../../pixelflow-core/tests/actions.rs) also permute
components of a pointwise maximum. Both supply a source field, an action
and an integer polynomial P in two indices. The requested field is

```text
F(x) = ⨁ { R(P(i,x)) v(i) | 0 ≤ i < n }.
```

The query ranges over the same n positions. The result at lattice point
(x,c) is component c. Write P with X for i and Y for x. The exponent
belongs to the integers modulo m. The ordinary source field uses X for
position and Y for component. A source can contain immutable parameters
that change from one pull to the next.

## Why the same decomposition works

Let b divide n and let a be the low part of i, with 0 ≤ a < b. Consider

```text
D(b,a,d,x) = P(a + b d, x) − P(a,x).
```

For a mixed monomial k i^s x^t, the difference in i contains b.
Differencing again in x with step n/b introduces n/b. Therefore the
mixed difference contains k n. If m divides k n for each mixed term,
D depends only on x modulo n/b. Pure terms have zero mixed difference.
The [polynomial proof](../../pixelflow-search/src/egraph/quotient/polynomial.rs)
uses this sufficient condition. Cancellation between different mixed
terms could admit further cases.

At each digit of weight b and radix r, store the remaining low index a
and query q in column a + b q. The children are in columns

```text
a + b d + b r (q mod (n / (b r)))    for 0 ≤ d < r.
```

Each child already accounts for higher input digits. Apply R(D(b,a,d,q))
to that child and fold the results. At the last digit b = 1, apply
R(P(d,q)) to include the missing P(0,q) exactly once. The exponents
telescope. Distribution lets a single action on a partial result stand
for that action on every contributing term. No padding is assumed.

The [same occurrence split](../../pixelflow-search/src/egraph/occurrences.rs)
removes the common terms of a translated polynomial. The [same product
e-graph](../../pixelflow-search/src/egraph/traversal/products.rs)
holds the scalar reduction, the ordered collection and its exact
factorizations. Prime splits and reassociation supply the candidates.
Extraction picks an order at the target's prices. With bounded radices,
the number of term applications is c n times the sum of the radices,
instead of c n². The current [layout](../../pixelflow-core/src/lattice/quotient.rs)
retains one c n plane per stage until the pull returns.

## Scope and numerical checks

- This is a declared action and a proved index identity. An arbitrary
  hand-written fold of trigonometric functions carries no such witness.
- The normalized polynomial has at most 256 terms. Invalid syntax, a
  period outside 1 through 2²⁴ and degree overflow are errors. If only
  the translated expansion exceeds the search budget, the original
  direct field is still valid. The same applies when the divisibility
  proof is insufficient or a product would cost more.
- Each component table requires 0 < c n ≤ 2²⁴ for exact linear addressing.
  The period is a separate bound. Wide modular multiplication uses
  conditional additions in the field so an inexact product cannot erase
  the low digits. Both the direct and factored forms use this arithmetic.
- Rotation checks compare each component against an independent f64 sum
  with absolute tolerance 2 × 10⁻⁶ n for inputs of magnitude at most one
  per component. This is a test criterion for that example. Regrouping
  follows [the fold laws](../DENOTATION.md#3-the-fold).
- Integer and permutation checks require exact equality, including
  periods 16,777,216 and 16,777,214. Native and WASI SIMD, Metal and
  Chrome WebGPU passed those two checks. The WASI test runner omits
  the expected-panic test. The hardware checks used local harnesses.

## Measured prepared pulls

Run the [paired example](../../pixelflow-core/examples/rotations.rs) from
the workspace root. To run the same source on WASI, use the installed
WASI threads target and the repository's Node runner.

```sh
cargo run --locked --release -p pixelflow-core --example rotations
cargo build --locked --release --target wasm32-wasip1-threads -p pixelflow-core --example rotations
node pixelflow-core/tests/wasi-runner.mjs target.noindex/wasm32-wasip1-threads/release/examples/rotations.wasm --
```

These Apple silicon measurements are microseconds per complete pull.
Each process verifies both paths on the first pair, then records the
median of eleven pairs, alternating which path goes first. The table
reports medians across five processes for each target. The comparison
uses the direct compiled expression and the selected program, including
intermediate planes. Compilation and the reference calculation are
outside the timed interval.

| n | Selected factors | Native direct | Native selected | WASI direct | WASI selected |
|---:|:---|---:|---:|---:|---:|
| 12 | Direct | 0.708 | 0.791 | 1.375 | 1.459 |
| 35 | 5 × 7 | 5.792 | 2.375 | 10.542 | 4.000 |
| 60 | 3 × 5 × 4 | 14.167 | 4.250 | 22.833 | 6.125 |
| 64 | 4 × 4 × 4 | 13.916 | 3.708 | 24.042 | 6.208 |
| 127 | Direct | 75.583 | 75.167 | 94.667 | 94.834 |
| 256 | 4 × 4 × 4 × 4 | 215.042 | 17.250 | 251.583 | 25.792 |
| 1024 | 4 × 4 × 4 × 4 × 4 | 3468.791 | 87.542 | 4074.583 | 124.209 |

Preparing a product has a real cost. For 1024 points, compiling the
direct field took 4.73 ms native and 6.17 ms on WASI. Preparing the
selected program afterwards took 22.00 and 27.26 ms respectively. The
two preparations share a compilation cache, so these are sequential
costs. A direct selection can reuse an existing compiled kernel and
still pay a small plan wrapper cost per pull. For 60 points, selected
preparation alone took 67.25 ms native and 98.10 ms on WASI.

A prepared action prices a term at 64 simple visits and charges a
minimum of 128 such terms per plane. The target still supplies occupancy,
launch and first-use rates. These are estimates. Use
`Lattice::price_product` to compare alternative policies. The same
1024-point request on Metal selected 8 × 8 × 16. Three different input
snapshots and a closed bake matched the independent reference. Chrome's
WebGPU driver also exercised the nonlinear maximum and three snapshots
at each of 3, 35, 60 and 256 points. Together with the two large-period
checks this made 38 dispatches in 15 submissions.
