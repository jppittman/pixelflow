# Deriving memory resolution from an error contract

The [precision obligation](../language/2026-12-22-the-program-states-its-requirement.md)
is the boundary. For a scalar function `h(t)` with declared absolute error
ε, the [CPU precision sweep](../../pixelflow-search/src/runtime/precision.rs)
can choose a direct representation, midpoint samples or linearly interpolated
endpoints. Every candidate independently proves its error relative to the
mathematical source. Rounding an existing approximate implementation again
would spend its allowance twice. No approximate equality enters saturation.

## A local proof

The [transfer analysis](../../pixelflow-search/src/representation/transfer.rs)
stops at a shared `t = min(max(argument, 0), 1)`. It recognizes integer
coefficient polynomials through degree three, with addition, subtraction,
multiplication and multiply-add. The argument can be a radial distance,
a changing input or an arbitrarily large expression. It remains live in
the consumer. There is no pixel traversal or whole-program expansion.

For `h(t) = a + b t + c t² + d t³`, the cubic Bernstein ordinates times
three are `3a, 3a+b, 3a+2b+c, 3(a+b+c+d)`. Their convex hull bounds the
output. Require every ordinate in the unit interval. Evaluate the quadratic
first derivative at both endpoints and any internal extremum. Evaluate
the affine second derivative at both endpoints. Call the resulting absolute
upper bounds L and M. Round L upward to a multiple of one half.

The [reader](../../pixelflow-search/src/runtime/precision/lookup.rs) truncates
the clamped input to Q20 before multiplying by N. The table stores rounded
Q14 codes in ordinary four-byte capture lanes. Its generation uses integer
rational arithmetic. For N intervals the error certificates are

    midpoint       L / 2^20 + L / (2N)  + 1 / 2^15
    interpolated   L / 2^20 + M / (8N²) + 2 / 2^15

The interpolation error follows from the linear interpolant remainder.
The two sample errors form a convex combination, costing at most half a
Q14 unit in total. The final signed interpolation rounds once more.
At one, midpoint addressing clamps to the last sample. Interpolation
uses the last interval with full weight on the right endpoint.

A monotone integer search finds the first N whose certificate fits ε and
whose addressing and signed product fit their words. Q20 limits N to
2,047. If a certificate cannot fit, that representation is ineligible.
Tighter error contracts can still choose another certified implementation.
This is a sufficient bound, with no claim of a globally minimal table.

## Symbolic transfers

The [symbolic proof](../../pixelflow-search/src/representation/transfer/symbolic.rs)
also admits negation, sums, differences, products of higher degree, and
compositions of sine, cosine and exponential with arguments proved to
remain in [−1,1]. A single clamped scalar has to account for all varying
inputs. The scalar can change every frame. A table approximates the
transfer function on that domain and stays valid as its input changes.

Replace the clamp with a fresh coordinate. Use the existing
[derivative constructor](../../pixelflow-ir/src/library.rs) and
[Dwrt pass](../../pixelflow-ir/src/passes.rs) on h and h′. Propagate
outward integer enclosures on the shared DAG for h, h′ and h″.
Absolute bounds on the last two give L and M. Cache the proof by the
full canonical bytes of the normalized kernel within the frame plan.
Different arguments and tolerances share this proof. Each use still
chooses a resolution under its own contract. A failed domain or overflow
proof withholds the corresponding option. Keep the tighter Bernstein
bounds whenever available.

D^k f(0) comes from the same derivative pass once per primitive. The
direct signed-word candidate evaluates a degree-seven series using
the ordinary fixed-point products and projections. Charge the eighth
derivative remainder, at most 1/8! for sine and cosine and 3/8! for exp.
This candidate accepts closed transfers before a warp binds their
coordinates. Ordinary calls outside a precision contract keep the usual
target implementation.

Only a winning table evaluates the normalized kernel at its sample
positions. Its generator uses Q40 with a degree-fourteen series. For an
argument in [−1,1], the recurrence t[k] = t[k−1] x/k has rounding
error at most two Q40 units per term by induction. Add the 3/15!
remainder. Carry this error, input rounding, and product errors through
the DAG. Require the total generator error to fit 2^−21, add that much
to the certificate, and reserve an extra unit for adjacent differences.
All of this happens before emission. No derivative or series evaluation
runs per pixel for a selected table.

## Discovering coordinates for a guarded power

The [power analysis](../../pixelflow-search/src/representation/transfer/power.rs)
recognizes a clamped scalar with a linear branch and an affine fractional
power on the other side of a positive cutoff. The guard, its strictness
and the linear branch survive in every implementation. Nothing interpolates
across the join. At a discontinuity the guarantee applies to the supplied
coordinate. Rounding in an upstream warp can change which side of the
cutoff that coordinate reaches.

    t = clamp(X, 0, 1)
    if t <= c { m * t } else { a * t.pow(p) + b }

The direct candidate accepts X or Y, including a subsequent warp of the
declared transfer. The proof covers 2⁻¹² ≤ c ≤ 1/4, 1/8 ≤ p < 1,
0 < a ≤ 2, |b| ≤ 1 and |m| ≤ 64. Coefficients are representable dyadic
literals. The exponent can also be a ratio of positive literals with
denominator at most 65536. The usual direct power uses the target's
log2 and exp2 expansions. The derivative tests check their coefficients
against the reduced-domain error budget. A direct implementation is
required to admit the contract, so this path currently needs ε ≥ 2⁻¹⁰.

For each k starting at zero, let u = t^(1/2^k) and q = 2^k p. The high
segment becomes a u^q + b. Each step adds one square root. Include the
first q ≥ 2, where the largest second derivative moves to the upper end.
This is a bounded search over a family of coordinates. It can miss a
cheaper representation outside that family.

Round c^(1/2^k) down to Q24 and cap it at 1/2 to obtain l. Normalize the
table argument to (u − l)/(1 − l) and clamp before addressing. This keeps
the amplification at most two. The shared symbolic derivative pass gives
the two derivative coefficients of u^q at one. Derivative j is homogeneous
of degree q − j. Evaluate the magnitude bound at l for negative degree
and at one otherwise. Include a and the coordinate factor (1 − l)^j.
The same bound and word-range checks as above determine each table size.

For each candidate add L/2¹⁸ for the root chain and normalization.
Reserve 2⁻²¹ for sample generation and 3·2⁻²¹ for rounding a ratio
to Q24, using |ln t| < 9 on the upper branch. The generator uses Q52.
A native square root proposes the integer floor. Two exact integer
inequalities certify it. The bound accounts for a directed evaluation
through at most 26 roots and 29 factors before rounding to Q14.
Tests also run the opposite rounding direction at the inverse endpoints.

The ordinary frame matrix sees the residual expression including the
guard and coordinate arithmetic. Its physical read, setup and byte rows
price gathers and captures. Its opcode prices cover packed shuffles.
Only selected tables receive storage. Unconstrained color arithmetic
keeps its existing behavior.

## Discovering coordinates from the DAG

For a smooth transfer, follow the unique varying child through the DAG.
Repeated edges to the same child count once. A fork ends the walk. The
[first arithmetic producer](../../pixelflow-search/src/representation/transfer/symbolic.rs)
can supply a coordinate when interval analysis proves its range is in
[0,1] and the existing native proof bounds its arithmetic error. Replace
that producer by a fresh coordinate and differentiate the residual.
Add L times the producer error to the certificate. For exp(−t⁴) written
with two multiplies this finds t⁴. The reader computes the producer and
the table stores exp(−u). No inversion is needed. This pass makes one
proposal from the original DAG and does not recurse through new tables.

Try the two addresses independently. For example, at absolute error
1/15500 neither table for t⁴ in t fits the available intervals. Using
u = t² leaves u² to interpolate. After accounting for the product rounding,
636 intervals suffice. This case is covered by the [transfer tests](../../pixelflow-search/src/representation/transfer.rs).

For each guarded power coordinate v, inspect the reachable first and
second derivative DAGs before pricing. The [coordinate fitter](../../pixelflow-search/src/representation/transfer/power/change.rs)
admits two forms with proven inverses. A square v·v offers a quadratic.
A nonzero constant over v offers a normalized rational function. Match
the slopes at the endpoints of the new transfer. For L = F′(0) and
R = F′(1) the solutions are

    g(v) = v (1 + b − b v)     b = (L − R) / (L + R)
    g(v) = v (1 + b)/(1 + b v) b = sqrt(L/R) − 1

Round b to sixteenths. Reject identity duplicates and values outside the
proved monotone ranges. The slope match proposes coefficients. It does
not establish the error bound. With H(g(v)) = F(v), bound

    H′  = F′ / g′
    H″  = (F″ g′ − F′ g″) / (g′)³.

Here x = l + (1−l)v, F = a x^q + c and g′ = P B^r for an affine B.
Consequently H″ has the sign of the affine residual
(q−1)(1−l)B − r B′ x. On each interval this identifies possible
interior maxima of H′. Bound the remaining magnitudes by outward
endpoint products. Refine to at most eight levels, keeping the wider
bound whenever refinement ends. The fitted reader reserves L/2¹⁴
for address arithmetic. Only a winning table needs the inverse.
Use integer division for the rational map and 52 binary steps for
the quadratic. No inverse runs at pixel frequency.

The matrix sees the original proposals and all certified new readers,
including arithmetic, demand, setup, bytes and actual physical loads.
The [precision sweep](../../pixelflow-search/src/runtime/precision.rs)
uses [selected splicing](../../pixelflow-ir/src/arena.rs) to traverse the
chosen children for each trial. A shared site is visited once in that
trial, original bindings retain their slots and rejected alternatives
receive no bindings. The search compares the same assignments as before.
This optimization changes the compiler's work for each trial.

## Packed endpoints

Uniformly spaced endpoints that fit signed halfwords can also use the
[existing byte lookup](../../pixelflow-ir/src/kernel.rs). One row holds
eight values spanning seven intervals. Duplicate the boundary sample,
rotating each successive row so the global sample j always occupies slot
j mod 8. For interval i, the four byte selectors 2i through 2i+3 return
both adjacent halfwords. The selectors must fit a byte, limiting this
layout to 127 intervals. One mask per boundary selects the correct row
with XOR and AND. The blend retains ordinary signed carries. The existing
target selector decides whether to keep a native shuffle.

Charge the actual padded word count once per shared capture and the
target price of every shuffle plus the explicit selection operations.
The model has no extra calibrated price for register residency or reloads.
The 21-endpoint cubic needs three rows, 48 bytes in total.

## Pricing and execution

The [physical price](../../pixelflow-search/src/egraph/extract/storage.rs)
counts the selected consumer DAG including addressing, interpolation and
reads. The same `calls.materialize` row prices storage, writes and gathers.
Setup is charged once per shared declaration over the frame horizon.
The compiler's own host arithmetic to generate constants is outside the
execution score. Compatible calls can share one table at different inputs.
Only winning tables get populated. Bound scenes keep the immutable codes
across frames and include them in their existing archive.

This offer is enabled in exact CPU frame planning with table bindings.
Arbitrary-origin rows without a capture owner, filtered producer planning
and GPU compilation retain their existing storage choices. Spatial placement
after precision selection can still make separate choices.

Before comparing implementations, frame and row selection both ask the IR
to lower any open derivatives. A value tolerance on `h` says nothing about
the derivative of an approximation to `h`. If differentiation requires that
guarantee, the compiler reports the missing derivative contract. For example,
a rounded implementation of sine could turn the derivative into zero.
The derivative of `floor(h)` already vanishes between jumps and does not
require a derivative of `h`. Another reader of `h` can still select a table.

For `h(t)=t²(3−2t)` and ε = 1/510, L = 3/2 and M = 6. The compiler offers
389 midpoint values or 20 intervals with 21 endpoints. They occupy 1,556
and 84 bytes respectively. A radially symmetric argument still costs work
each pixel. Small tables do not guarantee cheap indexed reads.

## Reproduction

The [radial test](../../pixelflow-graphics/tests/radial_transfer.rs) runs
the ordinary 960 × 540 scene. It also increases arithmetic prices to
exercise both lookup strategies, then varies just the byte price between
them. The timing control uses identical target code generation on the three
selected programs. A single thread renders full frames in native bands,
rotating through all six orders after warmup. The clock excludes compilation,
allocation, validation and presentation.

```sh
PF_PATH_AUDIT=1 cargo test --locked --release -p pixelflow-graphics --test radial_transfer -- --nocapture --test-threads=1
cargo test --locked --release -p pixelflow-graphics --test radial_transfer -- --ignored radial_bench --nocapture --test-threads=1
```

`TRANSFER_OFFER` describes a legal option. `TRANSFER_TRIAL` records its
whole-consumer rank, including any signed ranking offset. `TRANSFER_CAPTURE`
records the chosen data. No capture is created for the direct winner.

The [symbolic comparison](../../pixelflow-graphics/tests/symbolic_transfer.rs)
compares the default CPU choice with direct arithmetic, the unconstrained
target implementation, midpoint gathers, interpolated gathers and packed
interpolation. Control prices only affect selection. Every winner gets
normal emission. The test checks the selected form and all 518,400
pixel values. On ARM64 the benchmark scans both native band images
for table instructions. PREP measures representation selection and
binding only. TIME measures warm scalar band execution in nanoseconds.

```sh
cargo test --release --locked -p pixelflow-graphics --test symbolic_transfer -- --nocapture --test-threads=1
cargo test --release --locked -p pixelflow-graphics --test symbolic_transfer -- --ignored symbolic_bench --nocapture --test-threads=1
```

The [sRGB test](../../pixelflow-graphics/tests/symbolic_transfer/srgb.rs) applies the
[linear-light to sRGB curve](https://www.w3.org/TR/css-color-4/#color-conversion-code)
to a radial input. It checks the scalar error against an independent
reference and checks the archived tables and packed pixels of an ordinary
CPU scene. The benchmark rotates direct arithmetic, unwarped interpolation, the
automatic choice, two packed controls, and three controls for rational
and quadratic addresses. Only the automatic arm uses unchanged prices during
selection. All arms use the same target for emission. The scene comparison
uses default compilation in both cases, resolving the direct implementation
before scene planning in its control. Its red channel varies while the
other channels are constant.

```sh
PF_PATH_AUDIT=1 cargo test --locked --release -p pixelflow-graphics --test symbolic_transfer -- srgb:: --nocapture --test-threads=1
cargo test --locked --release -p pixelflow-graphics --test symbolic_transfer -- --ignored srgb::srgb_bench --nocapture --test-threads=1
```

For cold timings run each control in its own process. The test reports
scene construction, first render, 48 subsequent frames after warmup and
the selected table lengths. The direct control includes direct resolution
in setup. The automatic control uses ordinary frame planning. Use a
separate build of the previous root-only compiler with the same cold
test for the baseline. Disable path auditing for timed runs.

```sh
SRGB_BENCH_MODE=auto cargo test --locked --release -p pixelflow-graphics --test symbolic_transfer -- --ignored srgb::srgb_cold --exact --nocapture --test-threads=1
SRGB_BENCH_MODE=direct cargo test --locked --release -p pixelflow-graphics --test symbolic_transfer -- --ignored srgb::srgb_cold --exact --nocapture --test-threads=1
```
