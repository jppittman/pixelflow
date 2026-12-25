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
