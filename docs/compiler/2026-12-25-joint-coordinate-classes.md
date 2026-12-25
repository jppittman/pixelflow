# Sharing a bound grid through a joint coordinate

A pure grid can have many more sample positions than distinct inputs to
its expensive work. On a fixed rectangle let `F(x,y)` mean the complete
selected output word at integer offsets from the bound origin. A valid
strip of step `s` satisfies the equation

    F(x,y) = F(x + s*y, 0)

for every requested point. Its producer has width `K = W + s*(H-1)`.
For `0 < s < W`, the union of the row intervals is exactly `[0,K)`.
Row `y` reads the contiguous window starting at `s*y`, so a pitched
destination keeps all its padding.

## Which classes are safe

In Ashenhurst–Curtis decomposition a bound assignment can share a code
with another assignment when their cofactors on the free inputs agree.
Here the bound variables are the pixel offsets. Prove that every path
into the residual expression crosses a value determined by the same code
`x + s*y` or a constant. At that cut, all free-input cofactors agree by
substitution. The proof gives a sufficient partition. Distinct codes
can still produce identical colors.

For an affine cut `a + bx + cy`, prove exact arithmetic both on the original
grid and on the extended one-row producer and require `c = s*b`. The
extension matters because the last representative can lie beyond the
original row. Keep the residual DAG intact. This version stores the final
output only for a closed expression. A second raw coordinate path,
incompatible slopes, unproved arithmetic, or mutable state prevents the
offer. No output sampling, whole truth table or global e-class equality
is required.

## Which execution the caller gets

The [native row selector](../../pixelflow-codegen/src/pipeline.rs) selects
arithmetic once. On a proved bound grid, [storage pricing](../../pixelflow-search/src/runtime/tiles.rs)
compares the direct traversal with a one-row fill, storage and contiguous
reads. Common destination writes cancel. Direct execution wins ties.
Only the chosen shape is emitted. A winning strip is filled once at
compilation. [The grid](../../pixelflow-codegen/src/jit_cache.rs) owns
that immutable allocation and its origin. No shared arbitrary-origin
image may use the proof. The bound entry can serve any valid destination
pitch without another search or fill.

For the [coverage example](../language/2026-12-22-the-program-states-its-requirement.md#9-a-fixed-sampling-grid-can-remove-coordinate-conversions)
the Q14 input is `12 + 8x + 16y`. This gives `s = 2` and 2,038 values
for 960 by 540, or 8,152 bytes of word data. There are still 518,400
destination writes. Savings depend on the price of that traffic relative
to the displaced computation.
