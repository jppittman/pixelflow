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
original row. Keep the residual DAG intact. A second raw coordinate path,
incompatible slopes, unproved arithmetic, or a read from an unknown
resource prevents the offer for that value. Its children keep their
individual proofs. No output sampling, whole truth table or global
e-class equality is required.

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

## CPU scenes and pixel bands

[Pixel compilation](../../pixelflow-core/src/lattice/manifold/strip.rs)
offers the same projection for the closed expression chosen by frame
placement. This happens before splitting the full extent into worker bands.
The price uses the target's arithmetic width. A bound row selection with
a settled schedule passes its direct price to the same comparison.
With `PF_PATH_AUDIT=1`, `PIXEL_STRIP` records the extent, row shift, key
count, direct and materialized scores and whether materialization won.

For a winner the compiler emits the extended row at pixel centers and
captures the final packed bits. Worker band starting rows are global,
including for a short last band and out-of-order requests. Only active
words are copied. The [archive](../../pixelflow-core/src/lattice/manifold/cache/layout/archive.rs)
retains the shift and interns the immutable words. The loader validates
the overlap and the length before making any row available. A closed
strip needs no executable entries. An ordinary live manifold still uses
its general compiler for an origin outside the proof. A linked scene
requires its declared pixel grid.

## Intermediate tables in a moving image

The copy requires a closed output. For a moving overlay, ordinary CPU
[frame placement](../../pixelflow-search/src/runtime/tiles/frontier.rs)
instead analyzes the linked expression before worker band selection.
[JointKey](../../pixelflow-search/src/representation/joint.rs) finds
values where the reader has a different or unknown key, sort or lifetime.
A shared value can also qualify. A closed joint output keeps the whole-row
copy path. The proof checks the extended row once per slope across all
eligible sites.

For a fixed frame binding `u`, the same key law holds for `F(x,y,u)`.
Uniforms agree at corresponding samples. Their defaults supply no affine
coefficients. A completed fold preserves the law when paired iterations
have the same bounds and body values. An expression with a free index
cannot become a table. A closed prefix can compete with its changing
reader even when both have the same key.

The [table producer](../../pixelflow-search/src/runtime/tiles/coordinates/bake/joint.rs)
evaluates `F(k+0.5, 0.5)` once per integer offset. Each consumer uses its
global pixel center to read offset `(X-0.5) + s*(Y-0.5)`. The width must
preserve every half-integer center. Word values use bit casts and masks
use zero and one. A producer with no live arguments becomes an immutable
capture. A producer with live inputs uses the existing frame table binding.
A guarded value requires a proof of total arithmetic unless another reader needs
it unconditionally. Symbolic derivative operands stay continuous.

The [frame extractor](../../pixelflow-search/src/egraph/extract/storage.rs)
prices direct computation, spatial planes, captures and changing tables
on the same graph. The existing `calls.materialize` row sees the build
work, stores, bytes, programs and physical load cost. The projected
coordinates and decoders remain visible in the shared candidate DAG.
For each distinct read the extractor uses the ordinary gather lowering
to price the additional floor, bounds and address arithmetic. It excludes
operands already visible in the graph, prices the remainder at their
actual lattice frequencies and takes the integer cost per visit. The
backend primitive stays out of the expression graph. Different gathers
can still be charged separately for common lowered address fragments.
Only reachable winners allocate
tables. The default CPU path offers these cuts independently of the
[separate moving-label modes](2026-12-24-coordinate-classes.md).

The [overlay regression](../../pixelflow-graphics/src/render/contract/archive.rs)
checks a single 2,038-value gradient under two live frame bindings. The
default prices keep the cheap cubic direct. A zero physical read price
selects the table while still paying for its address. With `PF_PATH_AUDIT=1`,
`STORAGE_JOINT` counts candidates by lifetime. `STORAGE_BAKE` reports the
combined immutable offers, winners and live samples. `STORAGE_CELL` records
each selected changing table. Set `PF_COORDINATE_TRACE=1`
to see the dimensions and bytes of each actual fill in `AOT_CELLS`.


## Fold indices

For a closed loop range with known count and exact integer endpoints,
[projection by ordinal](../../pixelflow-search/src/runtime/tiles/indices.rs)
can store the visited indices densely. In a loop over 2, 5, 8, 11 the
producer computes at 2 + 3j for j in 0..4. The consumer uses j directly.
The combiner and the iteration order stay the same. An unknown count or
a nested reuse of that binder prevents this remapping. A changing table
rebinds through the existing CPU index path.
