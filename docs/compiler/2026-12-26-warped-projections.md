# Factoring a material in its own coordinates

A caller samples a product of fields at a moving point `b = W(p,t)`. A use of
time inside `W` changes the sampling address. A second path from time to a
projection can change the material even at fixed `b`. The compiler factors the
live projections into a shared product `S(b)` and a residual
`L(S(W(p,t)), W(p,t), t)`. No inverse of the warp is required.

For example, suppose three results are

    F = a(u, v)
    G = a(u, v) × highlight(t + q(u))
    H = floor(v) + q(u)

The maximal product contains F, q and H. F crosses the cut both as a root
and as an input to G. A projection that mentions time can therefore expose a
whole static subgraph. A continuous reconstruction may be possible for F or q.
H contains a step. Its exact evaluation, a guarded reconstruction and any
proved integer label table can compete independently of the smooth profiles.

## The dependency calculation runs in PixelFlow

[Linking](../../pixelflow-search/src/runtime/tiles/frontier.rs) retains each
caller's two ordered arguments. Treat them as variables and group the reachable
outputs by those arguments. [The word kernel](../../pixelflow-core/src/lattice/materialize/body.rs)
takes a seed and the operand facts at each vertex. Its dependency join is
Boolean OR. The flags say whether either axis, an uncut input, or an operation
requiring exact evaluation reaches the result. A shared input through two
paths remains a dependency. XOR would cancel it.

A local value depends on at least one axis and has no uncut input. The
smooth subset excludes paths through discrete or unsupported operations.
Its one-axis subset yields line profiles. The host also checks whether a
closed field is piecewise smooth over a known set of labels. For each family and
each operand the kernel evaluates `member(child) AND NOT member(parent)`.
The host supplies the DAG in topological levels, unions the marked edges
with the declared roots and binds the next batch. Tile width limits scratch
space only. The same compiled program serves different DAGs and all views.
No planning kernel executes during drawing.

[Abstraction](../../pixelflow-search/src/runtime/tiles/coordinates/bake/nonlinear/warp.rs)
builds all factors in one arena, checks substitution against each source, and
freezes a shared multi-root kernel. A time input or buffer remaining in the
product is an error. Direct evaluation on the original DAG is always legal.

## Representation and physical selection

The CPU frame must authorize automatic reconstruction. The supported maps
have finite signed ranges at drawable scale. [Enclosures](../../pixelflow-search/src/runtime/tiles/coordinates/bake/nonlinear/span.rs)
infer each range without specializing uniforms to initial values. A narrower
strip needs proof that every path to the output becomes insensitive outside
it. The other axis stays free. A one-sample halo covers the adjacent taps.
Readers of the same local producer share the hull of their supports.

The exact [bounded-label](2026-12-26-bounded-labels.md) path handles discrete
keys. Filtering cannot replace a label input, comparison input, derivative
operand or memory address. No proof about equal coordinates permits substituting
nearby ones in arithmetic saturation. Filtering uses the caller's separate
sampling permission. A continuous function can still vary rapidly between
samples. This analysis does not certify a maximum reconstruction error.

For a piecewise field, take every floor in its local DAG, including floors
inside other labels. [The guarded reader](../../pixelflow-core/src/lattice/materialize/body.rs)
computes their tuple at the actual query and at the clamped texel centers.
Use interpolation only if every tuple equals the query's tuple. Agreement
among taps alone would miss a narrow intervening region. On disagreement
evaluate the original expression. The floor itself remains exact. The
domain check requires a sign proof for a division, a nonnegative square
root argument and a positive second argument to atan2. A field consumed
as an exact label input elsewhere stays direct even if another reader
could tolerate filtering.

[Physical extraction](../../pixelflow-search/src/egraph/extract/storage.rs)
sees the address calculations, interpolation weights, two or four gathers,
shared subexpressions, stores, bytes and amortized setup. The existing
`calls.materialize` prices and local model apply. A declaration pays for its
setup once, even under different warps. Different retained scalar fields
each need their own storage and producer.

A guarded alternative cannot refer back to its own choice class. A private
leaf represents the original formula in the planning graph. The real
predicate and all tap addresses stay visible. Charge the remaining exact
work outside the predicate through the extraction guard row and the
materialization residual price. The physical solver already sums integrated
prices for both arms. The default guard row estimates half of the private
work. The predicate and sample reads pay full price. Sharing inside one
fallback counts once. The estimate can overcharge work shared between
fallbacks, and can undercharge a backend that evaluates both arms eagerly.
The emitted reader contains the original formula on its fallback edge.

[Coordinated trials](../../pixelflow-search/src/egraph/extract/grouped.rs)
can switch several outputs at one address, several views of a table, or a
connected family sharing both, in either direction. They use the existing
whole-root settlement and refinement allowance. Only live winners become
[plane recipes](../../pixelflow-core/src/lattice/materialize.rs).
`PF_PATH_AUDIT=1` reports BODY_PRODUCT, BODY_FIELD and BODY_OFFER during
discovery. BODY_MAP links original nodes to compacted IDs. BODY_GUARD
reports the estimated fallback work. WARP_WIN and STORAGE_GROUP record
selection and grouped trials. The search can exhaust its effort allowance
before coordinated trials, so check the log for actual attempts.

Each coordinated trial starts from the current live root. The shared pass
tries related material outputs first and gives existing exact table groups
their own turn. If either wins, rebuild reachability before any subsequent
trial. They draw on the same finite refinement allowance. This order is a
scheduling choice. It can change the last edit reached under a tight budget.
STORAGE_PRODUCTS reports the number and maximum width of the proposals.
STORAGE_GROUP counts an actual comparison. STORAGE_GROUP_SKIP distinguishes a
dependency that needs another ordering from an exhausted budget. The group
refinement is bounded and leaves the other representation selectable at
each individual site.
