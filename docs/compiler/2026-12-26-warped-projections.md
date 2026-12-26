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
H contains a step. Its exact evaluation and any proved integer label table stay
available independently of the smooth profiles.

## The dependency calculation runs in PixelFlow

[Linking](../../pixelflow-search/src/runtime/tiles/frontier.rs) retains each
caller's two ordered arguments. Treat them as variables and group the reachable
outputs by those arguments. [The word kernel](../../pixelflow-core/src/lattice/materialize/body.rs)
takes a seed and the operand facts at each vertex. Its dependency join is
Boolean OR. The flags say whether either axis, an uncut input, or an operation
requiring exact evaluation reaches the result. A shared input through two
paths remains a dependency. XOR would cancel it.

A local value depends on at least one axis and has no uncut input. The
reconstructible subset excludes paths through discrete or unsupported
operations. Its one-axis subset yields line profiles. For each family and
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

[Physical extraction](../../pixelflow-search/src/egraph/extract/storage.rs)
sees the address calculations, interpolation weights, two or four gathers,
shared subexpressions, stores, bytes and amortized setup. The existing
`calls.materialize` prices and local model apply. A declaration pays for its
setup once, even under different warps. Different retained scalar fields
each need their own storage and producer.

[Coordinated trials](../../pixelflow-search/src/egraph/extract/grouped.rs)
can switch several outputs at one address, several views of a table, or a
connected family sharing both, in either direction. They use the existing
whole-root settlement and refinement allowance. Only live winners become
[plane recipes](../../pixelflow-core/src/lattice/materialize.rs).
`PF_PATH_AUDIT=1` reports BODY_PRODUCT, BODY_FIELD and BODY_OFFER during
discovery. WARP_WIN and STORAGE_GROUP record selection and grouped trials.
