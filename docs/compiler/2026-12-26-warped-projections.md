# Filtered reuse in moving coordinate systems

The frame compiler can discover that two sites sample one field through different
coordinate maps. For example, the same painted surface might be observed through
reflected and refracted rays. Its coordinates move as the viewer moves.

A named record can declare time for all its fields even if just one field reads
time. [Application linking](../../pixelflow-search/src/runtime/tiles/frontier.rs)
retains each pair of arguments before expanding the frame. For a group of named
results at the same arguments, [the cut](../../pixelflow-search/src/runtime/tiles/coordinates/bake/nonlinear/warp.rs)
treats the arguments as variables. A subtree feeding a changing result can be
static in those variables. Every path to a varying input must pass through one
of them. Substituting the original inputs back into the two-variable body must
recover the source DAG exactly.

The reconstructed body still has a continuous domain. Knowing that equal
coordinate pairs produce equal results does not authorize replacing them with
nearby pairs. The frame needs the caller's `Automatic` sampling contract to
offer the signed local grid at unit pitch. The existing explicitly sized grid
keeps its own scale and origin. The integer-label proof and exact table
implementation are described in [Bounded labels](2026-12-26-bounded-labels.md).
Inputs used as floor labels, bit patterns or gather addresses stay on their
original paths. An unbounded or unsupported map retains direct evaluation.

## Coverage

[Forward enclosures](../../pixelflow-search/src/runtime/tiles/coordinates/bake/nonlinear/span.rs)
start with the drawable and treat varying scalars as unknown. Each signed
argument needs finite support spanning at least the matching drawable extent.
A support reduction additionally requires that every path from the proposed
values to the frame output becomes insensitive outside the strip. For example,
an opacity clamped to zero can annihilate a color contribution. A second reader
without that opacity can keep the full range live. The proof holds the other
axis free. A one-cell halo contains the taps adjacent to the retained region.

The compiler combines the bounds for the same local producer across its
readers. It shifts sample centers by the signed origin and subtracts that
same shift at readback. Changing time only changes the address and residual.
The plane remains immutable for its capture lifetime.

## Physical selection

The [storage decision](../../pixelflow-search/src/egraph/extract/storage.rs)
is local to this frame. It sees the actual four taps, weights and address
expressions. It charges one setup per shared buffer and one evaluation per
shared expression. The existing `calls.materialize` coefficients price setup
and new read operations. The direct implementation stays available. No
filtered equality reaches arithmetic saturation or its cache.

Only live winners become [plane recipes](../../pixelflow-core/src/lattice/materialize.rs).
The existing tiled cache, binding API, and immutable ownership rules apply.
A multi-output surface can share coordinates and interpolation weights,
while each distinct sampled scalar still needs its own memory.

## Axis profiles within a surface

A continuous interior fragment can depend on just one argument before it
joins the other argument, a time-varying term, or a discrete operation. The
compiler can offer that fragment on its own, leaving its consumer live. The
profile proof treats the two arguments as independent leaves and accepts
constant arithmetic, polynomials and sine or cosine compositions. A floor,
comparison, address, word reinterpretation or derivative elsewhere on a
reader path protects its inputs. In particular a shared angle that feeds a
floor must stay direct even if another reader could filter it.

An axis profile uses the full signed range of its one input across all maps
plus a one-cell halo. Its other dimension has size one. Linear interpolation
requires two taps. The consumer still covers the drawable even though the
stored field has only one row or column. The physical extractor retains both
that read graph and any competing two-dimensional body. Its `filtered` query
sees the actual ordered operand paths of the proposed fragment. Setup and
read costs use `calls.materialize`. Only selected planes need storage.

This is still a filtered sample under the caller's reconstruction permission.
A continuous but rapidly oscillating profile can have substantial error
between grid points. No derivative certificate or higher sampling density
is inferred from continuity by this proposal.
