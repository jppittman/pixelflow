# Immutable tables under moving coordinate maps

The [frame planner](../../pixelflow-search/src/runtime/tiles/frontier.rs) can restrict a pure producer to the tuple of integer values its callers supply. This extends [joint coordinate classes](2026-12-25-joint-coordinate-classes.md) to nonlinear maps. The ordinary CPU path considers this choice whenever the frame permits exact table storage. No application annotation is required.

## The cut

Write a producer as H(row(p,t), cell(p,t)). The caller supplies pixel p and current inputs t. For instance, row can be the floor of an angle, and cell can depend on row as well as a continuous position. Two samples with the same pair produce the same H. The pair is a sufficient key. It need not be minimal, independent, invertible or stable between frames.

[Discovery](../../pixelflow-search/src/runtime/tiles/coordinates/bake/nonlinear.rs) traverses the linked expression. A floor can supply an integral label with finite support. Total real operations above the labels merge their ordered inputs, up to the dimensionality of the table ABI. A path from a varying input that bypasses all labels keeps that consumer live. The compiler substitutes the original labels back into the abstract body and checks the expression against the source. It leaves symbolic derivatives, filtered addresses, open binders and external buffers outside the proof.

[Enclosures](../../pixelflow-search/src/runtime/tiles/coordinates/bake/nonlinear/span.rs) start from the frame extent and mathematical operator bounds. A uniform default or a recorded binding gives no range evidence. A [reflection](../../pixelflow-search/src/runtime/tiles/coordinates/bake/nonlinear/span/norm.rs) of a unit vector by a unit normal is bounded even if the slopes used to build the normal are unknown. Every component must participate in the same dot product with the correct multiplicity. An unsupported proof leaves the original computation available.

## Selection and lifetime

Equal closed bodies use a common rectangle covering the callers' proven support if the rectangle fits the exact address domain. Otherwise each caller keeps its own supported rectangle. Unreachable entries within the rectangle are allowed only because the producer is total on the rectangle. The [physical extractor](../../pixelflow-search/src/egraph/extract/storage.rs) prices body work, storage and reads with the existing materialization matrix. Only selected live tables are populated. The linked CPU image holds the immutable data. Each view computes its current address. Continuous details and separate dependence on time remain in the residual.

A local minimum can occur when several consumers of H each choose a table. Converting one back to arithmetic would pay for H while retaining the other tables. A [group trial](../../pixelflow-search/src/egraph/extract/grouped.rs) instead tries replacing reads at the same ordered address that each have a unique non-gather alternative. It charges the extraction effort budget, rejects dependencies into the affected suffix, and reprices the combined change using the same [whole-root settlement](../../pixelflow-search/src/egraph/extract/fixed_point.rs) as individual edits. An accepted group invalidates the old reachability projection. Other addresses can then benefit from a newly shared producer. The search remains bounded and heuristic.

Use `PF_PATH_AUDIT=1 PF_COORDINATE_TRACE=1` in a diagnostic run to relate `STORAGE_LABEL` offers to `STORAGE_BAKED` selections and `AOT_CELLS` allocations by buffer identity. The allocation counts the entire enclosing rectangle. It does not measure how many distinct keys occur during playback.
