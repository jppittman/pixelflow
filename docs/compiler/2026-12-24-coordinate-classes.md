# Caching by the coordinate labels a producer sees

Consider a scalar field on a pixel-center grid. Fix its frame arguments.
Suppose every varying path to one producer passes through one of two
integer labels. Write the producer as

\[
  h(x,y,u)=g(L_x(x,u), L_y(y,u), u).
\]

Different pixels with the same pair of labels agree on this producer.
An X or Y read outside that cut stays at its original frequency.
This is a physical alternative scoped to a bound frame. It does not
change the algebra of a kernel used on other domains.

## A rectangular table

For an axis of length \(N\), let \(L(i)=\lfloor t+s(i+1/2)\rfloor\).
The translation \(t\) can be a frame expression. Let \(b\) be the
label at the lower-valued endpoint. Monotonicity and the floor inequality give

\[
  0 \le L(i)-b \le \lceil |s|(N-1) \rceil.
\]

For \(0<|s|\le 1\), adjacent labels differ by at most one. Thus the
entire integer interval between the two endpoint labels is reachable
before accounting for demand. Allocate the upper bound plus one.
The last slot can be unused depending on the translation. A missing axis
has extent one. For example, a 960-pixel axis scaled by 2 and divided
by 60 needs at most 33 entries for any translation.

The origin changes with the same arguments as the consumer. The producer
uses \(b+j\) in place of the label and keeps its original arithmetic.
The address uses the original label minus \(b\). Substituting the labels
back must restore the exact source term. The slope proof works over
rational values of literals under PixelFlow's algebra. It does not bound
roundoff at an integer discontinuity for arbitrary extreme translations.

[Discovery](../../pixelflow-search/src/runtime/tiles/coordinates.rs)
works on the linked DAG after application coordinates have been substituted.
It admits scalar cuts at sharing sites and exits to other domains. A mixed
axis, an unaccounted varying dependency, a free index, a variable slope,
or a dimension outside the supported range leaves the direct computation
available. There is no assumption about a spell, texture or shader name.

## The decision and the binding

[Frame placement](../../pixelflow-search/src/runtime/tiles/frontier.rs)
submits the offers alongside projected planes, filtered names and loop
tables. Only the CPU frame binder supports these tables. The
[shared extractor](../../pixelflow-search/src/egraph/extract/storage.rs)
sees both the ordinary computation and a Gather with actual key operands.
The table buffer is the shared setup node. Identical producers with the
same captured identities and extent pay that price once.

The [materialization matrix](2026-12-22-search-decision-matrices.md)
prices the table lattice, its stores, byte count, reads, setup, and the
original address DAG. The local scopes are `cell` for reads and
`cell.producer` for setup. They both edit `calls.materialize`.
A closed table amortizes over the planning horizon. A dynamic one is
priced as a refresh every frame. Reader demand can avoid refreshes at
binding time. Pricing does not predict the exact future frequency of
those skips.

[Table binding](../../pixelflow-core/src/lattice/materialize/indices.rs)
executes a demanded producer on a zero-based integer grid and retains an
immutable snapshot across readers. Rebinding must leave any earlier
snapshot intact. The [scene archive](2026-12-24-linked-cpu-scenes.md)
uses the producer's stored dimensions for both one-row and rectangular
tables.

## Native experiment

Set `PF_COORDINATE_CLASSES=on` before planning the frame. The default
is `off`. Use an independent run with `PF_COORDINATE_TRACE=1` for
proposal and per-bind counts. A selected offer can disappear during
specialization. Separate proposed sites, extraction wins, live tables,
actual fills and demand. Filled elements include any unused edge slots.
Never count offers as work eliminated. Use identical model, binding
sequence, target, application limits and time ceiling in both arms.

## Across bindings and callers

Set `PF_COORDINATE_CLASSES=persistent` to offer a third alternative alongside
direct evaluation and a fresh table. For each proved cut the compiler also
constructs the expression on absolute integer labels. Substituting those
labels must recover the original producer. Substituting each window origin
plus its local coordinates must recover the ordinary table producer.
These are the same two proofs regardless of whether the table gets kept.

The [frame extractor](../../pixelflow-search/src/egraph/extract/storage.rs)
prices retention through `calls.materialize` and `calls.reuse` with the same
horizon and target prices as the rest of the frame. The retained table has
its own buffer identity. The estimate includes the origin programs, key
comparison, payload, producer, stores, reads and potential sibling windows.
For an invariant body the prior is one cold grid and a shift by one cell
per moving axis on subsequent bindings. If the body still has changing
captures the estimate is a full refresh. Actual occupancy depends on
movement and demand. These priors are tunable through the existing rows.
The shift assumption itself is fixed. No new weights were trained.

The [CPU binder](../../pixelflow-core/src/lattice/materialize/indices/resident.rs)
groups equal producers by their full canonical expression and fixed
captures. Each group sees one previous immutable snapshot per reader,
plus new samples already computed in the current binding. Compare all
remaining dynamic capture values in canonical order before intersecting
rectangles in absolute label space. Equal windows share an allocation.
Partial overlaps copy the hits and fill the missing rows or individual
cells using the original arithmetic. An undemanded reader can keep its
last window, so a later hit need not refer to the immediately preceding
frame. Movement beyond the representable integer domain reports the
fallback and invalidates that window. No table resource may escape the key.

The residual always pays its address and read costs. The spatial and
persistent arms both cover the full rectangular producer when its gate
admits it. No pixel mask or range bound is inferred from a recorded play
session. Retention is local to one prepared scene. Older snapshots held by
clients stay immutable. The [archive](../../pixelflow-core/src/lattice/materialize/indices/archive.rs)
stores the origin programs, family and input slots, and starts cold when
linked. The original layout stays valid for schedules without retention.

For tracing, `STORAGE_PERSIST_TOTAL` gives offers, wins, live tables and
capacity. Each `RESIDENT` record gives a requested window, hits from the
same reader and hits from another reader, then fresh evaluations and a
fallback flag. Their three sample counts must sum to width times height.
A `TABLE_FILL` record describes capacity even when the refresh was partial.
