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

## Build-time captures

For a native CPU scene builder, set `PF_COORDINATE_CLASSES=bake` before
`Plan::frame`. This adds a fourth storage option to the same frame
extraction. The switch enables offers. A high price can still leave every
producer live. The other modes retain their original meaning. Enabling
this during ordinary preparation incurs the work in that process. To
move it out of the application, archive and link the selected scene as
described in [linked CPU scenes](2026-12-24-linked-cpu-scenes.md).

A closed table on the ordinary rectangular grid qualifies directly. For
a moving grid, the [support proof](../../pixelflow-search/src/runtime/tiles/coordinates/bake.rs)
works on absolute labels. It recognizes positive guards bounded by

\[
  0 < U - \lVert (s_x i+b_x,s_y j+b_y)\rVert / D - P,
  \quad U \le M,\quad D>0,\quad P\ge0.
\]

A literal ceiling or a clamp supplies the bound. Positive scaling, a
clamp at zero, additional conjunctions, and scaled fractional penalties
are supported. Integer centers give an exact integer test against
\(\lceil(MD)^2\rceil-1\). Integer square roots determine each live row
span. No pixels, example bindings or animation frames enter that proof.
The implementation recognizes a subset of equivalent expressions.

The condition must stay false outside the disk after every selected
substitution. Distance, bound and sign proofs keep their original
operands. A lookup of a whole nonnegative penalty preserves its sign,
including when clamped or padded. A use in the other arm or outside the
guard defeats that restriction. Conflicting disks require unrestricted
demand. Every remaining input of the absolute producer must be fixed.
A varying translation may remain in the reader. A default value for
a changing input proves nothing about its future values.

For example, centers at \((60i+30,60j+30)\) and a maximum reach of
approximately 320 give 88 live labels on a 10 by 10 grid. The producer
evaluates 88 points. Twelve padding words keep the ordinary constant-time
address calculation. One scalar table occupies 400 payload bytes.

The buffer leaf pays once per shared producer, shape and support. The
`cell.bake` scope prices its `calls.materialize` row. The `body_work`
column prices offline producer work, `bytes` counts stored payload,
`stores` counts decoded slots, and `planes` and `programs` each count one.
The prior gives offline work zero weight. These charges amortize over
the frame horizon. Addressing and `cell` reads are still paid on demand.
These are estimates, with no learned calibration of build costs or code size.

[Preparation](../../pixelflow-core/src/lattice/materialize/indices.rs)
runs only the reachable winning producers using the target's ordinary
extracted-code path. It attaches the results as immutable kernel inputs.
The archive interns the words, so loading restores data without a producer
entry or a per-frame fill. Other dynamic tables can still run. With
`PF_COORDINATE_TRACE=1`, compare `STORAGE_BAKE` offers and live captures,
`AOT_CELLS` build evaluations and payload, and `TABLE_FILL` runtime work.

### Combining interpolation with a cell proof

The proof must remain true after the other selected storage reads replace
their subexpressions. An interpolated floor may cease to be an integer.
Interpolation below the floor can also change the span of its input. In
either case the label cannot justify an exact lookup. If filtering can
change a guard, the original guard no longer proves that a sparse disk
contains every active label. Ordinary moving grids remain candidates
when their own address proofs hold. Unrelated filtered reads leave the
proof intact. The check considers all eligible filtered sites before
extraction, so it can miss opportunities when a competing filter loses.

### Refreshing a bounded set when a scalar changes

Set `PF_COORDINATE_CLASSES=update` during CPU frame planning to include the
`bake` candidates and [guarded updates](../../pixelflow-search/src/runtime/tiles/coordinates/bake/update.rs).
Let \(L\) be the two absolute integer labels, \(u\) the changing scalars,
and \(P(L,u)\) a guard whose true set lies in a proved disk for every
binding. If the true branch uses a scalar \(R(L,u)>0\), define

\[
 S(L,u) = \operatorname{if}(P(L,u), R(L,u), 0).
\]

The entire expression `if P then F(R) else B` can use
`if S > 0 then F(S) else B`. Other uses of R keep their original meaning.
Only the whole conditional enters the same equivalence class. A single
private gather supplies both the test and the value. The current proof
requires a positive literal lower bound via Max, a closed guard after
cutting the labels and the same interpolation checks as the disk proof.

The [frame extractor](../../pixelflow-search/src/egraph/extract/storage.rs)
can choose the original schedule, a direct evaluation of S on the
support, or a version with closed label expressions lifted as one group.
The `cell.bake` scope prices each immutable capture. The `cell.update`
scope uses the same `calls.materialize` row for the remaining producer,
stores, key comparison, allocated bytes and programs. Work is priced at
each actual row width, assuming one update per frame. This conservative
estimate omits savings from repeated keys and the cost of copying a
still-live snapshot. The ordinary `cell` scope prices the shared read.

A zero border makes a clamped read outside the support inactive. For
example, 88 live cells in a 10 by 10 square occupy 12 by 12 slots after
padding. An update runs only the 88 cell computations. The archived
producer retains immutable inputs and row spans. Its first demanded bind
fills the table. Later binds compare only the producer's remaining scalar
arguments with the last successful key. A translation used solely in the
address leaves that key unchanged. A live prior frame retains its original
table through copy-on-write. The mutable table owner still binds serially.
With `PF_COORDINATE_TRACE=1`, inspect `UPDATE_PRICE`, `STORAGE_UPDATE`,
`UPDATE_FILL` and `UPDATE_HIT` separately from the timing run.

A changing producer evaluates the complete support even when the current
viewport or a nested guard requests only part of it. Every operation in
the proposed producer must therefore be defined over that whole support.
The current proof accepts division by a nonzero literal and square roots
of sums of squares. An unproved partial operation keeps its original
demand. This affects admission of the new update only.

### Distinguishing a cheaper fill from a hit

Trace the producer at [binding](../../pixelflow-core/src/lattice/materialize/indices.rs).
The key compares the bits of the remaining scalar arguments. A scalar that
enters through a clamp can therefore change the key even if the clamp's
output stays constant.

In a 960×540 CPU frame replay, the selected update replaced two 33×48
tables with 88 active cells. There were 50 demanded refreshes in the
100 post-warmup samples and no hits on the new table. This saved
50 × (2 × 33 × 48 − 88) = 154,000 evaluations. In a separate control,
all six changes to the translation alone hit. In one 25-sample window,
all 25 raw scalar values were distinct while the clamped result was
always one. Keying on that result would require proving that every
path from the scalar into the producer passes through the clamp.
