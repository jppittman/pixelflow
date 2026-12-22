# Keep expression cost as a matrix until the schedule is known

**2026-12-22 · Design proposal · PixelFlow at `c834c5be1`**

An expression tells us **which operations depend on which inputs**. A
schedule tells us how often they run. A target supplies prices. Keep these
three facts separate until the compiler needs to compare alternatives.

[Variance is factorization](../DENOTATION.md#7-variance-is-factorization-the-schedule-is-a-factorization-of-the-domain).
The same projection that lets codegen lift a value out of a loop can index
a row of the cost model. A named kernel can publish those rows once and a
caller can reprice them at a different extent.

## What a kernel publishes

For one particular expression DAG, let `M[S, op]` count the distinct live
operations of kind `op` whose free binders are exactly the set `S`. Count
each shared definition once within the same evaluation scope. Store only
rows that occur. The empty set means invariant over the lattice. A uniform
can still change between calls.

For a straight-line computation with one visit count per row, let `v[S]`
be the number of visits to that row and `w[op]` the cost per operation.
The arithmetic estimate is

```text
features = vᵀ M
cost     = vᵀ M w
```

The matrix belongs to a form. Two equivalent forms can have very different
matrices. Keep them distinct through comparison. An e-class containing
both has no single operation inventory.

Today [ChoiceCost](../../pixelflow-search/src/egraph/extract.rs) reports
scalar tree and DAG totals. [LatticeShape::evals](../../pixelflow-ir/src/variance.rs)
supplies traversal counts. Start by deriving the same DAG total from the
matrix under the same traversal and [operation prices](../../pixelflow-search/src/egraph/cost.rs).
Keep the scalar interface for consumers that only need a comparison.

## Two ways to compute a sine

Suppose the algebra has established that `sin(X + Y)` equals
`sin(X) cos(Y) + cos(X) sin(Y)`. The cost model has no authority to
assert that equality. Its job is to price the two legal expressions.

| Form | Free axes | Sin | Cos | Mul | Add |
| --- | --- | ---: | ---: | ---: | ---: |
| Direct | XY | 1 | 0 | 0 | 1 |
| Separated | X | 1 | 1 | 0 | 0 |
| Separated | Y | 1 | 1 | 0 | 0 |
| Separated | XY | 0 | 0 | 2 | 1 |

For a dense W × H image, use row order `[∅, X, Y, XY]`.

| Schedule | Visits | Transcendental evaluations |
| --- | --- | ---: |
| Direct, one pass | [1, WH, H, WH] | WH |
| Separated, Y outer and X inner, no storage | [1, WH, H, WH] | 2WH + 2H |
| Separated, reuse X across rows and Y across columns | [1, W, H, WH] | 2W + 2H |

The middle row is why the schedule matters. Hoisting Y alone can make
this rewrite worse. On a 1920 × 1080 grid, the last row needs 6,000
scalar transcendental evaluations against 2,073,600 for the first.
The combine still runs at every pixel. These counts predict no particular
speedup.

Four stored `f32` strips occupy `8(W + H)` bytes, or 24,000 bytes here.
A row-major implementation could instead store just the two X strips
and keep the current Y pair in registers. That uses 15,360 bytes of
strip storage. Both choices have the same arithmetic counts. Distinguish
them by charging for setup, stores, loads and storage lifetime. A second
frame can reuse populated strips only while the relevant captures,
coordinate maps and sample domains still match.

## What crosses a call

Let `K(u,v) = mix(F(u), G(v))`. The result depends on both coordinates.
Publish the two narrower factors as well, with their identities, local
dependencies and the edges by which the combine reads them.

For a call with actual arguments `aᵢ`, map a local row S to the union
of the caller dependencies of the arguments named in S. Preserve free
outer binders and respect the scope of every local reduction. For
coordinate rows this is a sparse matrix P with a single 1 per local
column. The caller's provisional inventory is `P M`.

| Call | F row | G row | Combine row |
| --- | --- | --- | --- |
| K(X,Y) | X | Y | XY |
| K(Y,X) | Y | X | XY |
| K(X+Y,Y) | XY | Y | XY |
| K(X,X) | X | X | X |

The argument expressions have their own cost. Charge them once when live.
A merged row sums counts, but a merged expression identity can eliminate
work. For example, `K(X,Y)` and `K(X,Y+1)` share `F(X)` with matching
captures. Conversely, `F(X)` and `F(X+1)` both occupy row X and generally
compute different values.

Keep the identities and use edges alongside the matrix. Use them to
count work eliminated only when the last live reader disappears, and to
charge a shared producer once. If a substitution changes the DAG through
simplification, rebuild the affected counts. Repricing an unchanged
summary needs no traversal of the original expression.

## Where the simple product ends

Two X-only terms may have different guards or live in different folds.
Split a row whenever its members have different visit counts. A useful
row key includes the projection, evaluation scope and demand region.
A fold owns the work that varies with its index. Distinct loops can
reuse a binder slot without sharing their computations.

For each proposed schedule, assemble one feature vector. Include the
residual arithmetic, work to populate demanded cells, duplicated work,
reads, writes, and bytes retained. Count cold setup once over the
expected reuse horizon. Keep hard legality and storage constraints
outside the score. A zero price cannot authorize a stale capture or
an invalid reconstruction.

Stack these vectors as rows of an input matrix A. One named weight
vector w prices every alternative in common units. `A w` yields one
score per schedule. Keep the feature names, units and initial weights
together. Record the raw rows and the chosen schedule so a new set of
weights can replay the comparison. For target-specific effects such as
spills, use estimates available at the relevant phase or rerank after
lowering. Keep non-additive interactions out of the additive extractor.

## What can be learned

For a fixed schedule with feature row a, the prediction is `a w` and its
gradient with respect to w is a. Fit target weights to measured execution
times with the symbolic analysis held fixed. Choosing the winning schedule
is discrete. A training run needs measurements of alternatives, including
some the current weights reject.

Keep compile time and execution time separate. Compare total time over a
stated horizon when choosing whether to spend compilation effort. Following
the [benchmark correction](2026-09-07-benchmark-correction.md), evaluate
choices within the same workload and report held-out end-to-end timings.

## First experiment

1. Collect sparse rows for an already extracted DAG. Check that their
   weighted sum reproduces the current scalar cost for straight-line,
   unguarded graphs at several extents.
2. Check the four calls above against an independent traversal after
   substitution. Include the shared and shifted X cases and a dead argument.
3. Price the three sine schedules. Record the generated loop placement,
   actual storage, and cold and warm timings. Verify expression equivalence
   separately from profitability.
4. Replay the same rows with different extents and weights. Check that
   repricing leaves the expression untouched and performs no saturation.
   Recompute visit counts whenever the schedule changes.
