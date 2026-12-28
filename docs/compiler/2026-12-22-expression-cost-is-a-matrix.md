# Keep expression cost as a matrix until the schedule is known

**2026-12-22 · Design and implementation status**

**Amended 2026-12-23.** [Schedule parameters](../language/2026-12-23-schedule-parameters.md)
supply the symbolic bounds at setup or resize. Existing uniform-bound
examples describe the earlier representation. Rebinding those counts in
a test models separate plans. Frame uniforms cannot select a new plan.

The proposal below starts from the scalar extractor. See [what runs
today](#what-runs-today) for the boundaries of the implementation.

An expression tells us **which operations depend on which inputs**. A
schedule tells us how often they run. A target supplies prices. Keep these
three facts separate until the compiler needs to compare alternatives.

[Variance is factorization](../DENOTATION.md#7-variance-is-factorization-the-schedule-is-a-factorization-of-the-domain).
The same projection that lets codegen lift a value out of a loop can index
a row of the cost model. A named kernel can publish those rows once and a
caller can reprice them at a different extent.

The arithmetic that evaluates these matrices is settled separately: bits and
small integers, never `f32` by default. See [arithmetic is
finite](../language/2026-12-22-arithmetic-is-finite.md). Every platform's
matrix has the same shape, so that one evaluator can price any target. See
[the program states its
requirement](../language/2026-12-22-the-program-states-its-requirement.md#4-one-shape-for-every-platforms-cost-matrix).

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

## The cost of a kernel is itself a kernel

For each legal schedule s of K, keep its predicted cost as a scalar
function of the inputs available before execution. Let d be the lattice
extents, θ the other schedule arguments and w the target weights.

```text
C[K,s](d, θ, w) = v[s](d, θ)ᵀ M[K,s] w
choose(d, θ, w) = C[K,strip](d, θ, w) < C[K,direct](d, θ, w)
```

Here M includes the work introduced by the schedule. Bounds and extents
can stay symbolic in v. Once a target and a pair of schedules are fixed,
cancel shared terms and compile the remaining predicate. Apply the same
variance rule to the decision as to the work. A decision fixed by the
target and a statically fixed extent can be made at compilation. A decision
that reads a schedule parameter belongs at setup or resize. Execute only
the selected entry. An eager blend of both outputs would pay for both schedules.

### A loop count can change the winner

The [existing value-bound API](../language/2026-10-20-a-bound-is-a-value.md)
uses a uniform to carry N. The [cost model](../../pixelflow-search/src/egraph/cost.rs)
uses a default estimate of 32 trips when the range is unknown. The new
schedule argument supplies N before a plan is selected.

Consider a dense, row-major traversal with positive W and H and a valid
schedule count N. Suppose the output combines Y with a sum over
`i ∈ [0,N)` of `f(X,i)`. The sum depends on X alone once i is bound.
A direct traversal repeats the sum on every row. An alternative fills
one X strip and reuses it. Let p be the predicted cost of one fold step,
b the fixed cost per sum, t the store cost per column, r the read cost
per pixel and a the fixed setup cost of the strip. Cancel the common
output combine.

```text
direct = W H (b + N p)
strip  = a + W (b + N p + t) + W H r

use_strip = W (H − 1) (b + N p) > a + W t + W H r
```

With W, H and prices fixed, the compiler can emit `A N + B > D` for
precomputed coefficients A, B and D. This needs no division, handles
H = 1, and keeps the direct schedule on ties. For example, with W = 8,
H = 3, p = 2, b = 1, t = 1, r = 3 and a = 0, the predicate reduces to
`32 N + 16 > 80`. The costs tie at N = 2 and the strip wins at N = 3.
These are illustrative prices. A learned model can change the threshold
without changing the proof that both schedules compute the same sum.

Compile both entries only when their expected benefit warrants the
extra code and compilation time. Check the input and storage contracts
before dispatch. Preserve the fold's behavior on invalid bounds and
use checked arithmetic for cost comparisons. Report an unrepresentable
score explicitly. For a bound that depends on an outer fold index,
sum the inner visit counts over that index. A product of independent
extents would overcount a triangular loop.

### Test the compiled decision

Compile both entries and the predicate once for one extent. Bind the
same program at N = 0, 2 and 3 with the example prices. Verify the
chosen entry against the two unreduced costs, record that the unchosen
producer never runs, and check that rebinding causes no saturation or
code generation. Compare the reconstructed expressions independently
of timing. Measure the dispatch overhead alongside each alternative.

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

## What runs today

[Search decision matrices](2026-12-22-search-decision-matrices.md) lists
the active policies, their units and the shape of a replayable observation.

The two matrices answer different questions. An [operation
matrix](../../pixelflow-ir/src/operations.rs) records work for a fixed DAG
with a row per spatial dependency and a column per operation. A [decision
matrix](../../pixelflow-search/src/runtime/tiles/cache_cost.rs) compares
legal implementations with a common set of measurements. Its rows are
coefficient vectors. The initial coefficients are priors. Export `COLUMNS`,
`Inputs::row()` and `DecisionMatrix::rows()` together to fit them.

| Decision | What the compiler knows | What must hold first |
| --- | --- | --- |
| Open a call or keep it opaque | Body work, literal arguments and shared projections | Supported vocabulary, closed binders, derivative order and room in the graph |
| Keep names or submit a linked residual | Program count, linked size and expected further uses | The original definitions and argument maps are available |
| Evaluate directly or prepare a plane | Last-reader savings, remaining work, duplicated producer work, read support, stores and space | An exact grid or explicit permission to reconstruct, with valid bounds and captures |
| Reuse or rebuild a plane | Bytes to compare and the price of tabulation | Compatible source, shape and identity, then full equality of data before reuse |

[Application search](../../pixelflow-search/src/runtime/tiles/applications.rs)
uses the same coefficients throughout a job. A new set of admitted
alternatives changes the saturation problem. Changing only a price for
the same frozen graph can reuse that graph. Identical projected inputs
can merge after substitution. A pulled-back count by itself does not
prove identity. [Frontier](../../pixelflow-search/src/runtime/tiles/frontier.rs)
keeps reader counts and exposes the unweighted measurements behind a
quote. The [resident index](../../pixelflow-core/src/lattice/manifold/cache/resident.rs)
can skip the inventory when the coefficient inequalities already prove
the winner. Ties and non-identical payloads have explicit handling.

### A fold has two different questions about frequency

For `sum_i sin(X*i) + cos(Y+i)`, with both terms inside the sum, the
result varies in XY. The first sine depends on X and the index. Charging
every operation at XY describes an inline implementation. Repricing
only that matrix under a schedule that shares X will miss the sine.

Both [site pricing](../../pixelflow-search/src/runtime/tiles/work.rs) and
the retained summary now use the same reduction expansion. It counts
the operations discharged by each binder, including nested multiplicities
and the combines between trips. The original axes survive in the summary.
`matrix_for(FoldSchedule::Projected, ...)` exposes that support and
`Frequencies::projected` supplies one visit per spatial projection.
This estimates arithmetic for an idealized schedule. It neither proves
that loop interchange is legal nor accounts for carrying values between
visits. Dynamic trips, branch demand, storage and register pressure can
change the decision. Keep those assumptions with any published score.

### What the calculus experiment proves

The [separation pass](../../pixelflow-search/src/math/separation.rs) is
opt-in under the provenance journal. It admits an analytic fragment,
differentiates the free expression and inserts the 3×3 mixed derivatives
and their negatives into a fresh graph. Its only rewrite is double
negation. The journal checks every application. The normal trigonometric
rules, prior saturation cache and expected answer never enter this graph.

For `sin(X+Y)`, row two is the negative of row zero for every X and Y.
In particular, for every Y the function of X satisfies the same
second-order homogeneous equation. Initial value and X derivative at
zero determine that function. Its slices therefore span at most two
dimensions. This uniqueness argument is a mathematical premise of the
certificate. The code performs no integration. The leading minor at the
origin is `[[0,1],[1,0]]`. Its nonzero determinant proves the reverse
bound and its inverse expresses either basis in the other. With
`U = [F(X,0), F_y(X,0)]` and `V = [F(0,Y), F_x(0,Y)]ᵀ`, reconstruction
gives `U A⁻¹ V = sin(X) cos(Y) + cos(X) sin(Y)`. The integer witness
and row proof are checked before the test constructs the oracle. A
vanishing minor at a single point is insufficient.

This is a real expression result. No rounded-program equivalence or
automatic production union follows. The [pipeline checks](../../pixelflow-pipeline/tests/separation.rs)
cover direct and named inputs, a nonsingular third-order minor, a
misleading anchor, a singular origin, a discontinuity and both budgets.

### Bind-time scope

[OperationSummary::symbolic](../../pixelflow-ir/src/operations.rs) retains
the selected projection and a factored matrix over all direct uniform
endpoints. For a rectangular reduction with trip count `n`, its matrix is

```text
n × (body + sum(index-dependent child matrices)) + max(n − 1, 0) × combine
```

Closed children keep their own charge. A nested body may thus contribute
`N × M` operations while its inner combiner contributes `N × max(M − 1, 0)`.
This is piecewise polynomial in the bounds. Binding reads each required
uniform identity once and uses the language's range and stride rules.
A missing or invalid count, a computed or triangular bound, or a count
overflow returns an error. Reprice the bound matrix through `Frequencies`
without reopening the expression. This interface leaves the choice of
schedule and any explicit trip estimates to its caller.

When the target is known before binding, `matrix.contract(model.costs())`
multiplies the fixed, step and combine coefficients by the operation
weight vector once. [SymbolicRows](../../pixelflow-ir/src/operations.rs)
then evaluates the same fold recurrence on four scalar rows. Each call to
`bind` resolves the uniform identities once. Apply
[Frequencies::contract](../../pixelflow-search/src/runtime/tiles/work.rs)
to those rows for each candidate traversal or extent. Neither step reads
the expression or visits operation columns. Weighted rows and scheduled
totals use checked `u128` arithmetic.

The [two-bound test](../../pixelflow-search/tests/symbolic_prices.rs)
compares evaluating `sum_i<N sum_j<M (X*i)*j` on every row with filling an
exact X strip on an 8 × 3 grid. The neutral target and decision matrix
prefer direct evaluation at (4, 3) and (3, 4). At (4, 4), direct work
costs 3,840 units and the strip costs 3,720 including eight stores,
32 retained bytes and 24 reads. These are model predictions. The test
compares scores without installing an execution policy.

[Uniform strip specialization](../../pixelflow-search/src/runtime/tiles/uniform_strip.rs)
currently accepts one X-only fold over `0..N`. The [end-to-end
test](../../pixelflow-core/tests/uniform_strip.rs) prepares the entries
explicitly, checks the residual comparison against the full scores
under varying weights, and verifies unchanged compilation counters and
that only the chosen implementation runs. Production scene guards
check exact binding bits. They do not generate a family of arbitrary
fold implementations. The extraction objective, target traversal model
and compiler search budgets remain separate concerns.

Run the checks with

```sh
cargo test -p pixelflow-ir --test operations
cargo test -p pixelflow-search --lib runtime::tiles
cargo test -p pixelflow-search --test symbolic_prices
cargo test -p pixelflow-pipeline --test separation -- --nocapture
cargo test -p pixelflow-core --test uniform_strip
```
