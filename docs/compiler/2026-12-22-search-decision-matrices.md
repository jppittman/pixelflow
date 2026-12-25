# Which expression does PixelFlow spend its budget on?

The [expression cost matrix](2026-12-22-expression-cost-is-a-matrix.md) counts
work by dependency and operation. The search policy answers a related question.
Given the legal alternatives available *here*, which one should the compiler
explore, keep or emit?

[SearchModel](../../pixelflow-search/src/egraph/decision.rs) carries the
coefficients. Each comparison has named input columns and one or more rows
of coefficients in the same order. [The shared scoring function](../../pixelflow-search/src/decision.rs)
computes a checked integer dot product. Each small matrix has its own units.
An index in a rule scan and a cycle estimate for emitted code never compete
in one global sum.

See the [module map](../MODULES.md#equivalence-and-cost) for the owners,
the [compiler path audit](../COMPILER_PATHS.md) for other paths to reconcile
and the [e-graph contract](../../pixelflow-search/src/egraph/intent.md) for
the boundary between a price and a proof.

## How to supply and inspect prices

```rust
use pixelflow_search::egraph::{Optimizer, decision::SearchModel};

let mut model = SearchModel::default();
model.extraction_mut().member.dependencies = 2;
let model = model.observe(|row| {
    let replay: u128 = row.inputs.iter().zip(row.weights)
        .map(|(&x, &w)| x * u128::from(w)).sum();
    assert_eq!(replay, row.score);
});
let optimizer = Optimizer::production().model(&model);
```

The runtime equivalent is [`optimize_runtime_with_search`](../../pixelflow-search/src/runtime.rs).
[`Saturate::with_search`](../../pixelflow-search/src/saturate_pass.rs) applies the same
exploration and extraction rows in either the template or runtime pass.
`RowSearch::with_search` uses the supplied prices for ordinary extraction
and legal products. The stock APIs use the same policies with production
coefficients. These initial weights are priors. No statistical fit or speedup
is assumed.

An observer receives `site`, `columns`, `inputs`, `weights` and `score`.
The slices live for the callback. Copy them when recording a dataset.
Several child jobs may call the observer concurrently. Class and member
indices are local to one graph. A trace reproduces individual prices.
Rerun the optimizer to measure a different policy, since changing an early
choice can change the set of later candidates. A saturation cache hit
naturally has no new sweep to observe.

### Tune by row and column

The [coefficient table](../../pixelflow-search/src/egraph/decision/coefficients.rs)
gives every matrix weight a pair of names. `observation.site.row()` is
the field path on `SearchModel`. The column is the matching name from
`observation.columns`. Tree and shared members use the same
`costs.extraction.member` and `costs.extraction.member_tie` rows. Frame and tile observations draw from
different rows even if the underlying backend charges the same amount.

```rust
use pixelflow_search::egraph::decision::SearchModel;

let stock = SearchModel::default();
let mut weights = stock.coefficients();
*weights.get_mut(&("calls.hold", "shared_factors")).expect("call row") = 150;
let trial = stock.reweighted(weights).expect("valid coefficient table");
assert_eq!(trial.calls.hold.shared_factors, 150);
assert_eq!(stock.calls.hold.shared_factors, 0);
```

A partial update works too. Unknown or duplicate keys reject the update.
The original model, including any observer and its cache settings, stays
unchanged. The table currently has 50 rows and 307 unsigned 32-bit weights.
Zero weights are exported too. Hardware operation prices, the input
priority observed for each rule, explicit limits and backend product
rates remain separately typed. The export covers the matrix coefficients
on `SearchModel`.

### Export a replayable example

[The example](../../pixelflow-search/examples/decision_rows.rs) builds a
kernel with two applications sharing one coordinate. It extracts the same
kernel three times. The second model gives the sharing-aware pass an overhead
of two units against a cost of one for stopping after the tree pass.

```sh
cargo run -p pixelflow-search --example decision_rows -- --coefficients > coefficients.tsv
cargo run -p pixelflow-search --example decision_rows > decisions.tsv
cargo run -p pixelflow-search --example decision_rows -- --sweep > sweep.tsv
```

Join `coefficients.tsv` and `decisions.tsv` on `matrix_row` and `column`.
The coefficient file contains the production defaults. The decision file lists the weights
actually used in each case. Group by `case` and `row` and sum `input * weight`.
The result equals the repeated `score` for that observation. The example
checks both the join against each case’s table and every sum before returning.

The second case should show `RunShared` and `KeepTree` with
scores 2 and 1 and no `SharedMember` observations. It reuses saturated
graphs where possible. The third case increases the price of holding
calls with a shared projection. Look for new `Expansion` rows and a new
rule sweep. Raw indices are meaningful within this run only.

In `sweep.tsv` only `calls.hold.shared_factors` varies, from 0 to 200 and back.
Each request checks the linked expression against a second run with tracing
off. `linked_expression` numbers distinct final term keys in order of first
appearance. `rule_prices` counts rule-order scores, not successful rewrites.
Cache counters cover the first run at each setting.

With the current defaults the call costs 150 to open and 20 plus the
projection weight to hold. At 130 the tie admits both expansions. A fresh
process with stock cache limits saw two initial misses and one new miss at
that threshold. The return sweep used resident graphs throughout. These are
observations on the example, with no timing or optimality claim.

A recorded score tells you what a policy predicted. To fit a replacement,
time the legal alternatives separately, keep compilation and execution
labels separate and hold out entire expressions and targets. Running the
observer itself can add work, including feature collection that a proved
shortcut normally skips.

## Exploration

[Budget selection](../../pixelflow-search/src/egraph/saturate.rs) uses the
[number of inserted classes](../results/2026-10-14-the-tier-is-the-class-count.md),
`n`. The three affine losses are `2n`, `10+n` and `60`. Taking the smallest
and keeping the earlier tier on ties recovers the boundaries at 10 and 50.

| Policy on `model.exploration` | Observation and decision | Stock outcome |
|---|---|---|
| `blitz`, `rapid`, `classical` | Intercept and `n` determine tier loss and proposed growth | 20, 50 or 100 rounds. Class allowances of 500, 2,000 or `8n` with a 5,000 floor |
| `applications` | Intercept, `n` and bounded class allowance | 40 applications per allowed class |
| `factor_guard` and `keep_chain` | Conditional count, later mask classes and shared work outside all guards and the fallback | Offer a combined guard if at least one operation could move behind it |
| `expansion` | Distinct body nodes, calls, folds and operand edges | Offer smaller reachable bodies first, then source order |
| `rule` and `priorities` | Rule ID prior, vocabulary position, root restrictions and indexed shapes | Registration order until priorities differ |
| `class` | Canonical ID, member count, edges and availability of literals | Ascending class ID |
| `scan` | Position, arity, distinct inputs and literal status | Existing class member order |
| `guided` | Number of strictly higher guide scores, matches, rule prior and members | Highest finite guide score first, then enumeration order |

[Guard discovery](../../pixelflow-search/src/runtime/alternatives.rs) considers
one maximal chain up to 32 arms. A later mask containing an opaque call,
a reduction, a raw gather or a derivative cannot be speculated. The policy
can decline to add an eligible equality. The price of a surviving guard
and the demand on its arms are separate extraction decisions.

[Expansion admission](../../pixelflow-search/src/egraph/insert.rs) still
charges only newly reached nodes against the actual remaining allowance.
A discarded parent cannot admit a disconnected child. The
[deterministic sweep](../../pixelflow-search/src/egraph/graph/runner.rs)
retains root-shape checks, dirty tracking, exact growth checks and the
application cap. A zero row proves that all its candidates tie. The
sweep can then stream the existing order directly. It makes that choice
independently for classes and members, so ranking one leaves the other
free to stream. Scored rows reuse scratch buffers and break ties in source
order. An observer requests every score, including known ties.

An explicit [guide](../../pixelflow-search/src/egraph/guided.rs) supplies
a separate candidate stream after [deduplication](2026-09-01-guide-candidate-context.md).
The ordinal `ahead` preserves the ordering of finite scores, including
negative values and ties. A non-default deterministic scan policy together
with a guide is an error. The rule-priority table is available to both.
The hard minted-ID and preset ceilings remain in force. Wall time remains
an assertion. It cannot decide which expression is emitted.

## Extraction

[The two passes](../../pixelflow-search/src/egraph/extract.rs) share pricing
and settlement. One charges each child at each use. The other tracks the
union of reached work. [The extraction gap](../results/2026-09-02-extraction-gap.md)
explains why these can disagree. Both selected expressions are priced again
using the same demand, sharing, lattice and op prices before comparison.

| Policy on `model.costs.extraction` | What it compares | Stock outcome |
|---|---|---|
| `node` | Op work times evaluation count, split into constant, X, Y, XY and other dependencies, plus operand uses and call counts | Sum the disjoint work buckets |
| `trips` | Full-width prior, which endpoints are known, and a literal upper endpoint | Use the prior of 32 or the configured fallback for dynamic ranges |
| `guard` | Mean arm cost rounded up, plus the incremental cost of executing both | One arm on average when demand is unknown |
| `member` | Pass work, local work, distinct dependencies, evaluation count and critical path | Lowest estimated work |
| `member_tie` | The same five inputs, compared only at equal primary scores | Shortest critical path |
| `run_shared` and `keep_tree` | Fixed overhead, live classes, selected nodes and repeated work | Attempt the sharing-aware pass. Ties run it |
| `choice` | Settled DAG work, settled tree work and distinct selected nodes | Least DAG work, with tree winning ties |
| `refine_round` and `keep_witness` | Reachable classes, completed rounds and swaps accepted last round | Continue external refinement until no strict improvements remain or ten rounds finish |
| `refine_limit` and `refine` | Class size and edges determine inspection allowance. Member features order that prefix | Inspect the first four members under an explicit external reranker |

Operation prices come from [`CostModel`](../../pixelflow-search/src/egraph/cost.rs).
An unknown fold may use its configured trip estimate. An exact trip count
and a proven branch demand remain facts. X dependence alone does not imply a
table exists. The ordinary row traversal evaluates X-dependent work inside
each row. A schedule with an X table has its own frequencies and costs.

A member rank chooses a witness. Parents pay the witness's physical work.
For example, `x+x` has one distinct dependency and `x*2` has two. With
operation prices 3 and 2 and a dependency coefficient of 2, the ranks
are 5 and 6. The parent of the winning addition pays 3. Propagating 5
would charge a search preference again at every ancestor.

The default pair of scores is `[work, critical_path]`. At four units per
addition on a point lattice, `((a+b)+c)+d` scores `[12, 12]` and
`(a+b)+(c+d)` scores `[12, 8]`. The balanced expression wins. Change
`("costs.extraction.member_tie", "critical_path")` to zero and both
score `[12, 0]`. Production keeps the first available candidate. The
measured path remains available to its parent even at zero weight.
These rows only compare expressions already admitted to the class.

The extractor compares primary scores first. This preserves the cost
ordering at every scale without needing a large multiplier. Unobserved
default rows simply select two input columns. With an observer attached,
both passes report both complete rows for each priced member.

[Local fixed-point refinement](../../pixelflow-search/src/egraph/extract/fixed_point.rs)
requires a strictly better pair in one class and no worse pair in its
affected readers. For ordinary operations, a child's work and path give
lower bounds on its parent's work and path. The same two rows price these
bounds with zeroes for the other inputs. Guards and folds can discount
operands and skip that pruning step. Every accepted witness remains acyclic. External swap
refinement requires strict improvement by the supplied objective and
retains its pass limit. The reach-set memory ceiling also remains hard.
`TreeOnly` with absent shared-pass statistics means the policy skipped
the pass. Present statistics distinguish a memory stop.

## Calls and physical storage

[Application search](../../pixelflow-search/src/runtime/tiles/applications.rs)
keeps discovery separate from the choice of a representative. The
[call matrix](../../pixelflow-search/src/runtime/tiles/cache_cost.rs)
prices the option of exposing a closed definition to saturation. An offered
expansion still needs room in the graph. An exposed definition still has
a reference alternative during extraction. Every surviving reference is
linked before emission. This is an optimization boundary, and no new native
calling convention is implied.

| Decision | Inputs and constraints |
|---|---|
| Offer a call or hold it | Body work, literal arguments, shared projections, nested calls and named coordinates. The last two can cancel body cost under the stock weights. The vocabulary, derivative order, binder scope and graph limits remain mandatory. |
| Direct evaluation, tabulation or reuse | Pay for work removed at its last user, remaining consumer work, duplicated producer work, reads, space and setup. Pay shared setup once. Physical reuse requires matching captures, including exact float bits. |
| Restore references or leave the residual linked | Weigh linked size against compiler setup and subsequent uses. Restore only definitions whose captured bindings and arguments still apply. |

[Repeated-frame extraction](../../pixelflow-search/src/runtime/temporal.rs)
uses `model.temporal.repeat`. Work depending on two or more bindings
initially costs eight visits. Fixed and single-binding work each cost one.
The binding and cut priority rows visit higher potential savings first.
Both use the supplied hardware costs. The old binding ranking used the
operation's generic cost. The budget starts at three **eligible** keys.
Missing defaults and ambiguous slots no longer use places in that budget.
The final [frontier](../../pixelflow-search/src/runtime/tiles/frontier.rs)
comparison prices the residual and the tables together.

For inferred grids, `activity` estimates the number of active frames from
the horizon and the estimate obtained by halving it per distinct uniform
guard. Its coefficients are in units of 1/1024. Clamp to the requested
horizon. A positive estimate goes to `offer` and `skip`. The stock policy
requires more than one active frame. The [materializer](../../pixelflow-core/src/lattice/materialize.rs)
passes the same model on to the [resident index](../../pixelflow-core/src/lattice/manifold/cache/resident.rs).
The index can avoid a count traversal when the coefficients prove a strict
win. No coefficient permits a filtered read without a sampling contract.

## Schedules on a fixed lattice

[Tile search](../../pixelflow-search/src/runtime/tiles.rs) prices the live
program once, including multiplicities of reachable nested reductions.
[Metal](../../pixelflow-codegen/src/metal/mod.rs) and the
[terminal experiment](../../core-term/src/terminal_app/tile_bench.rs)
read this same operation inventory. The backend can decline a traversal.
The frame and each executable tile compete under `model.traversal` on
backend work, invocation count, index arguments and a fixed term. A tie
keeps the frame.

[Row search](../../pixelflow-search/src/runtime.rs) asks `model.columns`
whether to enter the product rule set. When the backend offers products
and a lone closed reduction has literal bounds, the stock policy chooses
search. The two rows see horizontal and vertical extent, lanes, trip count
and whether ordinary rows are already in hand. A tie uses ordinary rows.
The selected vocabulary partitions the cache. At the e-graph level,
`costs.extraction.product` compares
[legal vector groupings](../../pixelflow-search/src/egraph/traversal.rs)
using work, startup, groups and vector width.

[Ordered product reductions](../../pixelflow-search/src/egraph/quotient/pricing.rs)
have their own target description. They use the same named-feature and
checked dot-product code. `ProductBackend::ADMISSION` compares discovery
with skipping it on a first pull. Stock prices intersect at 8,192 columns.
`Rates::matrix()` provides the direct, partition and periodic-action rows
with 64-bit coefficients. Each `Quote` retains the exact inputs and weights
for replay before the product extractor bounds the cost. `Family::at_matrix`
can compare new coefficients on an existing graph. The target owns these
rows separately from `SearchModel`. They are available from `rows()` and
the quote API, outside the `SearchModel::observe` stream.

## Register allocation

[The allocator](../../pixelflow-codegen/src/emit/regalloc/local.rs) measures
and `model.allocation` prices, through the `Prices` trait that keeps the emitter
free of the optimizer. [Each tier's vector](../../pixelflow-codegen/src/isa/intent.md)
seeds `allocation.carry` through `SearchModel::from_cost_model`. Other rows
start from a shared prior. The [emitter adapter](../../pixelflow-codegen/src/prices.rs)
reads the resulting model, including any later coefficient overrides.

| Policy on `model.allocation` | Observation and decision | Stock outcome |
|---|---|---|
| `carry` | Reloads, pool reads, recomputed idioms and latch stores a carry saves, each times its loop's trips | Most saved first. A stack access weighs 2 (3 on AVX-512) against a pool read's 1. An idiom is never carried |
| `vector_reserve`, `general_reserve` | An intercept and the interleaved vectors. Registers a body keeps | 7 vector registers per batch, 5 general |
| `evict` | Whether the slot already holds the value or a store is due, and how near the next read is | Cheapest store first |
| `evict_tie` | The same three inputs, compared only at equal primary scores | Farthest next read |

[The inventory](2026-12-23-where-the-heuristics-live.md) lists the heuristics
that are not rows yet.

## Cache validity and tests

[The optimizer](../../pixelflow-search/src/egraph/optimizer.rs) keys a
saturation by the ordered rule vocabulary, budget and exploration policy.
The runtime additionally keys the actual inserted alternatives and
bindings. Repricing extraction alone reuses the frozen graph. A price
change that alters which calls were admitted changes the insertion key.
Masked and guided runs stay outside this cache.

[Witness replay](../../pixelflow-search/src/egraph/witness.rs) uses the
production driver with a recorder. It reports physical work and the
ordered pair of scores through `CandidateTable::key_of`. A tie requires
agreement on both scores. A skipped pass creates no
phantom losing term. Analytic proof procedures, equivalence checks,
external scoring functions and offline exact solvers keep their own
mathematical contracts.

[Regression tests](../../pixelflow-search/src/egraph/decision/tests.rs)
exercise stock thresholds, order changes under a one-application cap,
replayed observations, cache identity, variance, demand and the distinction
between ranking and propagated cost. Run `cargo test -p pixelflow-search
--all-features` for the complete search suite.
