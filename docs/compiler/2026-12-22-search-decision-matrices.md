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

## Two ways to control traversal

For a parameter search, keep the labels with each trial. The vector returned
by `parameters()` follows the sorted `(row, column)` keys of `coefficients()`.
The installer checks the exact width and returns a new model. Keep hard
limits and hardware prices fixed when testing a scheduling change in isolation.

```rust
use pixelflow_search::egraph::decision::SearchModel;

let base = SearchModel::default();
let labels = base.coefficients();
let mut trial = base.parameters();
let i = labels.keys().position(|&k| k == ("exploration.rule", "position")).unwrap();
trial[i] = 2;
let model = base.with_parameters(&trial).expect("complete parameter vector");
assert_eq!(model.exploration.rule.position, 2);
```

For a learned traversal, supply a function from a batch of alternatives to
a vector of priorities. This example reverses rule order and keeps the
linear scores for every other decision. A predictor can use all the rows
together, including their site tags, without holding a graph handle.

```rust
use pixelflow_search::{Saturate, egraph::decision::{SearchModel, Site}};

let model = SearchModel::default().with_scheduler(|batch| {
    if matches!(batch[0].site, Site::Rule(_)) {
        return (0..batch.len() as u128).rev().collect();
    }
    batch.iter().map(|row| row.score).collect()
});
let pass = Saturate::macro_tier().with_search(&model);
```

Each call has `N > 0` alternatives and one column layout of width `D`.
The slices `row.inputs` and `row.weights` form two aligned `N × D` matrices.
The checked row dot products are `row.score`. Return exactly `N` unsigned
integer priorities in input order. A different length panics at the site.
Lower values run first except for `Binding` and `Cut`, which maximize savings.
Each comparison retains its own deterministic tie rule. An input row follows
`row.columns` in declaration order, which can differ from the sorted parameter
order. Use names to join them. Typed vectors support `from_row`, `row` and
`inputs.project([weights_a, weights_b])`.

The scheduler controls tier selection, guard and call admission, expansion
order, rewrite scans, guided ordering, worklists, shared-pass admission,
plane offers, temporal bindings, cuts, column search, product width and frame
or tile choice. It also compares the two legal placements of a repeatable
allocator definition. The rewrite-binding and optional fold-peel rows keep their linear
prices. It receives neither mutable graph access nor a final expression to
rerank. Budgets and expression prices retain their units and use the linear
rows. Legality, dependencies, exact demand and hard limits constrain the search.

### A bounded Boolean traversal control

[GF(2) traversal](../../pixelflow-search/examples/gf2_traversal.rs) spends one
application on FMA fusion or reciprocal square root. It fits a four-bit
classifier to four FMA examples by enumerating 16 predictors. Its inputs
are whether the original producer has multiple uses and whether the fused
opcode costs two units. It tests transfer to 16 synthetic combinations and
recounts the selected DAG. This control predicts extraction cost. It uses
neither downstream hardware timings nor the allocator training path.

```sh
cargo test --locked -p pixelflow-search --example gf2_traversal -- --nocapture
```

## How to supply and inspect prices

```rust
use pixelflow_search::{Saturate, egraph::decision::SearchModel};
use pixelflow_ir::LatticeShape;

let mut model = SearchModel::default();
model.extraction_mut().member.dependencies = 2;
let model = model.observe(|row| {
    let replay: u128 = row.inputs.iter().zip(row.weights)
        .map(|(&x, &w)| x * u128::from(w)).sum();
    assert_eq!(replay, row.score);
});
let optimizer = Saturate::runtime(LatticeShape::new([64, 64])).with_search(&model);
```

The runtime equivalent is [`optimize_runtime_with_search`](../../pixelflow-search/src/runtime.rs).
[`Saturate::with_search`](../../pixelflow-search/src/saturate_pass.rs) applies the same
exploration and extraction rows in either the template or runtime pass.
`RowSearch::with_search` uses the supplied prices for ordinary extraction
and legal products. The stock APIs use the same policies with production
coefficients. These initial weights are priors. No statistical fit or speedup
is assumed.

An observer receives `site`, `columns`, `inputs`, `weights`, `score` and
`priority`. Scheduled rows report `Some(priority)` after evaluation.
Arithmetic rows and the rows passed into the scheduler have `None`.
The slices live for the callback. Copy them when recording a dataset.
Several child jobs may call either callback concurrently. Class and member
indices are local to one graph. A trace reproduces individual prices.
Rerun the optimizer to measure a different policy, since changing an early
choice can change the set of later candidates. Fixed coefficients can reuse cached
graphs. A scheduler can change between calls, so installing one bypasses the
saturation cache even for a replay.

### Tune by row and column

The [coefficient table](../../pixelflow-search/src/egraph/decision/coefficients.rs)
gives every matrix weight a pair of names. `observation.site.row()` is
the field path on `SearchModel`. The column is the matching name from
`observation.columns`. Tree and shared members use the same
`costs.extraction.member` and `costs.extraction.member_tie` rows. Frame and tile observations draw from
different rows even if the underlying backend charges the same amount.

A row's registry group records the first checkpoint revision that contains it.
The optional `[budget]` tag keeps the row fixed in matched training. The
[training guide](../../pixelflow-pipeline/examples/joint/guide.md#register-a-decision-once)
describes the schema export, older checkpoints and coverage checks.

Revision 3 adds `costs.extraction.routing`. The [mixed-width row planner](../../pixelflow-codegen/src/program/half.rs)
counts gather, transpose, extend, split, interleave and broadcast work at
the proposed schedule's frequencies. Loop-invariant constants pay once.
[Earlier checkpoints](../../pixelflow-codegen/src/dag_attention.rs) leave this row
at its supplied prior. This row prices a [legal layout](../language/2026-12-22-the-program-states-its-requirement.md#8-when-the-target-chooses).
Its weights cannot authorize a wider error bound.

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
unchanged. The table exports unsigned 32-bit weights, including zeroes.
Hardware operation prices, the input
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
| `blitz`, `rapid`, `classical` | Intercept and `n` determine loss, growth, floor and sweep count | 20, 50 or 100 rounds. Class allowances of 500, 2,000 or `8n` with a 5,000 floor |
| `applications` | Intercept, `n` and bounded class allowance | 40 applications per allowed class |
| `rebuild` | Intercept, unions committed by the rule, current worklist length and allocated classes | Process up to 256 worklist items after each productive scan |
| `factor_guard` and `keep_chain` | Conditional count, later mask classes and shared work outside all guards and the fallback | Offer a combined guard if at least one operation could move behind it |
| `peel.offer` and `peel.skip` | Fixed cost, exact trips and stride of a known range that admits halving | Skip an additional back peel on ties |
| `expansion` | Deferred opening, distinct body nodes, calls, folds and operand edges | Minimize nodes plus deferral, then keep source order |
| `rule` and `priorities` | Rule prior, vocabulary position, root restrictions, mutations since last scan, class count, room and applications | Registration order until priorities differ |
| `class` | Canonical ID, member count, edges and availability of literals | Ascending class ID |
| `scan` | Position, arity, distinct inputs and literal status | Existing class member order |
| `binding` | Positions of operand members, port permutation and fresh producers at one matched root | First legal binding in stable order |
| `guided` | Number of strictly higher guide scores, matches, rule prior and members | Highest finite guide score first, then enumeration order |

The [deterministic sweep](../../pixelflow-search/src/egraph/graph/runner.rs)
observes `PartialRebuild(rule)` after each productive rule. Its score
counts items the runner may pop. The worklist can empty early or grow
during that work. A zero score defers all maintenance to the full rebuild
that ends each productive sweep, including a truncated sweep. Changing
this row changes the saturation key because later rules see the resulting
graph.

[Guard discovery](../../pixelflow-search/src/runtime/alternatives.rs) considers
one maximal chain up to 32 arms. A later mask containing an opaque call,
a reduction, a raw gather or a derivative cannot be speculated. The policy
can decline to add an eligible equality. The price of a surviving guard
and the demand on its arms are separate extraction decisions.

[Peel admission](../../pixelflow-search/src/egraph/decision/peel.rs) controls
whether a splittable range can also offer a peel of its last term.
The default zero rows leave such ranges to halving. Setting
`exploration.peel.skip.fixed` to one offers both decompositions. Their
ordinary scheduling and application budgets still apply. The
[reversal test](../../pixelflow-search/src/egraph/decision/tests.rs) puts
peeling first with one application available. Both guided and deterministic
runs switch from four pairs to seven terms followed by the last term.
This extra path can spend a linear number of applications on one fold.
The rule still requires a valid substitution. Unknown ranges and empty
ranges never peel, and odd lengths keep their epilogue.

[Expansion admission](../../pixelflow-search/src/egraph/insert.rs) still
charges only newly reached nodes against the actual remaining allowance.
A discarded parent cannot admit a disconnected child. The
[deterministic sweep](../../pixelflow-search/src/egraph/graph/runner.rs)
retains root-shape checks, dirty tracking, exact growth checks and the
application cap. Each round ranks the rules, each rule ranks its dirty
classes, and each class ranks its eligible members. Equal priorities preserve
input order. With no callbacks, a zero class or member row lets the scan
stream a prefix. Rules ordered solely by prior stay in registration order
when no priors are supplied. Both callbacks receive every scheduled row,
including ties, when installed.

An explicit [guide](../../pixelflow-search/src/egraph/guided.rs) supplies
a separate candidate stream after [deduplication](2026-09-01-guide-candidate-context.md).
The ordinal `ahead` preserves the ordering of finite scores, including
negative values and ties. A non-default deterministic scan policy together
with a guide is an error. The rule-priority table is available to both.
The hard minted-ID and preset ceilings remain in force. Wall time remains
an assertion. It cannot decide which expression is emitted.

### Scheduling legal bindings

`exploration.scan` ranks root members. Each member may still admit multiple
substitutions for one rule. The rule enumerates legal bindings lazily.
The [binding row](../../pixelflow-search/src/egraph/decision.rs) picks a
minimum before the [runner](../../pixelflow-search/src/egraph/graph/runner.rs)
checks the usual budgets. A guide still orders the groups of targets.
Its application preview and the commit re-evaluate the same binding policy
on the graph as it stands at each point.

For example, `a*b + a*b*c` can expose both `b*(a+a*c)` and `a*(b+b*c)`.
If the right class contains `b*(a*c)` before `a*(b*c)`, the first choice
uses a left port swap and the second uses the next right member.
The following prices give the alternatives scores 3 and 1.

```rust
use pixelflow_search::egraph::decision::SearchModel;
let tuned = SearchModel::default().reweighted([
    (("exploration.binding", "swap_left"), 3),
    (("exploration.binding", "right_member"), 1),
]).expect("registered binding coefficients");
```

`left_member` and `right_member` are zero-based class member positions.
For [factoring](2026-12-23-factoring-as-a-port-projection.md) the port
coordinates are `ordered`, `swap_right`, `swap_left` and `swap_both`.
`swap_root` covers a whole-operand interchange such as using the right
product in a fused multiply-add. `minted` counts new producers in an
exact hash-consing preview on this snapshot. It can be zero for an
already-present operation. Its value measures graph growth. Execution
savings and credit for enabling later moves require additional evidence.

`from_end` counts the remaining legal bindings. A nonzero weight on that
column needs the complete stream. The nine coefficients default to zero. Stable ties preserve the first
legal binding. With tracing off, a zero score proves no later binding can
win and the stream stops. With tracing on, each legal binding emits a
`RewriteBinding` observation with rule ID, group, node tag and local
ordinal. The weights are part of the saturation cache key. Repricing an
already frozen graph cannot recover a binding search never admitted.

The consumers include factoring, association, distribution, FMA fusion,
guarded inverse and parity laws, angle identities, power laws and
exponential and logarithmic homomorphisms. The
[one-application tests](../../pixelflow-search/src/egraph/decision/tests.rs)
verify committed edits, preview agreement, cache identity and reuse.
The [inventory](2026-12-23-where-the-heuristics-live.md) records gaps.

### Measured decision credit

The [runner](../../pixelflow-search/src/egraph/graph/runner.rs) can retain
the ordered support, node tag, chosen ordinal and weights with each
committed application. This requires the training journal and explicit
`record_binding_choices()`. Preview and masked actions receive no record.
Check `changed()` before counting a commit as an edit. An observation
alone cannot identify a winner. Ordinary compiles have no training journal.

The [control](../../pixelflow-pipeline/examples/terminal_credit.rs) forces
a legal binding for just one match, restores the continuation policy,
then extracts once after all decisions. For two decisions sharing a row,
the four paths have terminal measured times T00, T01, T10 and T11.
At tied scores and probabilities proportional to exp(−score), write
D for the input row of choice 1 minus choice 0 at the first decision.
D0 and D1 are the same difference after each possible prefix. The
[integer calculation](../../pixelflow-pipeline/src/decision_credit.rs)
uses fixed timing ticks.

```text
8 ∇ E[T] = (T00 + T01 − T10 − T11) D
         + (T00 − T01) D0 + (T10 − T11) D1
```

The first term assigns credit for downstream effects. The other two
account for use of the same weights at the next decision. A numerical
test checks the derivative of this expected cost. Execution times are
observations. GF(2) wiring establishes structural matches separately.
The deterministic compiler takes a minimum over discrete legal actions.

```sh
cargo run --locked -p pixelflow-pipeline --example terminal_credit -- --held-out
```

The first 48 interleaved rounds fit a sign update and the next 48 measure
the same kernels again. These windows test repeatability. The optional
12-shader run tests transfer at 64×64 with the full runtime rules. It
uses the updated binding row unchanged and checks the selected terms
against unobserved compilation. Capture adds overhead. The experiment
does not establish an equal-wall-time win, assign credit across all
decision heads, or train a general sequential policy.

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
| `ready` | Ready classes in this component, with current work, path, alternatives, dependencies and queue position | Ties compare member scores then class ID |
| `component` | Classes eligible for local refinement, using the same columns | Settlement order |
| `revisit` | Classes with alternatives reachable from the shared root, using the same columns | Reverse discovery order |
| `component_visit` and `root_visit` | Original position, remaining positions, member count, current work and critical path | Visit classes in dependency order within a component and reverse breadth-first order in the shared root projection |
| `component_alternative` and `root_alternative` | Original position, remaining positions, operand ports and distinct child classes | Try members in insertion order |

Operation prices come from [`CostModel`](../../pixelflow-search/src/egraph/cost.rs).
An unknown fold may use its configured trip estimate. An exact trip count
and a proven branch demand remain facts. X dependence alone does not imply a
table exists. The ordinary row traversal evaluates X-dependent work inside
each row. A schedule with an X table has its own frequencies and costs.

For a nonempty fold, DAG pricing multiplies work by the trip count only
when the chosen form depends on that binder. Other members remain
available to readers outside the loop. Nested scopes discharge their own
binder before this check. A zero-trip body contributes no work. The tree
estimate still repeats the body. [Shared extraction and replay](../../pixelflow-search/src/egraph/extract.rs)
use the same binder partition. The price of one operation and the number
of times it runs have different origins.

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
ordering at every scale without needing a large multiplier. Both passes
use the same pair of rows for each priced member. The scheduler gets the
whole current ready set after each change. A retry batch can change the order
of proposed edits. The shared pass accepts an edit only when the whole root
improves, accounting for newly reached work and last uses.

With no callbacks, a zero ready row leaves the member key and class ID
as the only comparisons. A heap maintains this order and discards superseded
quotes. Stock member weights read work and critical path directly. Stock
retry rows select forward or reverse order when visit priorities all tie.

[Local fixed-point refinement](../../pixelflow-search/src/egraph/extract/fixed_point.rs)
requires a strictly better pair in one class and no worse pair in its
affected readers. For ordinary operations, a child's work and path give
lower bounds on its parent's work and path. The same two rows price these
bounds with zeroes for the other inputs. Guards and folds can discount
operands and skip that pruning step. Every accepted witness remains acyclic.
The reach-set memory ceiling also remains hard.

[Visit order](../../pixelflow-search/src/egraph/decision/visit.rs) matters because
a component restarts after its first improvement. The shared pass tries all
alternatives in a class, then restarts after the first improved class.
The class rows `component_visit` and `root_visit` take precedence. For ties,
`component` and `revisit` rank classes in settlement and root discovery
order respectively, with stable ties. The root visit positions count from
the end of this projection. The two alternative rows order members within
a class. These observations describe positions in
the scan before pruning, cycle checks and repricing. They do not imply acceptance.

For example, a product uses both `sin(x)` and `sin(-x)`. Either can be
replaced by the negation of the other. Under [the test prices](../../pixelflow-search/src/egraph/decision/tests.rs)
the default sweep keeps `sin(x)` and spends 22 units. Giving
`costs.extraction.root_visit.remaining` a weight of one reverses the scan.
Now `sin(-x)` survives at a total cost of 23. Neither outcome can use both
substitutions, which would create a cycle.

`TreeOnly` with absent shared-pass statistics means the policy skipped
the pass. Present statistics distinguish a memory stop.

## Calls and physical storage

[Application search](../../pixelflow-search/src/runtime/tiles/applications.rs)
keeps discovery separate from the choice of a representative. The
[call matrix](../../pixelflow-search/src/runtime/tiles/cache_cost.rs)
prices the option of exposing a closed definition to saturation. An offered
expansion still needs room in the graph. An exposed definition still has
a reference alternative during extraction. The [native boundary](../COMPILER_PATHS.md#what-competes-at-a-native-boundary)
preserves selected closed calls on NEON. Other paths link survivors.

A [mixed primal and derivative](../../pixelflow-core/src/lattice/materialize.rs)
shows why both demand and price matter. The derivative still needs eleven
of twelve nested sines. The last sine alone costs less than a filtered
read. Repricing only `calls.materialize.read` to zero selects one plane
for the primal while retaining setup cost. The derivative by itself
permits no such substitution.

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

`HalveFold`, `PeelFold` and `PairFolds` change the expression or its
traversal inside the graph. A price can offer an additional peel where
halving is legal. The ordinary rule order and application limit still
affect which proposal commits. The backend also has two independent
choices after legality and exact coverage checks.

- [Column interleaving](../../pixelflow-search/src/egraph/decision/interleave.rs)
  prices one, two or four independent vectors per iteration where supported.
- [Metal run height](../../pixelflow-search/src/egraph/decision/runs.rs)
  compares legal runs using samples per thread, thread count and work.
  Dispatch must use the height chosen for that program.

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
| `opmask_reserve` | Available mask bank, intercept and batch count | Reserve all available masks |
| `evict` | Stored, unstored, recomputable, pool-backed and next-read proximity | Cheapest store first |
| `evict_tie` | The same inputs, compared only at equal primary scores | Farthest next read |
| `carry_scope`, `carry_tie`, `evict_order` | Competing loop scopes and final ties | Outermost scope first, then original order |
| `read_order`, `flush_order`, `move_order`, `parameter_order`, `home_order`, `narrow_order`, `store_order` | Ordering of legal reads, stores, moves, bindings and spill points | Preserve stable scan order |
| `reuse`, `register` | Home, dying read, free lease, copy, bank and physical number | Prefer a home, then the lowest number |
| `retie` | Copy, encoding change, carried update and port | Prefer a reusable input or avoid a copy |
| `narrow_slot`, `vector_slot` | Free addresses, previous interval end and gap | Lowest narrow offset, closest completed vector interval |
| `rematerialize`, `materialize` | Constant, pool read, idiom, dependency and read count | Ties defer the definition to its uses |

The [allocator contract](../../pixelflow-codegen/src/emit/regalloc/intent.md)
keeps interference, register classes, valid destructive encodings, frame limits
and ABI constraints in the backend. The liveness scan counts pinned inputs, dependent recomputations, writes,
branch arguments and any extra address register required by the target.
The largest per-instruction demand sets a conservative floor in each bank.
A price can reserve additional registers. Flags cannot cross a block boundary.
An infeasible carry plan returns a compilation error.
The [platform vector](../../pixelflow-ir/src/cost.rs) appends four carry prices.
Import old arrays with `target.cost_vector().with_legacy_array(old)` so the
target supplies the missing prices.

### Measuring allocator decisions

```sh
cargo run --locked -p pixelflow-pipeline --example allocation_credit -- allocation.vector_reserve.fixed 32
cargo run --locked -p pixelflow-pipeline --example definition_credit -- 671
```

[Allocation credit](../../pixelflow-pipeline/examples/allocation_credit.rs)
changes one named coefficient wherever it is used. Its comparison covers
all affected choices together. A score observation alone establishes
neither a committed winner nor that winner's individual time effect.

[Definition credit](../../pixelflow-pipeline/examples/definition_credit.rs)
uses a two-action scheduler batch for one legal definition at a time.
It checks the full list of placement decisions against the reference,
allows subsequent allocation to respond and measures both finished images.
The target is median execution time per output, including loop and store
work. Identical images with identical arguments provide no training evidence.
Each of 15 synthetic pressure cases contributes up to four evenly spaced
sites. The two score rows share an input x. At a tie, the derivative of
expected time with respect to the deferred row is
`(T_eager − T_deferred) x / 4`. The eager row receives its negative.
This is a real-valued binary policy derivative evaluated in integer timing
ticks. One projected step from zero gives two nonnegative weight vectors.
The compiler uses the discrete minimum throughout evaluation.

Twelve other shaders use production extraction at 64×64 once each. Replay
stock, fitted and always-eager weights on each selected expression without
the callback. The [harness](../../pixelflow-pipeline/src/jit_bench/lattice.rs)
checks observed and unobserved code bytes and traffic before timing the
unobserved build. Each comparison interleaves 48 rounds. Rerun with
different shuffle seeds to see whether the fitted decisions transfer.

[Emission counters](../../pixelflow-codegen/src/emit/traffic.rs) keep peak
physical leases per file, selected loop carries and static instructions by
scope. Frame slots include block parameters. Stack reads and writes also
include loop reconciliation. Constant pool reads are a subset of all
rematerializations. Multiplying by known trips gives a loop-weighted count.
A runtime branch may skip some instructions. Estimated trips leave that
count unknown. These are diagnostics. The fit uses measured time alone.

[The inventory](2026-12-23-where-the-heuristics-live.md) lists the heuristics
that are not rows yet.

## Cache validity and tests

[The optimizer](../../pixelflow-search/src/egraph/optimizer.rs) keys a
saturation by the ordered rule vocabulary, budget and exploration policy.
The runtime additionally keys the actual inserted alternatives and
bindings. Repricing extraction alone reuses the frozen graph. A price
change that alters which calls were admitted changes the insertion key.
Masked runs, guided runs and scheduler callbacks stay outside this cache.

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
