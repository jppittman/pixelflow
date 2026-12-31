# Which compiler paths should converge?

**Source audit, 2026-12-22.** Use the [module map](MODULES.md) to find owners, [Denotation](DENOTATION.md) to check obligations and [the matrix design](compiler/2026-12-22-expression-cost-is-a-matrix.md#what-runs-today) for the implemented pricing interfaces. [Search decisions](compiler/2026-12-22-search-decision-matrices.md) documents the current matrices. The audit distinguishes implemented choices from proposals. It makes no performance claim.

The [declaration matcher](compiler/2026-12-23-rewrite-declarations-as-matrices.md#dispatch-after-the-extractor-refactor)
supplies the default actions for all paired declarations, including [guarded powers and residuals](../pixelflow-search/src/math/laws.rs). Its [12-shader control](../pixelflow-pipeline/examples/integration_replay.rs)
compares the live optimizer, benchmark baseline and explicit exploration
through native emission. The same frozen graphs can be repriced separately
to test extraction without changing which rewrites were reachable.

[Joint timing credit](../pixelflow-pipeline/examples/joint/intent.md) follows a
row intervention through the remaining compiler stages. Its
[held-out comparison](results/2026-12-24-joint-timing.md) separates search
limits, expression selection, guard scheduling and register allocation.
The [whole-corpus comparison](compiler/2026-12-26-corpus-objective.md)
connects local proposals, pure query reuse, archive identity, measured
execution and checkpoint publication in both CPU platform fits.

The [direct attention study](../pixelflow-pipeline/examples/joint/guide.md#train-direct-probes-for-the-decision-registry)
uses [ordered subgraphs](../pixelflow-codegen/src/dag_attention/local.rs)
available at each decision. It holds budget rows fixed. Count a changed
price, a changed executable and an execution gain separately. An observed
row can change its price without changing the program.

[Bound rewrite paths](compiler/2026-12-26-bound-rewrite-paths.md) connect
ordered matches to later applicability tests, measured continuations and
shared extraction. The frontier refresh budget controls when newly
reachable actions can compete.

## Defaults and deployment

[CPU bake](../pixelflow-core/src/lattice/backend/cpu.rs) on a nonempty field
is compile followed by collapse. The [compiled schedule](../pixelflow-core/src/lattice/manifold/schedule.rs)
owns product selection and asks the same frame extractor for fold tables.
[Origin and binding rules](compiler/2026-12-28-axis-support.md#compilation-and-collapse)
determine when those tables are valid.

The [application rule](../BAZEL.md#native-and-web-applications) gives native
and web builds the same list of [linked programs](compiler/2026-12-24-linked-cpu-scenes.md).
The [exporter](../pixelflow-graphics/src/render/contract/archive/export.rs)
packs the color once for the target. A fixed plan uses that kernel directly.
For an adaptive plan, [viewport projection](../pixelflow-graphics/src/render/contract/archive/resize.rs)
substitutes the coordinates once and appends the camera parameters in order.
The raster compiler and [surface compiler](../pixelflow-graphics/src/render/contract/archive/surface/intent.md)
receive the same projected kernel and ordered inputs. Fixed and adaptive
scenes share [one linker](../pixelflow-codegen/src/linker/resident/mod.rs).
SIMD and WebGPU reference one immutable capture dictionary.

[Binding](../pixelflow-graphics/src/render/contract.rs) selects a variant
and snapshots the frame inputs. A linked browser surface can present those
inputs directly. A memory target or a missing device uses the same raster
binder as native playback. The first CPU binding supplies storage for the
[table producers](../pixelflow-core/src/lattice/materialize/indices.rs).
Subsequent frames can reuse the results while older submissions retain
their own snapshots. Neither destination needs the source expression.

A native row carries its KernelRef contract. The surrounding scene layout retains
producer bindings and the symbolic prices used by the scheduler. The
[emitter](../pixelflow-codegen/src/emit/executable/static_text.rs) owns text
placement. The generated application calls only `link`, `schedule` and `bind`.
For a manual adaptive build, bake a field once with `CpuField::bake` and an explicit viewport. Use
`bake_with_search` to supply a model. Link the
artifact and call `lattice.scene(&library)` at setup and resize. This path
has no compiler fallback. Calling `compile_scene` on a raw field still
requests compilation. An application must supply a built scene to avoid it.

The [application rule](../BAZEL.md#native-and-web-applications) also builds
input and sound programs. For pixel-centered scalar planes, record the same
coordinates as `bake_pixels` and the worker shapes used by the rasterizer.
Pointer projections reuse the record split and bind the current coordinate
tables. The [row loader](../pixelflow-core/src/lattice/manifold/archive.rs)
checks the expanded expression, input layout and each requested shape
before binding executable code. It retains the caller's captures.

The [audio library](../pixelflow-runtime/src/audio/library.rs) records one
extraction of the whole signal and its resident row shapes. The sink binds
the device rate and its rounded reciprocal once. The same signal covers every
supported clock and partial pull without further emission. An explicit
`with_image` request supplies only the extraction and still compiles rows.

- The native compiler uses the target costs, a single search model and the ordinary saturation limits. The packed proposal table and fitted wire and frame policies require explicit selection. Changing their scores cannot legalize a rewrite.
- [Bounded extraction](compiler/2026-12-25-incremental-settlement.md) runs by default. Tree and shared refinement spend one allowance per root. An installed local attention checkpoint can reuse its compiled GF(2) evaluator across graphs. Each extraction computes its own answers.
- CPU frame placement considers exact spatial and index-domain reads in one extraction. Filtered reads require an explicit reconstruction contract. Metal and WebGPU keep spatial placement. A live CPU scene can compile new extents. A linked CPU scene uses a parametric plan or a fixed set of declared extents and requires the matching target image.
- [Coordinate classes](compiler/2026-12-24-coordinate-classes.md) add optional CPU placement candidates in that same extraction. Set `PF_COORDINATE_CLASSES` when planning the frame. The default is `off`. The `update` setting admits guarded refreshes alongside persistent tables and closed captures. A cheaper fill and a cache hit are separate effects.
- Band planning prices calls against retained text. Its default prices favor fewer calls. Only compatible scalar witnesses can share extraction. Each emitted entry keeps its own height and ABI.
- A model with external callbacks bypasses model-blind caches. Frozen model data must match the schema, vocabulary, price mode and target that consume it. Missing inputs and incompatible checkpoints are errors.

## Choosing the compilation entry

AOT and JIT use the same [row selection](../pixelflow-codegen/src/schedule/rows.rs)
and [scheduler](../pixelflow-codegen/src/schedule.rs). Target capabilities
determine which representations are legal and how operations lower. For
each selected term, the scheduler binds arguments, nests loops, assigns
ownership, lays out guards, validates products, joins guards and prices
loop counters. This includes each retained callee. Only that chain constructs
`Ready`, the input to [instruction selection](../pixelflow-codegen/src/selection.rs)
for native code, Wasm SIMD, WGSL and Metal.

For an arena of source expressions, use `pixelflow_codegen::lattice::compile`,
`compile_term` or `compile_term_with_schedule`. These replace the old
`emit` exports and run row selection with the caller's input slots.
For ordinary kernels use `jit_cache::compile` or `FrameImages::rows`.

Once extraction has selected a producer, use `FrameImages::extracted`
with its kernel. A measurement of the fresh build can use
`FrameImages::profile_extracted` with the linked term in caller slot order.
The caller is responsible for completing selection and linking. Running a
source search here could replace the program under measurement. Profiling
retains the traffic counters and omits image reuse.

## The distinction to preserve

Some paths repeat an implementation. Others provide different ways to execute a legal expression. Share the computation that describes the request. Keep fast implementations when they earn their cost.

1. Establish the demanded result and admit alternatives under the algebra, argument domains, sampling contract and backend capabilities. Record refusals. A compile or device failure must propagate.
2. Observe each admitted alternative on the same inputs. Preserve DAG identities, binder multiplicity, demanded regions and which outputs are already available. Aggregate only after resolving overlaps.
3. Price the alternatives in common units for that decision. Record the feature names and values, coefficient row, version, score, reason for any shortcut and deterministic tie policy. An inexpensive proof of the winner can skip an expensive estimate.
4. Measure the selected program. In an offline experiment run the other legal candidates on the same inputs as well. Keep cold compilation, binding, setup, residency and steady execution separate. Hold out expressions, scenes, extents and target families before changing defaults.

An expression equality admits a candidate. The execution plan decides how often it runs. The same rank-two proof can pay for eight callers sharing one projection and lose with eight distinct argument maps. The [shared caller experiment](../pixelflow-pipeline/tests/separation/callers.rs) distinguishes those observations.

## When the decision runs

[Schedule parameters](language/2026-12-23-schedule-parameters.md) belong to the plan.
Keep typed identities and cost expressions across call boundaries. At
setup or resize, reprice the prepared entries for the supplied extent and
counts. Bind ordinary arguments per frame. Count first-use compilation
on each worker, even on a cache hit. An unchanged miss count cannot prove
that execution reused prepared code.

## Where requests already meet

| Entry points | Common work | Why a distinction remains |
| --- | --- | --- |
| [Linked scenes](compiler/2026-12-24-linked-cpu-scenes.md) and [live preparation](../pixelflow-graphics/src/render/contract.rs) | The build runs ordinary placement, image pricing, row search and emission. The [layout](../pixelflow-core/src/lattice/manifold/cache/layout/archive.rs) restores captures and producer slots. Open frame tables retain their declared shapes and bind by position across fresh identities. | Resize schedules precompiled spans and reuses eligible cache pages. Fixed libraries select a declared extent. CPU and WebGPU frames retain snapshots of the same inputs. A new table value requires no new shader. Missing coverage is an error. |
| [Scalar sample libraries](../pixelflow-core/src/lattice/manifold/archive/samples.rs) and [lattice schedules](../pixelflow-core/src/lattice/manifold/schedule.rs) | Scalar passes use the ordinary lattice compiler. The archive preserves selected index producers and the residual alongside direct rows. | Each linked producer reuses its result while its own input bits and sampling origin match. A completed pass belongs to its caller. Open discrete inputs still use direct rows. |
| [Native JIT](../pixelflow-codegen/src/jit_cache.rs) and [AOT](../pixelflow-codegen/src/aot.rs) | The [native driver](../pixelflow-codegen/src/pipeline.rs) uses [RowSearch](../pixelflow-search/src/runtime.rs), restores binding order and emits for the chosen target. | Ordinary extraction can be reused across tiers in a job. A product reduction can depend on the lane count. Machine code still depends on ISA and shape. |
| [Certified choices before frame placement](../pixelflow-core/src/lattice/materialize.rs) | Frame and row selection lower open derivatives before choosing a representation. Frame placement prices [direct and sampled implementations](compiler/2026-12-25-bounded-transfer-tables.md) per shared site at the actual extent, then plans storage for the winner. [Transfer coordinates](compiler/2026-12-25-bounded-transfer-tables.md#discovering-coordinates-from-the-dag) from the source and derivative DAGs enter that same comparison. Selected splicing skips rejected subgraphs within each trial. [Static discovery](../pixelflow-search/src/runtime/tiles/frontier.rs) has no extent and uses a single sample. | Keep unrelated names available for placement. A linked copy serves only to price the candidate. Resolve any new choices introduced by a lookup before quoting it. Product discovery leaves unresolved fields to row selection. |
| [Bounded nonlinear coordinates](compiler/2026-12-26-bounded-labels.md) | The default CPU frame extractor can share one closed table across different moving maps. [Grouped read trials](../pixelflow-search/src/egraph/extract/grouped.rs) price simultaneous substitutions through the whole root. |
| [Joint coordinate classes](compiler/2026-12-25-joint-coordinate-classes.md) | A closed grid can emit one immutable row over a joint integer key. The [CPU frame extractor](../pixelflow-search/src/egraph/extract/storage.rs) also prices closed subexpressions under [moving overlays](../pixelflow-graphics/src/render/contract/archive.rs) against direct work and spatial planes. | Prove every variable path, including intermediate values on the extended producer. Compare pitched output and change just the read price in [coverage tests](../pixelflow-graphics/tests/coverage_contract.rs). |
| [Bounded entries](language/2026-12-22-the-program-states-its-requirement.md#8-when-the-target-chooses) and [NEON register maps](../pixelflow-codegen/src/packed/register_map.rs) | [Row search](../pixelflow-search/src/runtime/precision.rs) prices the settled consumer and legal widths. Revision 3 adds routing prices. JIT and AOT emit the chosen layout. | Keep the precision certificate separate from algebraic equality. Use a shape-local choice for precision rows. Test price reversal and Q14 packing over the full interval. |
| [Host GF(2) products](../pixelflow-codegen/src/packed.rs) and [incremental root demand](../pixelflow-search/src/egraph/extract/incremental/product.rs) | One [packed row kernel](../pixelflow-search/src/contraction/rows/panel.rs) visits selected rows and accumulates whole words. | Parity uses XOR. Reachability uses OR so multiple uses stay live. The [demand scheduler](../pixelflow-search/src/contraction/rows/demand.rs) prices packed incidence panels, direct scatter and reversible reader counts. Workspace, prices and the number of trials determine the layout. |
| [Packed scene preparation](../pixelflow-graphics/src/render/packed.rs) and [exact application search](../pixelflow-search/src/runtime/tiles/applications.rs) | Scene preparation extracts exact and authorized filtered storage once per frame root. The residual enters row search. | Placement uses exact expressions and opaque names. Only the sampling contract permits lowering a selected name to a filtered read. |
| [Coordinate substitution](../pixelflow-ir/src/arena.rs) and [opening or expanding named calls](../pixelflow-ir/src/passes.rs) | One postorder rebuild handles both single substitutions and successive applications. Within a pass on an append-only caller, the scratch table grows with the arena and clears just the entries written by the previous substitution. | Coordinates belong to one application. Only the storage is reusable. A named call inherits coordinates through a substitution and keeps its own binders. |
| [Site pricing](../pixelflow-search/src/runtime/tiles/work.rs) and [retained kernel summaries](../pixelflow-ir/src/operations.rs) | One binder walk and reduction expansion preserve local dependencies. A child depending on the outer index pays every outer trip. A closed child is billed independently. | Inline execution charges inner operations at the enclosing scope. Projected work is a different estimate with its own legality, storage and demand requirements. An X-only reprice of an inline fold cannot bound the value of further factoring. |
| [One packed colour](../pixelflow-graphics/src/render/contract.rs), [a repeated scene](../pixelflow-graphics/src/render/packed.rs) and [an encoded image](../pixelflow-core/src/lattice/manifold/image.rs) | All converge on [manifold programs](../pixelflow-core/src/lattice/manifold.rs) and the CPU JIT. | A single pull may need full rows. A repeated scene can prepare aligned bands and a short tail without an unused full-frame entry. Encoded instructions and data still need binding to the target. |

## Named NEON rows with learned prices

Set `PF_PRICING=learned` when building Rust to opt into the
[43 signed operand prices](../pixelflow-codegen/src/isa/named_rows.rs).
The default is `target`. The source of the fitted table was the
single-extraction experiment at `1f897bcc9`. These weights live outside
the unsigned scheduling matrix. The [entry](../pixelflow-codegen/src/pipeline.rs)
binds the overlay to a named NEON row before tree and shared extraction.
Both use the same producer, consumer and input-position keys.
For the primary comparison of members and the choice at the root,
`Observation::score` reports the unsigned dot product. In a learned
extraction, `Observation::wire` adds the signed adjustment in quarter units
and the actual order-preserving comparison key. Physical work remains
available separately for replay. Only the
selected program goes to ordinary allocation and emission. Frame placement uses the same overlay for physical reads and direct work. Unnamed rows and the other tiers keep the target priors.

The mode is fixed for the life of the process. The
[cache key and linked digest](../pixelflow-codegen/src/jit_cache.rs)
include a fingerprint of the ordered typed weights for named kernels in
learned builds. AOT emits all native tiers, so its host and the linking
build must agree on that option even on an x86 build host. A changed table
or mode requires rebuilding the linked image.

## Frame storage

The CPU scene binder offers the [index domain](../pixelflow-search/src/runtime/tiles/indices.rs)
alongside spatial planes through `Plan::frame`. A closed fold with a known
range can project real-valued expressions that depend on its ordinal and
at most one spatial axis. Only arguments fixed by the binding contract
can close a variable bound. A frame argument can still change the values
in a table. Inverse substitution must restore the specialized reduction
and its binder, including the lower bound and stride. A mask with identical Boolean
cofactors cannot add a spurious spatial dependency. The projection never
moves work across an inner binder or uses an unrepresentable address.
A backend with only static images advertises spatial domains.

[Index alternatives](../pixelflow-search/src/runtime/alternatives/indices.rs)
use the same [fixed-point arithmetic](../pixelflow-search/src/representation/indices.rs)
as bounded kernels and grid induction. Reserved indices are integral under
every combiner. The integer exponent construction for `exp2(±i)` retains the
existing clamp, even when two loops share an index slot. A narrower range
can justify a different complete fold only within its own lexical scope.
The known, nonempty range includes its stride. Affine sums and extrema can
become literals. A sum of N terms of magnitude at most M needs room for
N × M in the accumulator regardless of grouping. Both the e-graph and
[precision selection](../pixelflow-search/src/representation.rs) use that
bound, accumulate the term errors and charge for decoding to a real.
Only zero certified error admits an equality. An explicit precision
requirement can pay for nonzero error during representation selection.
Real zero has one value regardless of sign. Other real combiners keep
their operation and decode the exact word term before combining.
[Symbolic differentiation](../pixelflow-ir/src/passes.rs) can treat a
word-encoded real coefficient as constant along an axis when its word
construction is discrete and its inputs are invariant along that axis.
For example, in the derivative of `x × exp2(i)` with respect to `x`, the
encoded power remains the coefficient. [Native tests](../pixelflow-codegen/tests/halve_fold_jit.rs)
compare both representations, including long exponents and strided loops.

The storage matrix prices the actual residual loop, gathers, setup, stores
and table bytes. A proposal owns a group of outputs. Sharing across selected
reductions is by expression and exact index domain. Each proposal pays for
its own producers in the estimate. This can overestimate setup cost when
several reductions ultimately share one table. Only the selected, still-reachable inputs are allocated.

[Axis support](compiler/2026-12-28-axis-support.md) lets the frame planner project a fold factor onto its ordinal and a pixel axis together. Once a fold has a proved projection, [frame extraction](../pixelflow-search/src/egraph/extract/storage.rs)
excludes its inline implementation from the local graph. Costs still rank
ordinal tables, mixed tables and enclosing storage choices. A fold with no
legal projection keeps its inline implementation.

[Producer binding](../pixelflow-core/src/lattice/materialize/indices.rs)
emits the proved arithmetic through the extracted-row entry, samples integer
indices and retains each snapshot through the last frame reader. Inputs
without changing arguments fill once on first demand. The same
[Boolean demand analysis](../pixelflow-search/src/runtime/tiles/cofactor.rs)
guards both resident planes and index tables. It packs all completions of
up to five predicate atoms, tests the XOR of paired cofactors and projects
out insensitive inputs. Opaque predicates stay free. Wider slices retain
demand. Reader alternatives combine by union. No floating-point operation
is interpreted as a Boolean linear map.

[Plan::frame](../pixelflow-core/src/lattice/materialize.rs) supplies the extent, reuse horizon, binding lifetimes and sampling permissions. [Applications::link](../pixelflow-search/src/runtime/tiles/frontier.rs) expands the source, names, nested call results and their coordinates with one multi-root substitution memo. [Demand](../pixelflow-core/src/lattice/materialize/domain.rs) intersects guards across consumers. Only an approved continuous call can offer a filtered read. A projected exact plane must have stable inputs and exactly representable indices.

[Storage extraction](../pixelflow-search/src/egraph/extract/storage.rs) inserts the linked expression once. The source-to-class map attaches a name for each eligible expression to its own class. An extraction-local table gives that name a physical price and recipe. The ordinary extractor sees all the alternatives in the same frozen graph. It may run its tree and shared-DAG objectives internally. No storage gets allocated between objectives. No filtered expression is added as an arithmetic identity. Only a name reached by the winning selection lowers to a read.

The direct path uses the same operation and operand prices as row search. Physical work already includes traversal frequency, storage traffic, setup and the projected producer. The extractor adds work pinned by other readers to the local comparison and accounts for it once through those readers in the settled program. [Frame lowering](../pixelflow-search/src/runtime/tiles/frontier.rs) restores surviving names and includes planes referenced through them in the expanded ABI. [PlaneCache](../pixelflow-core/src/lattice/manifold/cache.rs) prepares only selected recipes and fills tiles on demand.

A guarded specialization is a distinct root. The schedule keeps its selected residual and recipes together. [Binding](../pixelflow-graphics/src/render/packed.rs) checks the guard once per frame. Independent producers and the residual still have separate executable row jobs. The explicit frontier quotation and low-level application APIs remain available to their callers. The packed scene path does not run them to revise the frame decision.

The score is an estimate. A filtered read includes its own coordinate work and setup. Different coordinates reading the same plane can each be charged setup even though the runtime allocates one plane. Outside demand is measured on the original graph, so jointly dropping several outside readers can release more work than a local comparison predicts.

Exact producers retain partial edge tiles. Only local reconstruction recipes can extend their grid at a tile boundary. When a single plan selects both, each recipe uses its own edge contract. The explicit temporal API still extracts temporal alternatives. The packed frame path evaluates guard candidates on the linked expression and compares complete plans.

## Highest-value checks before fitting weights

### 1. Make production measurements follow production selection

[CollapseSession::measure and compile_as_baked](../pixelflow-pipeline/src/collapse_bench/mod.rs#L125) call `optimize_runtime` and enter raw emission. [Production rows](../pixelflow-codegen/src/pipeline.rs#L163) can also request a column product on aligned NEON widths and restore the actual target link. A benchmark can therefore silently time a different implementation of the same requested computation.

[Row search](../pixelflow-search/src/runtime.rs) now prices the opportunity to enter product search, including reuse of ordinary rows. A benchmark that bypasses this entry cannot observe that decision.

**Share** an instrumented production compilation entry returning the chosen machine, the actual link and the emitted traffic. Relink the benchmark fixture by declared identity. Keep raw emitter controls explicitly labeled. Exercise aligned and odd widths, reordered captures, mixed masks and reductions. Assert equal selected plans and output expressions before comparing timings.

[PGO experiments](../pixelflow-pipeline/intent.md) now use [ProductionBaseline](../pixelflow-pipeline/src/global_refinement.rs) for the runtime rule vocabulary, backend search model and lattice-priced extraction. The [runtime seed](../pixelflow-search/src/runtime/alternatives.rs) offers the same guarded rewrites to scalar experiments and cached runtime jobs. This affects both the graph and its initial size budget. The baseline materializes the selection it timed. Every measured arm uses the caller’s slot order. Matching expression structure alone can hide different uniform loads. The [27-expression check](../pixelflow-pipeline/examples/exp18_action_value_rollouts.rs) compares the full canonical expression and bindings with the runtime entry at 64×64. This isolates extraction. Multi-unit linking, product search and frame scheduling require independent checks.

The [budgeted search experiment](../pixelflow-pipeline/src/action_value/episode.rs) can use the [runtime extractor](../pixelflow-search/src/egraph/optimizer.rs) on the graph at the specified budget. This keeps search and extraction effects separable. Replaying a shorter budget independently matters when the policy uses remaining budget to rank actions. Withholding other sampled siblings is an explicit control. Ordinary continuations can still choose those moves.

### 2. Use one account of visits all the way to training

[features_of](../pixelflow-pipeline/src/collapse_bench/mod.rs#L311) uses emitted scope traffic with trip counts for instruction and byte estimates. It also flattens inner scope fields. [dyn_of](../pixelflow-pipeline/src/collapse_bench/predict.rs#L58) reconstructs loads, stores and operation counts with rows multiplied by whole vectors. That representation loses which nested fold each body belongs to and how a short tail executes. [points](../pixelflow-pipeline/src/collapse_bench/predict.rs#L165) groups by revision, tier and kernel. Different extents or builds must not inherit the first observation's features by accident.

**Share** scope identity and visit expressions, including known, symbolic and assumed trips. Keep the emitted instruction inventory distinct from source operations. Pin a nested 3×5 fold, sibling folds with different ranges, zero and one trip, vectors with tails and repeated kernel names at different extents. Test predicted visit counts against instrumented executions.

### 3. Give sharing one definition of work eliminated

[Extraction](../pixelflow-search/src/egraph/extract.rs) uses the same reach sets during settlement and final pricing. [Tests](../pixelflow-search/src/egraph/extract/reach_tests.rs) check repeated edges, guards, folds and retirement after the last read. A node can still contribute to the price of a descendant after its own row is released.

[Application selection](../pixelflow-search/src/runtime/tiles/applications.rs) counts live users across candidate reads and charges one setup per physical producer. [Frontier selection](../pixelflow-search/src/runtime/tiles/frontier.rs) releases dependent operations when the final incoming edge disappears. Both need the same original-work accounting, even though one can swap alternatives and the other considers prefixes of cuts.

**Share** an identity-aware ledger of adds and releases. Let each policy supply the demanded domain and legal implementations. A fixed sibling keeps an operation live. Two readers of one plane can share setup. Two independent planes cannot. Check these cases against [application tests](../pixelflow-search/src/runtime/tiles/applications.rs), [direct placement tests](../pixelflow-core/src/lattice/materialize.rs) and [resident-plane tests](../pixelflow-core/src/lattice/manifold/cache.rs). A digest can locate a candidate. Only proof of equal shape and bound data permits a hit.

### 4. Keep candidate discovery separate from the winning execution path

The [search optimizer](../pixelflow-search/src/egraph/optimizer.rs) now takes one [SearchModel](../pixelflow-search/src/egraph/decision.rs). Exploration prices the tier, admissible expansions and sweep order. [Extraction](../pixelflow-search/src/egraph/extract.rs) ranks members, compares tree and sharing-aware selections and rechecks substitutions at the root through one cost function. A lower score cannot create an equality or permit an unsupported operation.

[Alternating-price tests](../pixelflow-search/src/egraph/decision/tests.rs) verify that repricing can reuse a frozen graph. [Application tests](../pixelflow-search/src/runtime/tiles/applications.rs) check the other case. A new expansion changes the graph. The [trace example](../pixelflow-search/examples/decision_rows.rs) exports the inputs behind these scores and a [named table](../pixelflow-search/src/egraph/decision/coefficients.rs) to join them to the model. A remaining task for training is to pair each legal choice with its measured outcome under [reproducible budgets](../pixelflow-search/tests/production_budget_determinism.rs).

[Rewrite rules are kernels](compiler/2026-12-23-rewrite-rules-are-kernels.md#what-already-exists)
connects three existing experiments. Compare the cost of previewing a rule,
updating an embedding and scoring a sparse edit at the same match. Measure
discovery and selection separately. In the [proposed GF(2) search](compiler/2026-12-23-rewrite-rules-are-kernels.md#when-search-ends),
the learner ranks matches. The driver runs until it spends the rewrite
budget or exhausts applicable matches. Extraction can keep the incumbent.

## Keep fast paths and price their use

| Decision | Available inputs and remaining measurements | Constraints and regression |
| --- | --- | --- |
| [Row or column sweep](../pixelflow-search/src/runtime/tiles/sweep.rs) | [Price excess axis visits](compiler/2026-12-23-pricing-sweep-order.md) with the target operation matrix. `sweep.rows` and `sweep.columns` also price mixed issue work, dependency depth and strided stores. | [Collapse](../pixelflow-codegen/src/program/lattice.rs) keeps adjacent products and tails on the row path. Check mixed masks, pitch, origins and reduction order in [pipeline tests](../pixelflow-codegen/src/pipeline.rs). |
| [Exact reduction counter](../pixelflow-codegen/src/program/counters.rs) | Compare setup, trips, projected samples and direct scalar addresses in the [shared model](../pixelflow-search/src/egraph/decision.rs). The [NEON prices](../pixelflow-codegen/src/isa/mod.rs) account for mask reduction and register transfers. | Only nonempty, known unit steps through 2²⁴ qualify. Check [both choices](../pixelflow-codegen/src/emit/tests/induction.rs), including transformed reads, outer binders and unchanged accumulator order. |
| [CPU tile](../pixelflow-search/src/runtime/tiles.rs) or [Metal run](../pixelflow-codegen/src/metal/mod.rs) versus its frame | Both use one live operation inventory. [Traversal](../pixelflow-search/src/runtime/tiles/traversal.rs) combines target work, invocations and index inputs. Measure launch and memory traffic independently. | Metal's four-row run needs a proven Y partition with compatible height. Compare X-only, Y-only, mixed, scalar, dead nodes and non-divisible heights. |
| [Shared demand](../pixelflow-codegen/src/program/demand.rs) | [Region paths](../pixelflow-codegen/src/guards/mod.rs) give the first arm that encloses each nested reader. Union those masks where the shared definition lives. | A reader in the same region can force unconditional work. Never lift a predicate out of its scope, read a masked-out input or price away a required memory guard. |
| [Direct or product](../pixelflow-core/src/lattice/quotient.rs) for a first pull | [Backend rows](../pixelflow-search/src/egraph/quotient/pricing.rs) price discovery and the resulting alternatives. The stock rows intersect at 8,192 columns. Measure setup and reuse over subsequent requests. [Periodic actions](../pixelflow-core/src/lattice/quotient/action.rs) have distinct term and plane costs. | Preserve the identity-padding proof, action laws, index precision and independent prepared demand. Check 8,191, 8,192 and 8,193 and [ordered products](../pixelflow-core/tests/quotient.rs). |
| [Specialize, sample or evaluate](../pixelflow-graphics/src/render/packed.rs) | Record the reuse horizon, demanded grid footprint, guard frequency, compile misses, comparisons, bytes and subsequent bindings. [Temporal prices](../pixelflow-search/src/runtime/temporal.rs) now control guard attenuation, expected repeats and the budget of eligible keys. Check those estimates against scene observations. | Sampling permission and exact argument bits remain fixed. Distinguish a real scene guard from the explicitly offered [two-entry fold example](../pixelflow-core/tests/uniform_strip.rs). |
| [Fixed cell geometry or bound metrics](../pixelflow-graphics/src/render/cell_grid.rs) | Both already share channel construction. Price compile misses, rebinds, glyph atlas growth, covered cells and expected repeats during typing, zoom, scroll and DPI changes. | [Terminal construction](../core-term/src/terminal_app.rs#L512) already patches dirty rows with copy-on-write. Preserve atlas generation, retained frames and both byte orders. Check fixed versus bound packing under metric changes. |
| [Serial or parallel raster](../pixelflow-core/src/raster/mod.rs) and [scene workers](../pixelflow-graphics/src/render/scene.rs) | Useful pixels, pitch, available workers, complete bands, partial tail and dispatch costs. | Preserve exact global origins, nonoverlap, worker ceilings, complete writes and inactive pitch. Use [raster tests](../pixelflow-core/src/raster/tests.rs). |

[JoinGuards](../pixelflow-codegen/src/program/join.rs) compares two schedules for one selected expression. A second test of the same mask and polarity can be removed if its arm can move to the earlier test without crossing an input or effect. The [two loss rows](../pixelflow-search/src/egraph/decision.rs) see the repeated test, the gap, the moved definitions and their product as a bound on extra live ranges. The [native test](../pixelflow-codegen/src/emit/tests/guard_join.rs) forces both choices on all-true, mixed and all-false batches. This decision is distinct from deriving a new guard expression during exploration and from computing shared demand before scheduling.

### What competes at a native boundary

[Application planning](../pixelflow-search/src/runtime/tiles/applications.rs)
has one caller graph for closed calls. Free-index applications and symbolic
derivatives retain the unit walk. A bare identity alias can use its body
directly. A body being present in memory says nothing about whether it will
run as a separate function.

1. Check vocabulary, captures and scope. For eligible native sites,
   `calls.open` and `calls.hold` supply the `deferred` input to
   `exploration.expansion`. [Insertion](../pixelflow-search/src/egraph/insert.rs)
   charges the marginal class budget and unites each admitted body with its name.
   Filtered reads remain subject to their separate sampling contract.
2. For repeated identity applications, `boundary.template` competes with
   `boundary.separate`. Only a complete set of closed repeated groups that
   fits the budget can use shared templates. Each implementation has its own
   root. Every binding keeps its own captures and two distinct alternatives.
3. Extraction prices the inline DAG at its actual demand. A retained call
   pays for the closed body and ABI work per invocation. The
   [invocation profile](../pixelflow-search/src/runtime/tiles/invocation.rs)
   provides a packed inventory of operations by dependency and seven
   invocation inputs. The integer dot product uses `boundary.invoke`.
   Its ten-instruction allowance for saves and restores is a prior.
   Actual register traffic becomes known during allocation.
4. The NEON row backend can emit an in-image direct call for a surviving
   closed site in JIT and AOT. Other backends retain flat linking.
   The flat work estimate must never replace a selected native residual.
   [Native tests](../pixelflow-codegen/src/pipeline/tests/native_calls.rs)
   change just the call coefficient, check both directions and exercise
   repeated bindings and rebinding of captures.

See [measured decision credit](compiler/2026-12-22-search-decision-matrices.md#measured-decision-credit)
for the difference between a score, a committed edit and a terminal timing.

## Consolidate behind the existing owners

| Repeated work | Boundary and specific check |
| --- | --- |
| [Web export](../pixelflow-codegen/src/web/mod.rs), [Metal](../pixelflow-codegen/src/metal/mod.rs) and [WebGPU](../pixelflow-codegen/src/webgpu/mod.rs) each walk the expanded signature. | [Codegen](../pixelflow-codegen/src/intent.md) can produce one ordered plan for captured tables, open slots, uniform identity and lengths. Preserve per-device limits, uploads and submission. Exercise aliased slots, missing payloads, a wrong length and reordered declarations. |
| [WebGPU batch encoding](../pixelflow-codegen/src/webgpu/mod.rs) and [JavaScript decoding](../pixelflow-runtime/src/platform/web/runtime.js) describe the same protocol. | Codegen owns the computation schema and operand layout. The [browser host](../pixelflow-runtime/src/platform/web/intent.md) owns page lifetime, device objects and canvas presentation. Verify command sizes, malformed inputs, slot order and propagated errors. |
| [CPU](../pixelflow-core/src/lattice/backend/cpu.rs), [Metal](../pixelflow-core/src/lattice/backend/metal.rs) and [WebGPU](../pixelflow-core/src/lattice/backend/webgpu.rs) repeat empty, product and direct checks. [Scene adapters](../pixelflow-graphics/src/render/scene.rs) also repeat frame capture. | Put the common decision in the [lattice backend](../pixelflow-core/src/lattice/backend/intent.md) and the common immutable frame snapshot in [render](../pixelflow-graphics/src/render/intent.md). Keep device staging distinct. Prepare A then B, consume B then A, check resize, channels and failure propagation. |
| [Semantic checking](../pixelflow-frontend/src/sema/body.rs) and [lowering](../pixelflow-frontend/src/lower/walk.rs) repeat fold classification through [the same evaluator](../pixelflow-frontend/src/sema/consts.rs). | Preserve the checked bounds in the analyzed fold. Compare literal, open and shadowed names under both static and staged construction. |
| [Trajectories](../pixelflow-pipeline/src/bin/gen_r2g_trajectories.rs), [at-budget evaluation](../pixelflow-pipeline/src/bin/phase3_at_budget_eval.rs) and [bilinear evaluation](../pixelflow-pipeline/src/bin/phase3_bilinear_eval.rs) each reconstruct training overlap. | Share [split and holdout handling](../pixelflow-pipeline/src/training/split.rs) and deterministic sampling. Preserve the sealed holdout boundary. Make unlimited and zero samples explicit. Check absent training inputs, literal variants and duplicate expressions. |

Use [the module map](MODULES.md) to route changes. A change to cost should be testable by varying a coefficient while holding the expression and legal candidates fixed. A change to correctness needs a proof or a failing contract test.

## Attention training products

The [joint trainer](../pixelflow-pipeline/examples/joint/train/dependency.rs)
reuses observations to [nominate interacting decisions](compiler/2026-12-25-decision-dependencies.md).
This runs offline. The production compiler still consumes an ordinary checkpoint.

[Training](../pixelflow-pipeline/examples/joint/guide.md#scheduled-training-products)
and [batched trial binding](../pixelflow-codegen/src/dag_attention/batch.rs)
use the [row scheduler](../pixelflow-search/src/contraction/rows/updates.rs).
[Forward parity and backward signed projection](../pixelflow-codegen/src/packed/projection.rs)
share the latency and scratch frontier. Only parity admits XOR cancellation.
The signed reduction keeps the magnitude and multiplicity of timing evidence.

A single [policy query](../pixelflow-codegen/src/dag_attention.rs) arrives
packed along the reduction. The planner prices dense and sparse visits once
for all gates. There is no previous product to update. A batch keeps the
previous gates and can also choose exact updates. Training reindexes the
selected support words in their established tie order.

[Root extraction](../pixelflow-search/src/egraph/extract/incremental.rs)
uses the same traversal prices and scratch frontier with Boolean work
estimates. Set `SearchModel::extraction_mut().demand` to change these
compiler costs independently of operation prices for the generated program.
The current OR and reader-count rates are priors. The parity latency fit
does not predict either one. A schedule can batch independent trials,
but it cannot reorder the visits. A commit invalidates all remaining lanes.

## Ordered DAG policy and optional packed proposal ordering

[Measured DAG policy](results/2026-12-24-dag-attention.md) · [Training and controls](../pixelflow-pipeline/examples/joint/intent.md) · [Proposal runner](../pixelflow-search/src/egraph/graph/runner.rs) · [Frozen rank product](../pixelflow-codegen/src/packed.rs)

[Platform-conditioned local attention](../pixelflow-codegen/src/dag_attention/local/platform.rs) binds a labeled target vector into both ordinary prices and ordered operand probes. One bit of a price chooses between two probes through a sparse GF(2) product. The result uses the usual local decision path. [Measured joint training](../pixelflow-pipeline/examples/joint/train/attention/preunion/joint_sweep/direct/rows/learn/platform.rs) varies a price and a product together or freezes either group. The target calibration does not participate in rewrite legality or alter the fixed search ceiling.

There are two distinct queries. The [trained head](../pixelflow-codegen/src/dag_attention.rs) asks which price vector a row should use for the source DAG. Its two live priority hooks are explained in the training note. The frozen side experiment at 1569e9be asks which legal proposal to spend the next application on. Its four score bits use application count and remaining budget, plus rule label, root and two levels of directed operand paths. It is a separate checkpoint. The reported twelve-shader measurements used the former only.

The host opts in with `model.with_rewrite_ranks(pixelflow_codegen::packed::rewrite_ranks())`. The host prepares the table once and shares it by Arc. A model containing this table bypasses graph caching. The ordinary model leaves the table unset. Use `Arc::new(table.neutral())` in place of the host table to isolate the effect of its scores. The neutral control retains the packed batch width, clock, queue and rebuild schedule. Neither control installs a second search loop.

- In both modes a dirty rule scans admissible root shapes and calls `propose`. The matched rule chooses the binding. Its evidence travels with the proposal to the growth check, allowance, replay mask and commit. An uncommitted match never acquires an application ID.
- The ordinary schedule streams a rule at a time. The packed schedule compares matches across all dirty rules on one snapshot before the application cut. A new match enabled by a commit can first enter the next sweep. Comparing ordinary and packed therefore measures both batching and scoring.
- Budget queries are projected per queued slot. The packed queue has sixteen stable buckets per encountered query. Reusing a query skips already selected entries. A replay mask can veto an admitted slot at commit, preserving the existing batch convention. A truncated scan leaves the dirty watermarks unchanged.
- The [frozen vocabulary](../pixelflow-search/src/egraph/graph/clock.rules) has 69 labels. The [current rule set](compiler/2026-12-23-rewrite-declarations-as-matrices.md#dispatch-after-the-extractor-refactor) adds 13 paired laws to the historical 62 macro and 68 runtime rules. Binding checks the labels by identity and rejects incomplete sets. New laws and the optional pair-folds rule use ordered operand scores without a fitted rule coefficient. The clock requires a bounded application allowance.
- The [host test](../pixelflow-codegen/tests/packed_rows.rs) changes the actual committed swap from Add to Mul with one application. A within-rule test switches between two Add sites by changing only a right-port rank bit. With provenance enabled a third test compares every committed rule and class with direct argmin at 768 steps over 800 initially legal proposals. These controls establish routing. They make no claim about faster shaders.

Run the controls with `cargo test --locked -p pixelflow-codegen --test packed_rows` and `cargo test --locked -p pixelflow-search --lib --features provenance-journal,saturation-telemetry packed_`. Use `PF_PATH_AUDIT=1` with `-- --nocapture` for the chosen product and host binding. The host Bazel build declares both serialized inputs as compile data. The shared cache workflow is described in [BAZEL.md](../BAZEL.md).

## One selected model per CPU frame compilation

Build the host with the Cargo feature `pixelflow-codegen/dag-policy`. To use the NEON operand residuals as well, set `PF_PRICING=learned` during both training and the application build. To install a frozen head, start the process with `PF_FRAME_POLICY` set to the absolute path of its JSON checkpoint. A missing file, mismatched coefficient schema, unfixed limits, unsupported prior or missing feature fails explicitly. Restart to change checkpoints. With no configured checkpoint or explicit intervention, the ordinary application path retains its defaults and caches.

[CpuScene](../pixelflow-graphics/src/render/contract.rs) passes the actual packed root to [the compiler](../pixelflow-codegen/src/mod.rs) before planning. Its [ordered source query](../pixelflow-codegen/src/dag_query.rs) selects the [registered rows for the checkpoint](../pixelflow-pipeline/examples/joint/guide.md#register-a-decision-once) once. Frame-trained heads preserve the frozen [packed proposal ranking](../pixelflow-codegen/src/packed.rs) and the build's named-row interactions. The ranker scores legal proposals inside the existing budgeted runner. Rule and binding hooks, where selected, still act at their own stages. Scalar-only checkpoints and the scalar evaluation harness do not opt into this frame prior.

[The schedule](../pixelflow-graphics/src/render/packed.rs) uses the chosen model for direct, spatial and index alternatives, including guarded variants. The [storage extractor](../pixelflow-search/src/egraph/extract/storage.rs) reports actual direct work as well as the competing materialization inputs. The chosen plan supplies the model for producer compilation. It also reaches the residual's named calls, tiling, row selection, interleaving, guards and allocation. Demand proofs, fixed extents, exact reduction semantics, approved sampling domains and backend constraints remain legality checks.

CPU frame planning uses [FrameImages](../pixelflow-codegen/src/jit_cache/images.rs) for both platform and explicit requests. The [image decision](../pixelflow-search/src/egraph/decision/image.rs) runs before opening a new row search. It compares legal implementations using the same scheduler and observations as the existing cache matrix. Named call sites survive until the chosen search. Compare policies with the same initial inventory and report which images won. A reuse win skips every later decision that fresh compilation would have made. See the [Rime search inventory](results/2026-12-24-rime-search-inventory.md). [The training entry](../pixelflow-pipeline/examples/joint/frames.rs) uses explicit models throughout. Its `verify-frame-policy` command compiles the same scenes once via the configured deployment entry and once with the supplied policy and checks the binding layouts, emitted entries and four rendered outputs. GPU scene storage remains spatial. Metal training compares the actual source and grid across interventions.

The named NEON checkpoint applies at frame placement and on named row graphs. [The row entry](../pixelflow-codegen/src/pipeline.rs) narrows that overlay for anonymous producers while keeping their selected coefficients, proposal ranks and callbacks. A custom all-row table installed with `with_interactions` retains its scope. `PF_PATH_AUDIT=1` prints the 512-bit source query and selected rows alongside the physical offers and winners. The query is a lossy sketch and must never act as a cache identity.

See the [frame policy experiment](results/2026-12-24-frame-policy.md) for the selector ablation, saturation of the source sketch and the separate shader controls.

## Local policy on the CPU frame path

The opt-in `PF_FRAME_POLICY` entry also accepts a
[local checkpoint](../pixelflow-codegen/src/dag_attention/local.rs).
The existing global format still works. A local checkpoint installs
a sparse GF(2) selector on the same model. It reads ordered operand paths
from [a borrowed probe](../pixelflow-search/src/egraph/decision/focus.rs).
The caller supplies the node at the actual decision. Physical prices can
differ for two [storage offers](../pixelflow-search/src/egraph/extract/storage.rs)
in one root. A [matched reduction](../pixelflow-search/src/egraph/fold_rules.rs)
and [allocated values](../pixelflow-codegen/src/emit/regalloc/local.rs)
have their own probes. The allocator keeps a compact producer index for the
selected machine instructions while focus is enabled. Its live prices still
depend on the current register state.

Other rows inherit a model from the enclosing frame, producer, tile, row,
definition or emission root. This path leaves legal matches, the packed
proposal rank table, the shared extractor and emission in place. Arbitrary
focus callbacks bypass model-blind saturation caches. The application
limit applies to each saturation. `PF_PATH_AUDIT=1` reports local search
termination, observed gate evaluations for selected scopes, physical
offers and tables. A checked gate can be false and an offered rewrite
can lose at extraction. Compare actual bound work and runtime as described
in the [Rime experiment](results/2026-12-24-local-attention.md).
