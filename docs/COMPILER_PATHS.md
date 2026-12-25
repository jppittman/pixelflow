# Which compiler paths should converge?

**Source audit, 2026-12-22.** Use the [module map](MODULES.md) to find owners, [Denotation](DENOTATION.md) to check obligations and [the matrix design](compiler/2026-12-22-expression-cost-is-a-matrix.md#what-runs-today) for the implemented pricing interfaces. [Search decisions](compiler/2026-12-22-search-decision-matrices.md) documents the current matrices. The audit distinguishes implemented choices from proposals. It makes no performance claim.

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
| [Native JIT](../pixelflow-codegen/src/jit_cache.rs) and [AOT](../pixelflow-codegen/src/aot.rs) | [rows_machine](../pixelflow-codegen/src/pipeline.rs) uses [RowSearch](../pixelflow-search/src/runtime.rs), restores binding order and emits for the chosen target. | Ordinary extraction can be reused across tiers in a job. A product reduction can depend on the lane count. Machine code still depends on ISA and shape. |
| [Exact application search](../pixelflow-search/src/runtime/tiles/applications.rs) and [repeated compilation](../pixelflow-core/src/lattice/materialize.rs) | Both enter `search_with`. A definition at a projected extent can be optimized once. The linked result is measured at actual arguments. | Reconstructing from a filtered plane needs authorization. Never union the sampled read with the source as an unconditional equality. A name surviving search still links before emission. |
| [Coordinate substitution](../pixelflow-ir/src/arena.rs) and [opening or expanding named calls](../pixelflow-ir/src/passes.rs) | One postorder rebuild handles both single substitutions and successive applications. Within a pass on an append-only caller, the scratch table grows with the arena and clears just the entries written by the previous substitution. | Coordinates belong to one application. Only the storage is reusable. A named call inherits coordinates through a substitution and keeps its own binders. |
| [Site pricing](../pixelflow-search/src/runtime/tiles/work.rs) and [retained kernel summaries](../pixelflow-ir/src/operations.rs) | One binder walk and reduction expansion preserve local dependencies. A child depending on the outer index pays every outer trip. A closed child is billed independently. | Inline execution charges inner operations at the enclosing scope. Projected work is a different estimate with its own legality, storage and demand requirements. An X-only reprice of an inline fold cannot bound the value of further factoring. |
| [One packed colour](../pixelflow-graphics/src/render/contract.rs), [a repeated scene](../pixelflow-graphics/src/render/packed.rs) and [an encoded image](../pixelflow-core/src/lattice/manifold/image.rs) | All converge on [manifold programs](../pixelflow-core/src/lattice/manifold.rs) and the CPU JIT. | A single pull may need full rows. A repeated scene can prepare aligned bands and a short tail without an unused full-frame entry. Encoded instructions and data still need binding to the target. |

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

The [search optimizer](../pixelflow-search/src/egraph/optimizer.rs) now takes one [SearchModel](../pixelflow-search/src/egraph/decision.rs). Exploration prices the tier, admissible expansions and sweep order. [Extraction](../pixelflow-search/src/egraph/extract.rs) ranks members, compares tree and sharing-aware selections and prices optional external refinement. A lower score cannot create an equality or permit an unsupported operation.

[Alternating-price tests](../pixelflow-search/src/egraph/decision/tests.rs) verify that repricing can reuse a frozen graph. [Application tests](../pixelflow-search/src/runtime/tiles/applications.rs) check the other case. A new expansion changes the graph. The [trace example](../pixelflow-search/examples/decision_rows.rs) exports the inputs behind these scores and a [named table](../pixelflow-search/src/egraph/decision/coefficients.rs) to join them to the model. A remaining task for training is to pair each legal choice with its measured outcome under [reproducible budgets](../pixelflow-search/tests/production_budget_determinism.rs).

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

## Consolidate behind the existing owners

| Repeated work | Boundary and specific check |
| --- | --- |
| [Web export](../pixelflow-codegen/src/web/mod.rs), [Metal](../pixelflow-codegen/src/metal/mod.rs) and [WebGPU](../pixelflow-codegen/src/webgpu/mod.rs) each walk the expanded signature. | [Codegen](../pixelflow-codegen/src/intent.md) can produce one ordered plan for captured tables, open slots, uniform identity and lengths. Preserve per-device limits, uploads and submission. Exercise aliased slots, missing payloads, a wrong length and reordered declarations. |
| [WebGPU batch encoding](../pixelflow-codegen/src/webgpu/mod.rs) and [JavaScript decoding](../pixelflow-runtime/src/platform/web/runtime.js) describe the same protocol. | Codegen owns the computation schema and operand layout. The [browser host](../pixelflow-runtime/src/platform/web/intent.md) owns page lifetime, device objects and canvas presentation. Verify command sizes, malformed inputs, slot order and propagated errors. |
| [CPU](../pixelflow-core/src/lattice/backend/cpu.rs), [Metal](../pixelflow-core/src/lattice/backend/metal.rs) and [WebGPU](../pixelflow-core/src/lattice/backend/webgpu.rs) repeat empty, product and direct checks. [Scene adapters](../pixelflow-graphics/src/render/scene.rs) also repeat frame capture. | Put the common decision in the [lattice backend](../pixelflow-core/src/lattice/backend/intent.md) and the common immutable frame snapshot in [render](../pixelflow-graphics/src/render/intent.md). Keep device staging distinct. Prepare A then B, consume B then A, check resize, channels and failure propagation. |
| [Semantic checking](../pixelflow-compiler/src/sema/body.rs) and [lowering](../pixelflow-compiler/src/lower/walk.rs) repeat fold classification through [the same evaluator](../pixelflow-compiler/src/sema/consts.rs). | Preserve the checked bounds in the analyzed fold. Compare literal, open and shadowed names under both static and staged construction. |
| [Trajectories](../pixelflow-pipeline/src/bin/gen_r2g_trajectories.rs), [at-budget evaluation](../pixelflow-pipeline/src/bin/phase3_at_budget_eval.rs) and [bilinear evaluation](../pixelflow-pipeline/src/bin/phase3_bilinear_eval.rs) each reconstruct training overlap. | Share [split and holdout handling](../pixelflow-pipeline/src/training/split.rs) and deterministic sampling. Preserve the sealed holdout boundary. Make unlimited and zero samples explicit. Check absent training inputs, literal variants and duplicate expressions. |

Use [the module map](MODULES.md) to route changes. A change to cost should be testable by varying a coefficient while holding the expression and legal candidates fixed. A change to correctness needs a proof or a failing contract test.
