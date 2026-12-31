# PixelFlow module map

Start with [Denotation](DENOTATION.md) for the meaning of an expression and the [master plan](MASTER_PLAN.md) for how the stages fit together. The links below open the contract beside the code. Each note identifies the API, invariants, tests, neighboring modules and outstanding gaps. The [path audit](COMPILER_PATHS.md) follows cases where the same request takes different routes.

## Follow one request

| Question | Follow these handoffs |
| --- | --- |
| How is a contraction scheduled? | [Algebra and layout](../pixelflow/src/ir/contraction.rs) → [grouping](../pixelflow/src/search/contraction.rs) or [packed plans](../pixelflow/src/search/contraction/rows.rs) → [execution](../pixelflow/src/codegen/intent.md#contractions) |
| Where does a function become an executable kernel? | [Front end](#language-and-construction) → [immutable expression](../pixelflow/intent.md) → [search](#equivalence-and-cost) → [scoped program](../pixelflow/src/codegen/program/intent.md) → [target](#computation-backends) |
| Why did a repeated scene recompile or a plane miss? | [Scene](../pixelflow-graphics/src/render/intent.md) → [lattice](../pixelflow/src/lattice/intent.md) → [saturation and extraction](../pixelflow/intent.md) → [code and binding](../pixelflow/src/codegen/intent.md). Compare the input identities, extent, selected schedule and lifetime at each boundary. |
| Where does a WebGPU change go? | The [lattice adapter](../pixelflow/src/lattice/backend/intent.md) requests a result. [WebGPU codegen](../pixelflow/src/codegen/webgpu/intent.md) owns compute lowering and the device program. The [browser host](../pixelflow-runtime/src/platform/web/intent.md) supplies the imported calls and presents. A generic kernel never needs to know the WebGPU binding layout. |
| How could a rule be scored before building its replacement? | [Rule matches](../pixelflow/src/search/egraph/intent.md) → [proposed factored edits](compiler/2026-12-23-rewrite-rules-are-kernels.md) → [measurement and credit assignment](../pixelflow/intent.md). |
| Why did a measurement differ from production? | [Benchmark](../pixelflow/src/pipeline/collapse_bench/intent.md) → [selected backend](../pixelflow/intent.md) → [program scopes](../pixelflow/src/codegen/program/intent.md) → [cost and demand](../pixelflow/src/search/egraph/intent.md). Check that both paths chose the same program before comparing costs. |
| How does an input reach the screen? | [Terminal](#terminal) or [application API](../pixelflow-runtime/src/api/intent.md) → [actors](#actors-and-delivery) → [scene](#graphics-and-assets) → [frame request](../pixelflow-runtime/src/display/intent.md) → [host](#host-and-presentation) |

## Language and construction

[Language contract](language/2026-09-25-the-language-is-kernel.md) · [Front-end stages](compiler/2026-10-22-the-front-ends-stages-are-its-modules.md) · [One term, two phases](compiler/2026-12-14-one-term-two-phases.md)

| Owner | Look here for |
| --- | --- |
| [pixelflow-compiler](../pixelflow-compiler/intent.md) | Proc-macro entry points (`kernel!`, `kernel_raw!`) delegating to `pixelflow-frontend` |
| [pixelflow-frontend](../pixelflow/intent.md) | Standalone `.pf` language front end for both proc-macros and AOT compilation |
| [Parser](../pixelflow/src/frontend/parser/intent.md) | Recognition of tokens, source locations and syntax errors |
| [AST](../pixelflow/src/frontend/ast/intent.md) | Declarations, expressions, names and the vocabulary passed between stages |
| [Semantics](../pixelflow/src/frontend/sema/intent.md) | Whole-block validation, type constraints and admissible calls |
| [Lowering](../pixelflow/src/frontend/lower/intent.md) | One walk over checked entries with a construction site for each stage |
| [Macro emission](../pixelflow/src/frontend/emit/intent.md) | Rust constructors and the interface exposed to callers |
| [Stage tests](../pixelflow/src/frontend/tests/intent.md) | Internal checks at pass boundaries |
| [pixelflow-ir](../pixelflow/intent.md) | Immutable DAG, signatures, argument identity, binders, linking and spatial dependencies |

## Equivalence and cost

[Composition shares](language/2026-12-14-composition-shares.md) · [Schedule cost](compiler/2026-09-01-schedule-cost-model-denotation.md) · [Cost matrices](compiler/2026-12-22-expression-cost-is-a-matrix.md) · [Factorization](codegen/2026-10-15-a-schedule-is-a-factorization.md)

| Owner | Look here for |
| --- | --- |
| [pixelflow-search](../pixelflow/intent.md) | Optimization entry points, call boundaries, saturation reuse, traversal and placement candidates |
| [Equality graph](../pixelflow/src/search/egraph/intent.md) | Admission, congruence, budgets, extraction, sharing and demand |
| [Mathematics](../pixelflow/src/search/math/intent.md) | Meaning-preserving rules, exact literal semantics and the boundary of a proof |
| [NNUE](../pixelflow/src/search/nnue/intent.md) | Representing operations and shared subexpressions for statistical scoring |
| [Guide](../pixelflow/src/search/nnue/guide/intent.md) | Ranking rule applications within an already legal search space |
| [pixelflow-pipeline](../pixelflow/intent.md) | Measurement tools, datasets and experiments |
| [Collapse benchmark](../pixelflow/src/pipeline/collapse_bench/intent.md) | Kernel fixtures, compilation, execution and observations per run |
| [Joint timing credit](../pixelflow/intent.md) | Paired execution, sparse local queries, budget controls and training evidence |
| [Training](../pixelflow/src/pipeline/training/intent.md) | Fitting and validating model parameters offline |
| [pixelflow-ml](../pixelflow-ml/intent.md) | Harmonic feature maps and attention experiments sharing the graphics basis |

## Computation backends

[Selection as a phase](archive/plans/2026-10-08-selection-is-a-phase.md) · [ISA at startup](codegen/2026-09-22-the-isa-is-decided-at-startup.md)

| Owner | Look here for |
| --- | --- |
| [pixelflow-codegen](../pixelflow/intent.md) | Computation backend abstraction, compilation and executable artifacts |
| [Target selection](../pixelflow/src/codegen/intent.md) | Common scheduling, target-specific implementations, JIT and AOT linkage |
| [Program](../pixelflow/src/codegen/program/intent.md) | Definition ownership, scope nesting and memory layout |
| [Guards](../pixelflow/src/codegen/guards/intent.md) | Which control paths demand a use of a value |
| [ISA](../pixelflow/src/codegen/isa/intent.md) | Detecting admissible CPU instruction sets for the running process |
| [Linker](../pixelflow/src/codegen/linker/intent.md) | `v1alpha1` KernelRef ABI, wire IR codec, static/dynamic linking, and native object emission/loading |
| [Resident code](../pixelflow/src/codegen/linker/resident/intent.md) | Resolve closed calls against the exact emitted implementations |
| [Native emission](../pixelflow/src/codegen/emit/intent.md) | Selecting CPU operations and emitting executable code |
| [Register allocation](../pixelflow/src/codegen/emit/regalloc/intent.md) | Live ranges, physical locations, spills and reloads |
| [Metal](../pixelflow/src/codegen/metal/intent.md) | Metal shaders, pipeline resources and dispatch |
| [Web artifacts](../pixelflow/src/codegen/web/intent.md) | SIMD128 and shader exports, portable artifacts and their calling convention |
| [WebGPU](../pixelflow/src/codegen/webgpu/intent.md) | WGSL compute or fragment programs, resource bindings, staging and device submission |

## Lattice evaluation

[Application and linking](language/2026-09-09-composition-is-linking.md) · [Finite domains](DENOTATION.md#5-the-lattice-and-evaluation)

| Owner | Look here for |
| --- | --- |
| [pixelflow-core](../pixelflow-core/intent.md) | Public kernel operations and how a finite demand becomes a result |
| [Lattice](../pixelflow/src/lattice/intent.md) | Extent, regions, manifold binding, materialized planes and cache lifetime |
| [Backend adapters](../pixelflow/src/lattice/backend/intent.md) | CPU and GPU placement, result shape and stages required for a pull |
| [Raster](../pixelflow/src/raster/intent.md) | Disjoint CPU work partitions, worker ownership and synchronous completion |

## Graphics and assets

[Scene composition](../pixelflow-graphics/README.md#compose-a-scene) · [Text and artwork](MASTER_PLAN.md#vector-artwork-and-text)

| Owner | Look here for |
| --- | --- |
| [pixelflow-graphics](../pixelflow-graphics/intent.md) | Colour fields, coverage and the interface from artwork to scenes |
| [Components](../pixelflow-graphics/src/components/intent.md) | Mapping private source modules to public graphics exports |
| [Vector](../pixelflow-graphics/src/vector/intent.md) | Oriented contours, winding and fractional coverage |
| [Fonts](../pixelflow-graphics/src/fonts/intent.md) | Face and glyph identity, layout, text kernels and reusable glyph artifacts |
| [UI](../pixelflow-graphics/src/ui/intent.md) | Colour, interaction and labels in a common coordinate system |
| [Render](../pixelflow-graphics/src/render/intent.md) | Scene contracts, specialization, coverage, byte packing and placement |
| [Linked presentation](../pixelflow-graphics/src/render/contract/archive/surface/intent.md) | Binding a prepared surface to a raster frame |
| [Renderer actor](../pixelflow-graphics/src/render/renderer/intent.md) | Accepting owned frames, rendering a bound scene and handing off completion |
| [Image comparisons](../pixelflow-graphics/tests/common/intent.md) | Shared RGB verification for integration fixtures |
| [pixelflow-svg](../pixelflow-svg/intent.md) | Compile-time SVG inclusion, frozen layers and linked producers |

## Actors and delivery

| Owner | Look here for |
| --- | --- |
| [actor-scheduler](../actor-scheduler/intent.md) | Bounded mailboxes, actor scheduling, waking and shutdown |
| [Reusable actors](../actor-scheduler/src/actors/intent.md) | General actors independent of the application protocol |
| [actor-scheduler-macros](../actor-scheduler-macros/intent.md) | Deriving typed message and actor plumbing |
| [pixelflow-runtime](../pixelflow-runtime/intent.md) | Coordinating application demand with a display or audio pull |
| [Application API](../pixelflow-runtime/src/api/intent.md) | Public messages and registration |
| [Launch](../pixelflow-runtime/src/engine_troupe/launch/intent.md) | Connecting the actors and completion paths for the selected host |
| [Runtime testing](../pixelflow-runtime/src/testing/intent.md) | Exercising ownership and protocol behavior without a live driver |

## Host and presentation

| Owner | Look here for |
| --- | --- |
| [Display](../pixelflow-runtime/src/display/intent.md) | Refresh, drawable geometry, generations and frame ownership |
| [Driver names](../pixelflow-runtime/src/display/drivers/intent.md) | Cocoa selection and the concrete Metal display actor alias |
| [Platform](../pixelflow-runtime/src/platform/intent.md) | Common host interface and platform selection |
| [Linux](../pixelflow-runtime/src/platform/linux/intent.md) | X11 events, host windows and audio |
| [macOS](../pixelflow-runtime/src/platform/macos/intent.md) | AppKit, platform surfaces and native audio |
| [Web](../pixelflow-runtime/src/platform/web/intent.md) | DOM input, WASI workers, browser imports and canvas presentation |
| [Audio backend](../pixelflow-runtime/src/audio/backend/intent.md) | Device preparation, callback ownership and worklet pulls |
| [Foldlight native](../pixelflow-runtime/examples/foldlight/native/intent.md) | Desktop example entry and lifecycle |
| [Foldlight web](../pixelflow-runtime/examples/foldlight/web/intent.md) | Page and guest entry for the same application |

## Terminal

| Owner | Look here for |
| --- | --- |
| [core-term](../core-term/intent.md) | Connecting terminal state, I/O and the graphics cell grid |
| [I/O](../core-term/src/io/intent.md) | PTY ownership and OS-facing operations |
| [Event monitor](../core-term/src/io/event_monitor_actor/intent.md) | Routing readiness, incoming bytes and outbound writes between actors |
| [ANSI](../core-term/src/ansi/intent.md) | Recognizing a stream split across arbitrary reads |
| [Terminal state](../core-term/src/term/intent.md) | Screen, input vocabulary and state transitions |
| [Emulator](../core-term/src/term/emulator/intent.md) | Applying actions to the grid, cursor and modes |
| [Test support](../core-term/tests/support/intent.md) | Observing the terminal through integration fixtures |

## Repository tooling

[Intent format](process/2026-10-15-intent-lives-with-the-module.md) · [Style](process/STYLE.md)

| Owner | Look here for |
| --- | --- |
| [xtask](../xtask/intent.md) | ISA test matrix, application bundling and launch diagnostics |
| [pfc](../pixelflow/intent.md) | Standalone `.pf` AOT compiler CLI emitting `.o`, `.dylib`, and `.so` artifacts |

## Keeping the map current

When adding a workspace member or a `mod.rs`, write its `intent.md` beside the manifest or module, link it from this page and connect it to its parent and collaborators. Include the source that owns the contract and a check that would catch a violation. Run [the intent check](../scripts/check-intent.sh) to catch missing notes and broken paths. Human review still has to establish whether a claim matches the code.

- [IR](../pixelflow/src/ir/intent.md)

- [Search](../pixelflow/src/search/intent.md)

- [Frontend](../pixelflow/src/frontend/intent.md)

- [Pipeline](../pixelflow/src/pipeline/intent.md)

- [Internal compiler tests](../pixelflow/src/tests/intent.md)
