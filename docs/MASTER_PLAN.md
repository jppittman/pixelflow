# PixelFlow master plan

**Status:** Proposed

**Created:** 2026-12-14

**Verified against:** `fd54ad5991b20a984976df41cbbbaa347201eb0a` and the local worktree on 2026-12-14.

**Write a function once. Use its algebra to discover equivalent programs, its
arguments to discover reusable work, and the target machine to decide how to
execute it.** The open research question is how often measurements can improve
those decisions enough to pay for the search.

This is a map of the implementation and a proposed research direction.
[DENOTATION](DENOTATION.md) defines the contract. The [documentation index](README.md)
links the decision records. The [module map](MODULES.md) links each contract to its implementation.
The [path audit](COMPILER_PATHS.md) follows entry points that should share decisions.
Linear tracks work and priorities. **Local** below means the implementation was
visible in the working tree and may be absent from the pinned commit. Those links
refer to the checkout containing the experiments.

## Follow one expression through the system

Consider `f(a, b, c) = exp(a) * b + c`. A shader can use it three ways on the
same 1920 × 1080 lattice. Let `t` be a uniform supplied at each invocation.

| Application | What the exponential reads | Estimated evaluations per invocation |
|---|---|---:|
| `f(Y, X, t)` | Row | 1,080 |
| `f(X, Y, t)` | Column inside the row loop | 2,073,600 |
| `f(t, X, Y)` | Uniform | 1 |

These are [extraction weights](../pixelflow-ir/src/variance.rs) for the row-major
traversal. They count scalar samples. Actual instruction counts also depend on
SIMD width, guards and how the renderer splits a frame into calls. A column-only
expression can repeat across rows because this schedule stores no column table.

The distinction matters twice. **Extraction** can choose algebra that moves
expensive work into the row. **Code generation** places the chosen work in
the outermost scope that supplies its inputs. The [factorization ruling](DENOTATION.md#7-variance-is-factorization-the-schedule-is-a-factorization-of-the-domain)
connects those two decisions.

| Stage | What happens | Where to look |
|---|---|---|
| Describe | `kernel!` parses, checks and lowers a function. A fully available entry can undergo shape-free optimization at macro expansion. Kernel arguments defer composition to the host. | [Language plan](language/2026-09-25-the-language-is-kernel.md), [host emission](../pixelflow-compiler/src/emit/host.rs), [optimization tiers](../pixelflow-search/src/saturate_pass.rs) |
| Compose | Substitution binds coordinates. A uniform stays fixed for one call. A reduction introduces a bound index. A named reference can remain a separate optimization unit. | [Application laws](DENOTATION.md#2-application-names-and-parameters), [Kernel](../pixelflow-ir/src/kernel.rs), [composition and linking](language/2026-09-09-composition-is-linking.md) |
| Discover | Equality saturation adds equivalent forms under deterministic limits. A budget can end the search before a fixpoint. | [Rules](../pixelflow-search/src/math/), [saturation](../pixelflow-search/src/egraph/saturate.rs), [budget tests](../pixelflow-search/tests/production_budget_determinism.rs) |
| Choose | The extractor prices candidate operations by latency and evaluation count. It compares tree and sharing-aware candidates under a common DAG price. If the shared pass exhausts its memory budget, the tree result survives. Neither greedy pass guarantees a global minimum. | [Optimizer](../pixelflow-search/src/egraph/optimizer.rs), [extract_dag_over](../pixelflow-search/src/egraph/extract.rs), [cost table](../pixelflow-search/src/egraph/cost.rs) |
| Schedule | CPU codegen factors the traversal into rows, batches and lanes. Variance places work across these and user folds. Sibling selects on the same mask share [guard paths](../pixelflow-codegen/src/guards/intent.md). Distinct sibling masks can guard shared work with a [demand union](../pixelflow-codegen/src/program/demand.rs). | [Schedule proposal](codegen/2026-10-15-a-schedule-is-a-factorization.md), [traversal](../pixelflow-codegen/src/program/lattice.rs), [scopes](../pixelflow-codegen/src/program/scopes.rs), [ownership](../pixelflow-codegen/src/program/ownership.rs) |
| Execute | Compile at an extent, bind buffers and uniforms, then collapse into output storage. The graphics layer chooses the pixel format. The runtime arranges frame requests and presentation. | [Lattice](../pixelflow-core/src/lattice/mod.rs), [manifold](../pixelflow-core/src/lattice/manifold.rs), [scene](../pixelflow-graphics/src/render/scene.rs), [presentation](runtime/2026-12-11-zero-copy-presentation.md) |

## What gets reused

The CPU runtime already **saturates once per structure and extracts for the
requested lattice**. There are two cache lookups at different stages. Threads
that miss together each do the work, and the first result is kept.

```text
kernel + extent ── CPU JIT cache hit ───────────────────────────► bind and run
       │ miss
       ▼
canonicalize each optimization unit
       │
       ├── saturation cache hit ──► frozen graph ──┐
       └── miss ──► bounded saturation ──► freeze ─┘
                                                   ▼
                            extract for extent → link → emit → cache code
```

- The [saturation cache](../pixelflow-search/src/runtime.rs) keys on canonical
  structure and [saturation configuration](../pixelflow-search/src/egraph/optimizer.rs).
  It retains the frozen graph, candidates and dependency index. The lattice and
  extraction prices stay out of this key. Guided search can change the graph
  and needs its own identity before it can safely participate in that cache.
- A [frame request](../pixelflow-runtime/src/display/messages.rs) ties
  drawable geometry to its generation. The [window keeper](../pixelflow-runtime/src/display/window_keeper.rs)
  waits for demand before allocating the latest pool. Applications can
  defer size-dependent compilation until a frame is requested.
- [Input](../pixelflow-runtime/src/input.rs) shares a semantic button vocabulary
  across the Cocoa, X11 and web adapters. Only those adapters interpret native
  button numbers. The [engine](../pixelflow-runtime/src/engine_core.rs) relays
  typed input to the application; scrolling stays a separate event.
- **Local.** [Audio](../pixelflow-runtime/src/audio.rs) pulls one-row
  rectangles through the same [bound manifold](../pixelflow-core/src/lattice/manifold.rs)
  traversal as graphics. Known region shapes can be compiled before demand.
  An exact whole-sample [X period](../pixelflow-ir/src/kernel.rs) permits
  integer wraparound. Small cycles become discrete manifolds whose kernels
  use the same traversal as live fields.
  Sampled loops use a row per second. The [resampling field](../pixelflow-core/src/lattice/manifold.rs)
  keeps the source tap and fractional phase separate. [Periodic pulls](../pixelflow-core/src/lattice/backend/cpu.rs)
  use the existing raster fill for partial rows and cycle boundaries.
  Crossfade windows pull complementary gain fields on the same clock.
  A replacement received during a fade starts on its end sample.
  An [audio window](../pixelflow-runtime/src/audio.rs) receives bound sounds
  through an ordered SPSC port. Each device pull snapshots pending presentations
  per window. The latest one establishes a new origin on the sample clock.
  Windows mix in creation order. An active overlay scales the accumulated
  samples by its local gain before adding its own field. Even a silent overlay
  can attenuate earlier windows. Expired overlays leave the mix unchanged.
  Multiple windows can traverse one prepared field at independent offsets.
  The [time domain](../pixelflow-runtime/src/audio/domain.rs) becomes a
  half-open sample range at device preparation. Each pull clips to that
  range before wrapping the kernel's phase. [Native playback](../pixelflow-runtime/src/audio/device.rs)
  prepares at the sample rate of the selected platform sink. The
  [browser worklet](../pixelflow-runtime/src/audio/backend/worklet.rs)
  pulls from its prepared mixer. See [audio ownership](../pixelflow-runtime/src/audio/backend/intent.md).
- [Schedule parameters](language/2026-12-23-schedule-parameters.md) separate compilation,
  scheduling at setup or resize, and execution. The compiler must keep
  counts symbolic until scheduling. Frame arguments cannot change the
  selected plan or supply loop bounds.
- The current [CPU JIT cache](../pixelflow-codegen/src/jit_cache.rs) includes extent
  and optimization boundaries. A resize can reuse saturation if the structure
  survives. Baking new constants or changing a buffer declaration can change
  that structure. Updating a frame uniform reuses the program.
- A [named unit](../pixelflow-ir/src/passes/lift.rs) can be optimized once and
  linked at several sites. That saves search work and limits which rewrites
  can cross the boundary. [The unit tests](../pixelflow-core/tests/units_past_the_class_limit.rs)
  exercise a program large enough for this distinction to matter.

**Local.** [KernelFn](../pixelflow-core/src/kernel_fn.rs) separates function
arity from traversal dimensions. A host function of N fields receives actual
expressions before analysis. Its tests use the exponential above and a fold
index. The final screen lattice still has two axes. A reusable named body
extracted before linking presents a different question. Would two callers
benefit from different extractions of that body at the *same* extent?

## A shaded pixel exercises the whole design

[Chrome Sphere](../pixelflow-runtime/examples/chrome_sphere.rs) is the small
reference. A ray hits a sphere or misses it. The two paths sample different
worlds. [Hit::select](../pixelflow-graphics/src/scene3d.rs) keeps the choice
over the entire color. The [packer](../pixelflow-graphics/src/render/packed.rs)
packs the leaves and emits one word-valued conditional. The
[pixel type](../pixelflow-graphics/src/render/color.rs) owns byte order.

**Design goal.** [Every material has an origin](graphics/2026-12-15-every-material-has-an-origin.md)
revisits `Surface` and `PathJet`. A caller should be able to place and
occlude an interactive material once, with the same coordinates and
choices governing both its appearance and its response to input.

**Implemented.** The [slider](../pixelflow-compiler/tests/slider.rs) exercises
[flat real products](language/2026-12-15-product-types.md) through CPU
collapse. `pub fn slider() -> Contact` returns a `RecordKernel<Contact>`.
[Entry calls](../pixelflow-compiler/tests/entry_calls.rs) compose fields
inside one `kernel!` block. Only the outer call declares uniforms. Place
the returned contact with `.at` and choose it with one mask. Project
`Contact::VOLUME` before compile to request one field or after collapse
to reuse its plane. The CPU runs one scalar program per distinct output
with one argument snapshot. Fused traversal, mixed sorts and whole-record
device tables remain proposed.

**Menus.** A [surface](../pixelflow-graphics/src/ui/) pairs a whole
`Rgba` with a `RecordKernel<Reply>`. A single `.at` or `.select` places
or chooses both in `kernel!`. A frame demands color. A pointer batch
demands a [CPU collapse](../pixelflow-graphics/src/ui/input.rs) of the
reply at those positions. The application folds occurrences into state
and actions. A [catalog](../pixelflow-graphics/src/ui/catalog.rs) gives one
ordered page of alternatives for both layout and keyboard selection. Its
discrete choice values are decoded after collapse. See the [menu example](../pixelflow-graphics/examples/menu.rs)
and [composition rules](../pixelflow-graphics/README.md#menus-and-huds).

[Color composition](../pixelflow-graphics/README.md#compose-a-scene) is
shared by 2-D and 3-D scenes. A fractional SDF hit mixes channels. Each input
projects its choices independently before the blend. This keeps the compiler
from receiving a copy of the blend for every pair of leaves.
A surface selects the finished material or the background using its
conservative support. The [runtime search](../pixelflow-search/src/runtime/alternatives.rs)
offers guards around shared work in nested priority chains. Extraction
prices the original and guarded forms. A second optimization recognizes
the ordered union guarding that use of the chain. A separate reader can
still benefit from factoring the same body. CPU scheduling respects the
selected form. The [Foldlight sky](../pixelflow-runtime/examples/foldlight/sky.rs)
is written as ordinary scalar fields. The [materialization pass](../pixelflow-core/src/lattice/materialize.rs)
in `compile_scene` discovers its three channels and caches them together.
The level label stays live. The compiler
elaborates library literals through Rust `From` implementations. Graphics
owns their color meaning. The renderer quantizes once at the output.

On the CPU, a SIMD batch runs the true arm if any lane wants it, the false
arm if any lane wants that one, then selects per lane. Shared computations
belong to the lowest common ancestor of their consumers. An empty arm needs
no branch. See the [conditional ruling](language/2026-10-15-kernels-evaluate-kernels.md)
and [block layout](../pixelflow-codegen/src/program/layout.rs).
The predicate itself still costs work. A cheap enclosing test can spare a
batch the cost of evaluating a more expensive predicate inside it.

**Local.** [Foldlight](../pixelflow-runtime/examples/foldlight.rs) connects
three experiments that can be evaluated independently.

1. [Procedural artwork](../pixelflow-runtime/examples/foldlight/art.rs) uses
   [SDF composition](../pixelflow-graphics/src/sdf.rs) to derive conservative
   bounds from the reach of fills, strokes and glows. These bounds supply
   ordinary guards. [Lighting](../pixelflow-graphics/src/lighting.rs) evaluates
   low-order spherical harmonics for diffuse fill. Moonlight intersects
   the cat's plane and samples the same silhouette used to paint it.
   Contact darkening approximates ambient occlusion with distance to that
   contour. See the [Foldlight measurements](results/2026-12-14-foldlight.md).
2. The [lattice backend](../pixelflow-core/src/lattice/backend/mod.rs) selects CPU
   or Metal for native compilation. Both use the runtime optimizer.
   CPU bake compiles the field and calls `collapse`. Owned tables and borrowed ranges use the same `Lattice::from_buffer(range, out).collapse(&program)` traversal.
   Bake, collapse and `Scene::render` compute on the calling thread. The renderer divides a frame into contiguous bands for several workers, and each band recovers global lattice coordinates at its row boundaries. Metal owns its dispatch independently.
   Native and WASI share the [Manifold](../pixelflow-core/src/lattice/manifold.rs)
   region compiler, table directory and index ranges. The WASI JIT emits
   SIMD128 entries with a sample origin and output pitch.
   Native CPU, SIMD128, WGSL and Metal share [scheduling](../pixelflow-codegen/src/schedule.rs)
   and [instruction selection](../pixelflow-codegen/src/selection.rs).
   The schedule owns the guarded work of each select. Native targets allocate
   physical registers and Wasm reuses typed locals. The [GPU selector](../pixelflow-codegen/src/shader.rs)
   emits one scalar sample with typed arithmetic, branch scopes and reductions.
   [WGSL](../pixelflow-codegen/src/wgsl.rs) wraps it in a fragment entry point.
   [Metal](../pixelflow-codegen/src/metal/mod.rs) wraps it in a compute grid
   with optional vertical runs, tile arguments and plane or texture stores.
   Expression extraction shares a CPU-oriented prior. Each backend prices the resulting traversal candidates separately.
   The local [Foldlight browser build](../pixelflow-runtime/examples/foldlight/web/README.md)
   extracts one row expression for both renderers. The [scene image](../pixelflow-core/src/lattice/manifold/image.rs)
   stores it alongside the tile plan and deferred producers. The exporter emits
   [WGSL](../pixelflow-codegen/src/wgsl.rs) from the same expression.
   The WASI JIT specializes SIMD128 loops at load time.
3. [Transducers](../actor-scheduler/src/mealy.rs) compose simulation and drawing.
   The [platform](../pixelflow-runtime/src/display/platform.rs) feeds refresh
   observations to [pacing policy](../pixelflow-runtime/src/vsync_actor.rs).
   The [offscreen benchmark](../pixelflow-runtime/examples/foldlight/bench.rs)
   separates CPU wall time, Metal wall time and GPU execution. The
   [Metal comparison](results/2026-12-15-foldlight-metal.md) also measures
   setup for fresh and repeated shader sources. The benchmark measures
   neither presented frame rate nor energy consumption.

The [WASI driver](../pixelflow-runtime/src/platform/web/mod.rs) drives the main
actor from browser callbacks (`WebWaker`) and starts the same mailboxes
on the shared run queue as native applications (`WebWorkers`). The
[browser host](../pixelflow-runtime/src/platform/web/README.md) runs scenes compiled through
`Lattice<Cpu>` or `Lattice<WebGpu>` and optional audio windows, running Foldlight
through the same EngineTroupe, simulation, draw transducer, window keeper and
coordinator. Native and WASI use the same [renderer mailboxes](../pixelflow-graphics/src/render/renderer/intent.md)
to claim bands and populate PlaneCache tiles on demand. Single-row packed frames claim contiguous spans of 1024 words, preserving global X and excluding padding. WebGPU captures
complete tables from that cache for its first upload. The browser principal submits WebGPU commands. Both platforms skip
unchanged scene bindings. An AudioWorklet pulls the shared Rust mixer at
the device rate and evaluates finite effects and repeating music as SIMD fields.
Audio sources keep their kernels and captured inputs until the device rate
is known. The browser starts a short-lived Rust worker at device open.
It returns the prepared target over an SPSC queue and wakes the principal.
The host can extract each continuous field once with `AudioScene::export`.
The build image stores linked expressions and their source signatures.
`Lattice::compile_x` binds the application's tables and uniforms, specializes
the clock and emits resident regions without repeating search. Scenes
without an image use ordinary JIT optimization. A short exact
cycle becomes a table-backed kernel. The [worklet driver](../pixelflow-runtime/src/audio/backend/worklet.rs)
links every resident shape against the shared heap before the first pull.
The mixer reads the same table directory for live and tabulated fields.
Browser graphics still use build-time specializations at a fixed extent.

## Extracting alternative traversals

**CPU and Metal pixel lattices, 2026-12-14.** [Tile search](../pixelflow-search/src/runtime/tiles.rs)
saturates a flat pointwise kernel once and freezes the extraction problem.
The full-frame extraction suggests axis periods from `floor(axis * k)`.
For a proposed period `d`, every pixel center along that axis must give
the exact bits of the integer quotient `i / d`, and `d` must divide the extent.
This check rejects rounded reciprocals that drift across a boundary.

Each candidate reuses that graph and runs ordinary extraction priced for its
inner extent. Then search substitutes the proved quotients with
outer tile indices, recomputes variance and ranks the resulting DAGs by
latency prior times evaluation counts across all tiles. The common graph
contains no tile-local equalities. The inner DP sees the smaller extent,
but it cannot yet exploit the quotient proof when choosing algebra. The
outer score omits call overhead, SIMD tails, memory locality and worker costs.

The original flat experiment is in `e5a20034`. Run the [terminal measurement](../core-term/src/terminal_app/tile_bench.rs)
with `cargo test --release -p core-term --lib terminal_tile_search -- --ignored --nocapture`.
The current version exercises application search as described below.
It uses actual terminal cells and atlas data, verifies all 1,920,000 packed
pixels per schedule against the shipping renderer, then rotates the order
over 40 frames per schedule. Historical medians in milliseconds on the development Mac
with a 200×60 terminal at 1× density were

| Traversal | 1 worker | 12 workers | Placement of ten cell gathers |
|---|---:|---:|---|
| Shipping renderer | 14.78 | 1.74 | Pixel |
| Full frame | 14.51 | 2.19 | Pixel |
| 2000×16 | 14.61 | 2.18 | Pixel |
| 10×960 | 8.63 | 1.35 | Row within strip |
| 10×16 | 7.07 | 1.15 | Tile |

The prior chose 10×16. Discovery and four extractions took 6.88 ms before
native emission. The experimental driver divides the frame into equal
worker bands, splitting tall tiles at band boundaries. Production uses
dynamic stripe assignment. Both measurements exclude scene building and
presentation. The experiment needs complete tiles and exact pixel centers. Caller
uniforms remain dynamic. The proof never substitutes their defaults, and
tile indices occupy a prefix of the uniform block. The shipping renderer at the time used the row kernel throughout.

### Inlining during extraction

In a standard build, [Kernel::at](../pixelflow-ir/src/kernel.rs) keeps
nontrivial pointwise composition as an application by default. Identity
warps and leaves simplify immediately. Open binders, folds, derivatives
and builds without the store still use substitution. This applies to the
Rust kernel combinator. Static macro lowering and Rust closures such as
`KernelFn` can still produce a flat expression directly.

[Runtime extraction](../pixelflow-search/src/runtime/tiles/applications.rs)
prices a terminal call before offering its expansion for saturation. The
caller keeps an opaque alternative. A parent may need to open to expose a
nested call. The [admission budget](../pixelflow-search/src/egraph/insert.rs)
limits how much of the reachable expansion enters the graph. Derivatives
expose their operands before differentiation. Other uses retain their names.

One job can reuse the extracted child at the same projected extent. The
[decision matrix](../pixelflow-search/src/runtime/tiles/cache_cost.rs) prices
opening, preserving names, constructing a plane and reusing an existing one.
For a group of calls the final read decision charges eliminated operations
when their last live use disappears and pays once for a shared setup.
A held application links to its selected body before emission. The call
boundary limits search. It does not introduce a native call per pixel.

[Expression cost as a matrix](compiler/2026-12-22-expression-cost-is-a-matrix.md)
maps the implemented surfaces and their limits. Repricing a schedule can
reuse the same [operation summary](../pixelflow-ir/src/operations.rs).
The [analytic separation experiment](../pixelflow-search/src/math/separation.rs)
can supply a second expression for comparison in the real algebra.
Production code still requires the applicable equivalence and sampling
contract before considering a different implementation.

Both backends request this choice for their supplied lattice through the
[shared JIT](../pixelflow-codegen/src/jit_cache.rs). The JIT pairs a
structural application key with the expanded graph for slot aliasing.
Callers with alternatives use concrete identities in the saturation cache
because their arguments can alias captured slots. Changing only the lattice
shape reuses the saturation. Live references own their definitions and the process-wide
store indexes them weakly. Automatic application names keep table
payloads on the owning kernel.

### What reaches search from a game

Run `cargo run --release -p pixelflow-pipeline --example shader_search`.
The [probe](../pixelflow-pipeline/examples/shader_search.rs) compares
ordinary extraction with eager substitution of the same inputs. At
1920×1080 on the development Mac, medians for 15 rotated single-worker
renders of the starting pose were

| Field | Held / sites | Eager | Default | Differing pixels |
|---|---:|---:|---:|---:|
| Foldlight before baking | 3 / 138 | 64.618 ms | 64.555 ms | 58, max channel delta 1 |
| Foldlight after baking | 0 / 119 | 19.219 ms | 19.229 ms | 0 |

All three held applications were the sky's ridge function. Materialization
discovers static fields on the linked graph, then restores applications
whose inputs and bodies do not cross a selected plane. Psychedelic and
the 17 scalar benchmarks had no surviving applications and produced
identical CPU code. These measurements cover a single pose and exclude
compilation, plane construction and presentation.

### Shared search and target decisions

[AOT](../pixelflow-codegen/src/aot.rs) and [JIT](../pixelflow-codegen/src/pipeline.rs)
use the same row compiler. [RowSearch](../pixelflow-search/src/runtime.rs)
shares ordinary extraction across the tiers of a single build. Product
reductions can depend on lane count and keep their own extraction.
The machine program still belongs to a particular target and extent.

The [CPU JIT cache](../pixelflow-codegen/src/jit_cache.rs) stores the
row kernel and the result of searching for a cheaper pixel traversal.
[Manifold](../pixelflow-core/src/lattice/manifold.rs) advertises the
selected band height and runs complete aligned bands with global tile indices.
CPU scene setup searches the frame extent once and prepares the complete
worker band and any short tail before dispatch. A tile that covers the
complete bands needs no row entry for them. Other regions compile on demand.
Concurrent requests share one build per shape and entry kind. Failed builds
return the error and may be retried.

Backends that capture whole tables at link time can fill independent referenced
planes concurrently. CPU row workers retain demand-driven tile publication.
Both paths preserve the projected grids and binding order.

Both packed pixel backends request the same proven alternatives through
`Backend::schedule`. The compiler compares the full frame with each legal
candidate using the target's `PixelCost`. A tie keeps the frame. The inner
expression extractor still uses the shared latency prior.

[Metal](../pixelflow-codegen/src/metal/mod.rs) can assign four consecutive
rows of one column to a thread when a proven Y partition has a height
divisible by four. Adjacent lanes write adjacent columns. Tile indices
come from the thread's global origin. The unrolled loop exposes reuse to
the Metal compiler within the thread. There is no inter-thread sharing.
Pricing counts Y-invariant expressions once per run and other expressions
four times. This estimate omits register pressure and occupancy. An initial
policy accepting X-only strips selected 48×1080 on unbaked Foldlight and
regressed from 694 to 925 µs GPU time. A column partition alone proves
no additional reuse across rows, so the vertical lowering requires Y.

### Metal schedule measurements

On a static 2000×960 terminal snapshot, both targets chose 10×16. Median
Metal GPU time fell from 303.75 to 116.75 µs and synchronous wall time
from 515.04 to 324.83 µs. Tables were resident. This excludes construction,
upload, compilation and presentation. The terminal application's normal
renderer remains CPU. The packed Metal plane and BGRA surface share the
lowering. The comparison measures the plane.

The benchmark checks all packed pixels before timing 40 alternating pairs
after four warmups. At 1920×1080 both Foldlight variants, psychedelic and
17 scalar kernels kept the frame. The scalar probes pack clamped absolute
values into one byte. Each comparison uses fixed inputs.

```sh
cargo test --release -p core-term --features metal-schedule-bench --lib terminal_tile_search -- --ignored --nocapture
cargo run --release -p pixelflow-pipeline --features metal-schedule-bench --example shader_search
```

### Other candidate traversals

Search tests complete pixel-center partitions. For unbaked Foldlight it
considered a 48-pixel strip and preferred the full frame. The separate
outlining probe recovers six table functions of two floor expressions,
checking that linking reconstructs the input first. Only that variant
exposed 80- and 64-pixel strips. The shader passes an already linearized
index to its samplers, so retaining source calls alone misses these cuts.

The [terminal probe](../core-term/src/terminal_app/tile_bench.rs) now
uses the ordinary specialized channel builder. Of eleven calls it kept
zero for the frame and ten for 10×16 cells. The winning traversal moves ten cell
gathers outside the pixel loops and leaves four atlas gathers inside.
All schedules agreed on every packed pixel at one and twelve workers.

| CPU render median, 2000×960 | 1 worker | 12 workers |
|---|---:|---:|
| Ordinary renderer before automatic scheduling (earlier run) | 14.77 ms | 1.91 ms |
| Ordinary renderer with automatic scheduling | 7.60 ms | 1.09 ms |
| Forced 10×16, equal worker bands (same run) | 7.52 ms | 1.34 ms |

The ordinary renderer assigns bands dynamically. The timings exclude
compilation, scene construction and presentation. The full comparison
driver remains available to inspect rejected schedules.

Flat search still discovers periods from one extracted spelling,
so a fused multiply-add can hide a quotient. Keep schedule-specific proofs
local to the selected domain. A target must price the traversal and
implement its launch and bindings before it can use a tiled answer.

### Adjacent columns as a product fold

For an aligned NEON row with one static reduction, the [row JIT](../pixelflow-codegen/src/jit_cache.rs)
can ask [search](../pixelflow-search/src/runtime.rs) to keep the lattice extents
symbolic through saturation. The [traversal rules](../pixelflow-search/src/egraph/traversal.rs)
group ordered samples into pairs and commute matching folds through pairing.
The resulting loop advances one index and carries a separate accumulator for
each vector. Every component still visits its samples in the original order.

Extraction prices one, two and four vectors at the requested shape, with a
heuristic for startup and shared work. The [native pipeline](../pixelflow-codegen/src/pipeline.rs)
checks placement and memory guards after scheduling. [Selection](../pixelflow-codegen/src/selection.rs)
shares definitions independent of the column binder. Dynamic bounds, nested
reductions, tails and unsupported schedules retain the ordinary traversal.
The grouping rule is specialized to ordered collection. Extending it to other
targets requires target-specific pricing and execution tests.

### Inverse images of a finite fold

The [order analysis](../pixelflow-search/src/egraph/quotient.rs) describes
a mask by its operands and a subset of less, equal and greater. Intersections
and unions require the same pair, with their order corrected when necessary.
The [fold rule](../pixelflow-search/src/egraph/fold_rules/fiber.rs)
can pull the body back to one point when equality singles out a binder.
A translation or reflection by an outer index works under a proof that
the endpoint sums remain exact. The [example](../pixelflow-core/examples/fibers.rs)
applies this law to two weighted inputs. See the [limits and timings](results/2026-12-17-inverse-images.md).

### Products of a finite demand and reduction

An ordered column can have several equivalent implementations. The scalar
cache keeps symbolic extents. [Binding a finite demand](../pixelflow-search/src/egraph/traversal/products.rs)
uses the same collection heads in a graph owned by that demand. Prime factors
generate smaller quotient domains. Reassociation discovers every composite
radix, with shared subproblems for equal quotients. A producer with a neutral
extension can also offer a padded root. No padding is introduced inside the
product. [Domain shapes](../pixelflow-search/examples/domain_shapes.rs)
measures the search separately from execution.

[Masked reductions](../pixelflow-search/src/egraph/quotient.rs) supply a proof
when a unit-stride binder is compared with the index, the values are independent
of the output and the excluded terms are the identity. The high digits settle
the order unless they coincide. The [occurrence matcher](../pixelflow-search/src/egraph/occurrences.rs)
used for expression templates separates whole groups from the residual over
three possible order relations. Its representation has constant size for
every radix. The [lattice schedule](../pixelflow-core/src/lattice/quotient.rs)
lowers each group and residual to a field with a finite fold. Floating-point
terms can regroup.

[Periodic actions](../pixelflow-core/src/lattice/quotient/action.rs)
supply another proof for exact products. If translating a source index
by b makes its exponent difference periodic in the query with period n/b,
each intermediate can forget the other query digits. The [integer
proof](../pixelflow-search/src/egraph/quotient/polynomial.rs) checks
the mixed coefficients. The same matcher cancels common occurrences.
The caller supplies the action law and the ordinary lattice tabulates
its component expressions. See [the derivation and measurements](results/2026-12-17-periodic-actions.md).

The same `Lattice::bake` decision compares setup and tabulation with direct
evaluation on native SIMD, WASI SIMD and Metal. For repeated use, request
`Lattice::prepare_product`. An unsupported field returns `Ok(None)`. Compile
and device failures remain errors. The graph, dependency order and argument
identities are shared. Only [target prices](results/2026-12-17-product-pricing.md)
and binding storage differ. Each Metal stage binds immutable outputs from
earlier stages without host readback. The [whole demand example](../pixelflow-core/examples/whole_demand.rs)
measures first use, and [choices](../pixelflow-core/examples/choices.rs) checks
prepared execution.

On [WebGPU](../pixelflow-core/src/lattice/backend/webgpu.rs), the same
layout supplies the edges of a single GPU submission. The [browser
driver](../pixelflow-runtime/src/platform/web/runtime.js) uploads fresh
inputs, dispatches each field in order and reads back the demanded plane.
See [prepared pulls](../pixelflow-runtime/src/platform/web/README.md)
and [measurements](results/2026-12-17-product-webgpu.md).

### Deferred compiler work

1. **Backend legalization.** Keep reference expansion and differentiation
   shared. Let a target policy preserve semantic sin and cos for native
   MSL emission. Keep CPU expansion, audit other transcendentals including
   atan2 separately, and guard value bounds last. Inspect emitted source
   and verify numerical tolerance before comparing timings.
2. **Measure demand pricing across targets.** Shared search now offers
   bounded FactorDemand alternatives and reprices finite choices within
   cyclic components. Compare the chosen guards and backend placement
   on representative CPU and Metal workloads.
3. **Shared demand and ownership.** Native, Wasm, Metal and WGSL share
   guard placement. [Foldlight measurements](results/2026-12-15-foldlight-demand-unions.md)
   show that [pricing extra guards](results/2026-12-15-foldlight-demand-unions.md#pricing-union-guards)
   recovers most of the cost of guarding short arithmetic chains. Keep placement,
   duplication and branch costs local to each target. Compare each change
   on the same Foldlight trace and check pixel parity.

## Three different jobs for learning

The production baseline uses a deterministic rewrite sweep and a static
latency prior. [Optimizer law 4](DENOTATION.md#8-the-optimizer-and-the-as-if-contract)
allows guidance to change cost and compile time while preserving meaning.
Each experiment needs a different comparison.

[Search decision matrices](compiler/2026-12-22-search-decision-matrices.md)
list the observations and coefficients for exploration, extraction,
calls, storage and traversal. [SearchModel](../pixelflow-search/src/egraph/decision.rs)
separates settings that affect which expressions are discovered from
prices that can be changed on a frozen graph. The
[export example](../pixelflow-search/examples/decision_rows.rs) checks
each score against its recorded inputs and weights.

| Decision | Evidence in the tree | Question to measure |
|---|---|---|
| Which rewrite should spend the next unit of search budget? | The [Guide](../pixelflow-search/src/nnue/guide/mod.rs) can score [candidates](../pixelflow-search/src/egraph/guided.rs). Production leaves it off. | At equal search budget, does it discover better executable programs often enough to repay scoring time? |
| Which equivalent program should we emit? | The earlier [NNUE extraction head](../pixelflow-search/src/nnue/factored.rs) was removed. The [shared extractor](../pixelflow-search/src/egraph/extract.rs) compares whole-root costs through the same cost function that prices alternatives. Named NEON rows can opt into signed interaction prices. | Holding the frozen graph fixed, does measured performance distinguish alternatives the analytical price ranks incorrectly? |
| How should a backend execute that program? | **Local.** [The NEON experiment](../scripts/learn_schedule.py) fits relative timings for 4, 8 and 16 pixels per iteration using features from an eight-pixel JIT image. The [AArch64 emitter](../pixelflow-codegen/src/emit/aarch64.rs) exposes the experimental choices. | With the expression fixed, does a width policy beat the default on fresh timings and on shader families excluded from fitting? |

[Rewrite rules are kernels](compiler/2026-12-23-rewrite-rules-are-kernels.md) proposes
a shared experiment for the first two questions. Derive a cheap score
from a matched edit, then test whether learning from later choices helps
the search find useful intermediate steps.

The [schedule cost proposal](compiler/2026-09-01-schedule-cost-model-denotation.md)
preserves the idea of learning a residual over analytical cost. Its opening
correction withdraws the earlier evidence for pursuing that model. Read the
[benchmark correction](compiler/2026-09-07-benchmark-correction.md) and
[claims ledger](results/2026-09-07-claims-ledger.md) before reusing a result.
The [pipeline crate](../pixelflow-pipeline/intent.md) owns measurement and
provenance. The compiler must work without the training harness.

## Decisions ahead

These are proposed experiments. Their order follows what each experiment
needs to establish.

**How far can we compose packed colors?** **Local.** [ColorCube](../pixelflow-graphics/src/render/packed.rs)
now expresses the four-byte pack in `kernel!` and permutes arguments using
[Pixel::packed_shifts](../pixelflow-graphics/src/render/pixel.rs). The
[graphics example](../pixelflow-graphics/README.md#bake-a-color-once-and-sample-it-as-a-kernel)
shows a single bake, nearest-neighbor sampling and whole-pixel selection
on CPU. Check the same round trip on Metal. Keep fractional blends before
quantization and compare against the original `Rgba` expression.

**Where should spatial boundaries come from?** Compare nested author-written
predicates with derived SDF bounds on identical Foldlight frames, including
the cost of testing the predicates. Check coverage at several scales and
when objects overlap. Compare construction time, code size and frame-time
tails before choosing a permanent graphics API.

**When does a caller change the best algebra?** Apply the same named body to
row, pixel and uniform arguments. Compare separate optimization with inlining
and with extracting a frozen body under each argument's variance. Track
cache growth as well as runtime. The [composition plan](language/2026-09-09-composition-is-linking.md)
explains which sharing is at stake.

**Which decision leaves measurable performance available?** For a fixed
corpus and target, vary discovery, extraction and scheduling separately.
Measure how much the best observed choice gains over the baseline before
training a predictor. Include repeated baseline runs to estimate noise,
held-out families to test generalization, and compile cost amortized over
the expected number of frames. The [open e-graph questions](research-problems/2026-10-15-the-egraph.md)
and [extraction judge](compiler/2026-09-08-extraction-judge-registration.md)
give starting points for separating search error from pricing error.

## Keeping this map useful

When a decision changes, update the relevant contract or module intent and
the corresponding link here. When a prototype lands, replace its local
qualification with a durable reference and refresh the verification commit.
Keep measurements with their [evidence](results/) and link the result from
the decision it informs.

## Vector artwork and text

[Vector coverage](../pixelflow-graphics/src/vector/intent.md) accepts oriented
quadratic contours. Fonts supply TrueType outlines. The [wardrobe](../pixelflow-graphics/examples/vesper_wardrobe.rs)
supplies path layers and composes gradients in local coordinates. Both use
[continuous colors](../pixelflow-graphics/src/colors.rs) before packing.
[Space](../pixelflow-graphics/src/space.rs) maps pivots forward and samples
fields through the inverse. The example shows outfit composition at rest.
Animation and the game remain separate.

## Automatic materialization in repeated scenes

At scene compilation the final packed field has a known pixel-center grid.
After linking and coordinate substitution, spatial variance says which axes
and free binders a value reads. A separate dependency analysis marks every
uniform and externally supplied buffer dynamic, propagating that mark to
its readers. A table carried by the kernel is immutable. Derivatives defer
the entire optimization until a future pass can lower them first.

The [scene schedule](../pixelflow-graphics/src/render/packed.rs) compiles a
general program and may extract a specialization for one stable argument.
The specialized program runs only when its guard matches the exact argument
bits. Both programs use the same [planner](../pixelflow-core/src/lattice/materialize.rs)
for exact pixel-center cuts. It prices distinct work removed from the
residual graph against table reads.

[Variance](../pixelflow-ir/src/variance.rs) determines the spatial
projection independently of the choice to store a value. If a coordinate
is absent, changing it leaves the result unchanged. Use one sample on
that axis in the producer and coordinate zero in its reader. The same
projection removes unused argument dependencies during application
pricing. This is the [factorization law](DENOTATION.md#7-variance-is-factorization-the-schedule-is-a-factorization-of-the-domain).

A constant needs no plane. An expensive static `f(x) + g(y)` can use
`W + H` samples. A changing binding still rules out persistent storage
unless specialization fixes it. The exact planner ranks cuts in the
linked DAG. Filtered local calls compete with exact alternatives in
extraction. Both eager capture and deferred evaluation use those same
producer recipes.

For moving local coordinates, `compile_scene_with` accepts a reconstruction
contract. Name every varying uniform and supply a reuse horizon. Other uniforms
may be captured at their defaults. Permit bilinear reconstruction on a fixed
grid or let `Automatic` infer bounded demand and spacing per site.
Only arguments the body uses need bounds and proven spacing. Search
prices sampled and exact implementations before coordinate substitution.

The [plane cache](../pixelflow-core/src/lattice/manifold/cache.rs) retains
selected producers. A CPU worker projects its region into each needed plane.
Workers evaluate footprints in private stack scratch. Unknown footprints
and projections exceeding 2048 nodes require all samples. A tile moves
from cold to started to ready. A worker encountering a started tile tries
other requested tiles first. It rechecks up to 64 deferred requests at a
time on the stack and completes any still missing before consuming them.
No reader waits for the worker that started a tile. Concurrent workers
can therefore compute the same tile. They store identical bits in
aligned atomic words and publish readiness after the final row. Only the
first publication increments the resident sample count. An acquire of the
ready flag or completed count makes the requested samples visible.

The native JIT must preserve aligned word gathers because masked lanes
can overlap unrelated fills. Producers require deterministic arithmetic
and a consistent floating-point environment. Plane addresses stay fixed
until the last reader drops its handle. Metal and export capture complete
planes up front.
A closed `Manifold` owns its table directory. Changing tables use shaped
`DiscreteParam` snapshots. This path currently recompiles at a new extent.
The [resize contract](language/2026-12-23-schedule-parameters.md#compile-schedule-execute)
requires prepared entries, including edges, and a new schedule only.

Run `cargo run --release -p pixelflow-pipeline --example static_fields`
for the 17 scalar benchmarks and the packed psychedelic field. The scores
are relative operator costs. Measured Foldlight timings require the
ignored `foldlight_backend_bench` test on a Metal device.
