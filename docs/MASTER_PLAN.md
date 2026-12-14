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
links the decision records. Each crate's `intent.md` describes its responsibilities.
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
| Schedule | CPU codegen factors the traversal into rows, batches and lanes. Variance places work across these and user folds. Arm ownership determines which work a conditional can skip. | [Schedule proposal](codegen/2026-10-15-a-schedule-is-a-factorization.md), [traversal](../pixelflow-codegen/src/program/lattice.rs), [scopes](../pixelflow-codegen/src/program/scopes.rs), [ownership](../pixelflow-codegen/src/program/ownership.rs) |
| Execute | Compile at an extent, bind buffers and uniforms, then collapse into output storage. The graphics layer chooses the pixel format. The runtime arranges frame requests and presentation. | [Lattice](../pixelflow-core/src/lattice/mod.rs), [manifold](../pixelflow-core/src/lattice/manifold.rs), [scene](../pixelflow-graphics/src/render/scene.rs), [presentation](runtime/2026-12-11-zero-copy-presentation.md) |

## What gets reused

The CPU runtime already **saturates once per structure and extracts for the
requested lattice**. There are two cache lookups at different stages.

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
- The [CPU JIT cache](../pixelflow-codegen/src/jit_cache.rs) includes extent
  and optimization boundaries. A resize can reuse saturation if the structure
  survives. Baking new constants or changing a buffer declaration can change
  that structure. Updating a bound uniform reuses the program.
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

[Color composition](../pixelflow-graphics/README.md#compose-a-scene) is
shared by 2-D and 3-D scenes. A fractional SDF hit mixes channels.
A surface selects the finished material or the background using its
conservative support. The CPU [demand pass](../pixelflow-codegen/src/program/demand.rs)
factors a root chain of selects before traversal. When the first and a
later hit share per-pixel work unused by the masks and final fallback,
their enclosing guard is the union of all hit masks. The inner selects
retain first-match priority. This is one restricted case of backward
demand analysis. Metal still sees the original choices. The [Foldlight sky](../pixelflow-runtime/examples/foldlight/sky.rs)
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
   low-order spherical harmonics and approximates visibility from local blockers.
2. The [lattice backend](../pixelflow-core/src/lattice/backend.rs) selects CPU
   or Metal. Both use the runtime optimizer. [Metal](../pixelflow-codegen/src/metal/mod.rs)
   emits a per-thread shader, with a separate pipeline and surface path.
   Sharing extraction also means sharing its current CPU-oriented pricing.
3. [Transducers](../actor-scheduler/src/mealy.rs) compose simulation and drawing.
   The [platform](../pixelflow-runtime/src/display/platform.rs) feeds refresh
   observations to [pacing policy](../pixelflow-runtime/src/vsync_actor.rs).
   The [offscreen benchmark](../pixelflow-runtime/examples/foldlight/bench.rs)
   separates CPU wall time, Metal wall time and GPU execution. It measures
   neither presented frame rate nor energy consumption.

## Extracting alternative traversals

**Experiment, 2026-12-14.** [Tile search](../pixelflow-search/src/runtime/tiles.rs)
saturates a flat pointwise kernel once and freezes the extraction problem.
The full-frame extraction suggests axis periods from `floor(axis * k)`.
For a proposed period `d`, every pixel center along that axis must give
the exact bits of the integer quotient `i / d`, and `d` must divide the extent.
This check rejects rounded reciprocals that drift across a boundary.

Each candidate reuses that graph and runs ordinary extraction priced for its
inner extent. Then the experiment substitutes the proved quotients with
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
over 40 frames per schedule. Medians in milliseconds on the development Mac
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
presentation. The experiment needs complete tiles, exact pixel centers and
fixed inputs apart from buffers. The shipping renderer is unchanged.

### Inlining during extraction

The [application experiment](../pixelflow-search/src/runtime/tiles/applications.rs)
starts with a named, buffer-backed function for each cell channel. Its two
arguments are logical coordinates. It checks the values of these arguments
at pixel centers before choosing any algebra. It currently recognizes
complete, equal-width runs whose values are the integer tile indices.

For every application, the caller graph unions a reference to the closed
composite with its expansion. This equality holds for every schedule. There
is one caller saturation. Each schedule gets a private copy of the frozen
graph with projected reference variance. Child kernels use the runtime's
separate saturation cache. Within this search, a table keyed by child,
tile and argument dependencies holds the selected body, its projected
variance and its estimated work. The estimate charges for the arguments
and the child. It can overcount shared argument work at decision time.
Ranking the linked DAG counts shared nodes once.

Holding a reference postpones expansion until linking. It does not emit
a machine call. The search currently accepts one level of two-coordinate
applications with static geometry. Both alternatives consume graph space,
even when a large child would be better left opaque. General N-ary calls,
nested scheduling and a persistent cache of child prices remain open.

On the same terminal workload, extraction inlined all ten reads for the
frame and 2000×16 strips, and retained all ten for 10×960 strips and 10×16
cells. It picked cells. The measured search took 8.85 ms before native
emission. Shipping versus cells took 14.77 versus 7.63 ms with one worker
and 1.72 versus 1.19 ms with twelve. These timings compare traversals,
not the incremental effect of inlining alone.

## Three different jobs for learning

The production baseline uses a deterministic rewrite sweep and a static
latency prior. [Optimizer law 4](DENOTATION.md#8-the-optimizer-and-the-as-if-contract)
allows guidance to change cost and compile time while preserving meaning.
Each experiment needs a different comparison.

| Decision | Evidence in the tree | Question to measure |
|---|---|---|
| Which rewrite should spend the next unit of search budget? | The [Guide](../pixelflow-search/src/nnue/guide/mod.rs) can score [candidates](../pixelflow-search/src/egraph/guided.rs). Production leaves it off. | At equal search budget, does it discover better executable programs often enough to repay scoring time? |
| Which equivalent program should we emit? | The earlier [NNUE extraction head](../pixelflow-search/src/nnue/factored.rs) was removed. The [Reranker interface](../pixelflow-search/src/egraph/extract.rs) can score whole selections. There is no production learned reranker. | Holding the frozen graph fixed, does measured performance distinguish alternatives the analytical price ranks incorrectly? |
| How should a backend execute that program? | **Local.** [The NEON experiment](../scripts/learn_schedule.py) fits relative timings for 4, 8 and 16 pixels per iteration using features from an eight-pixel JIT image. The [AArch64 emitter](../pixelflow-codegen/src/emit/aarch64.rs) exposes the experimental choices. | With the expression fixed, does a width policy beat the default on fresh timings and on shader families excluded from fitting? |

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

## Automatic materialization in repeated scenes

At scene compilation the final packed field has a known pixel-center grid.
After linking and coordinate substitution, spatial variance says which axes
and free binders a value reads. A separate dependency analysis marks every
uniform and externally supplied buffer dynamic, propagating that mark to
its readers. A table carried by the kernel is immutable. Derivatives defer
the entire optimization until a future pass can lower them first.

Consider expensive two-dimensional scalar expressions feeding dynamic
consumers, or the root of a static scalar field. Rank by distinct operator
cost. Try prefixes of that ranking and count what actually disappears
from the residual DAG, charging ten times the default gather cost per
plane as an experimental margin. Reject plans outside the buffer-slot
or exact float-index budgets. The CPU builds one float atlas for the
selected planes at scene compilation. Both renderers read it on the same
grid. Resizing recompiles the scene. One-shot packing remains available.

This is a scheduling heuristic ahead of the e-graph. Branch probabilities,
amortization, backend-specific costs and caching across changes to only
some uniforms remain open. A different sampling grid would need a new
proof. Never replace a continuous function before a downstream warp.

Run `cargo run --release -p pixelflow-pipeline --example static_fields`
for the 17 scalar benchmarks and the packed psychedelic field. The scores
are relative operator costs. Measured Foldlight timings require the
ignored `foldlight_backend_bench` test on a Metal device.
