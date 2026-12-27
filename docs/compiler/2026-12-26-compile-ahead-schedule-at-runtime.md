# Compile ahead of time, schedule at run time

**2026-12-26 · Design for decision. One change is implemented (§12, step 0).**
Verified against `fae879758` (origin/main, with #1689 and #1692 merged).
The measurements in §3 were taken at `c092108f9`, before #1692.

**Revision 2, same day.** JP's direction on the first draft is recorded in
§1.1. It confirms the recommendation and sharpens three things, which are
new sections: the run-time step is a projection with a stated budget (§6),
the ABI carries what that projection reads (§7), and the release question
has a firmer answer (§13, J1).

[Compiler paths](../COMPILER_PATHS.md) · [Denotation](../DENOTATION.md) ·
[Cost is a matrix](2026-12-22-expression-cost-is-a-matrix.md) ·
[Schedule parameters](../language/2026-12-23-schedule-parameters.md) ·
[Linked CPU scenes](2026-12-24-linked-cpu-scenes.md) ·
[KernelRef ABI](2026-12-26-kernel-ref-abi.md)

## 1. The decision asked for

PixelFlow already has the target architecture, once: a
[linked CPU scene](2026-12-24-linked-cpu-scenes.md) is searched and emitted
at build, and a resize evaluates saved prices and nothing else. It has no
production caller. Everything an application actually uses goes through the
JIT, which saturates on a cache miss and re-extracts and re-emits on every
new extent.

The recommendation is to make the linked scene's shape the only shape:

> **Search happens where the whole root is visible, which is the build.
> The artifact is a closed root: code for every tier, saved prices, and the
> few decisions that genuinely depend on the extent, each as a compiled
> inequality. Run time links, evaluates those inequalities, and draws.**

Three independent judges scored three candidate architectures (§9). None of
them ranked my draft favourite first. All three proposed the same amendment,
and it is the recommendation above.

What is JP's to decide is in §13. The first of those decides whether a
shipped binary contains the compiler at all.

### 1.1 Direction received

JP, dictated, relayed by the Engineering Director:

> I want extraction at ahead of time too. I want […] AC in the ABI, and I
> want like a kind of projection at runtime. That's what the JIT is like.
> It uses the derivative information, the stuff that we derived at compile
> time, to figure out the runtime schedule dynamically. Does linking and all
> of that, and then is good to go. Should be like lightning fast.

How this document reads it. The readings are the Director's and mine, not
JP's, until he confirms them.

| Phrase | Reading | Where it lands |
|---|---|---|
| "extraction ahead of time too" | No search of any kind at run time: no saturation, no extraction, no placement search, no emission. | Already the recommendation. §6 makes it a budget. |
| "a kind of projection at runtime" | Scheduling is evaluation of data derived at bake against the actual shape and target, then linking. | §6 |
| "the derivative information" | Three things, and they turn out to be one family. §6.2 | §6.2 |
| "AC in the ABI" | Unclear from dictation. Designed for the first reading; the others are costed. | §7.3 |

## 2. Every path from a kernel to machine code

"RT" is the shared run-time chain every JIT path funnels into:

| Phase | Call site |
|---|---|
| Entry | `jit_cache::compile` `pixelflow-codegen/src/jit_cache.rs:377` → `rows` `:633` → `Cpu::compile_rows` `pipeline.rs:182` → `rows_machine` `:204` |
| Saturate | `RowSearch::select_rows` `pixelflow-search/src/runtime.rs:644` → `Program::optimize` `:930` → `Job::optimize` `:1119` → `saturated_for` `:1605` → `execute_with_definitions` `:1706` → `saturate_root` **`:1728`** |
| Extract | `Job::extract` `runtime.rs:1152` → `Optimizer::extract_over` `egraph/optimizer.rs:745` → `extract_dag_over` `egraph/extract.rs:1352` |
| Derivatives | `lower_dwrt_owned` `runtime.rs:943`, `:990`, after extraction and link |
| Schedule, emit | `RowEmitter::prepare` `pipeline.rs:673` → `emit::machine` `:451` → `load` `:193` |
| Constant folding | a saturation rule (`math/algebra.rs:1204`); runs wherever saturation runs |

| Path | Saturate | Extract | Tile and schedule | Emit | Link | Cache |
|---|---|---|---|---|---|---|
| `kernel!` | Macro expansion (`pixelflow-frontend/src/emit/host.rs:169` → `saturate_pass.rs:119`), at `LatticeShape::POINT`. **Again at first use, RT.** | Macro expansion, then RT | RT | Tokens that rebuild an `ExprArena` (`emit/arena.rs:77`). Native code: RT. | none | none at macro; RT caches |
| `kernel_raw!` | RT | RT | RT | RT | none | RT |
| `include_svg!` | Build host (`pixelflow-svg/src/lib.rs:223` → `aot.rs:131` → `rows_machine`) | Build host, one `RowSearch` for all tiers | Rows only, one artifact per producer shape | Build host, every tier | First `Svg::painting()`: `aot::link` | Bytes in the binary |
| `.pf` through `pfc` | `pfc`, **twice** (`pfc/src/main.rs:88`, then `:164`) | twice | Rows, fixed `--extent` | `pfc`, every tier | `write_object`, then `register_manifest` at load | `.o` / `.so` |
| Linked scene, bake | Build, RT with an explicit model (`archive/resize.rs:43` → `spans.rs:48`) | Frame placement (`frontier.rs:1142` → `storage::frame`), then RT | Placement; entries at 64×1 and 1×1; cover prices sealed (`spans.rs:77-118`) | Build | `SceneLibrary::link` `contract/archive.rs:74` | Manifest, text, tables |
| Linked scene, resize | **none** | none | `schedule_with` `archive.rs:125` → `spans.rs:299`: reprices the tail cover | none | `Loader::entry` | Plane pages |
| Composed `Kernel` → `Manifold::compile`, `Lattice::bake` | First use, on a saturation-cache miss | **Every JIT-cache miss: a new structure or a new extent** | RT; pixel tile `jit_cache.rs:697`; a new band shape at first collapse (`manifold.rs:900-917`) | JIT-cache miss | slot relink | process-local |
| Raw `compile_scene` | Rows via RT | Placement on **every call**, then rows | `FrameImages::pixels`, `band_cover` | miss | none | A resize is a new key: re-place, re-extract, re-emit. Saturation is reused. |
| Glyph bake | First bake of a glyph structure (`fonts/atlas.rs:176` → `Lattice::bake`) | RT | none | miss | none | atlas map plus RT caches |
| Metal, WebGPU | `Backend::compile_with_search` → the same saturation cache | same | Metal: `metal/mod.rs:424` | shader source | device | not verified |
| `PixelImage` (PFP3) | At encode (`manifold/term.rs:129`) | encode | encode | **At load**, without search (`jit_cache/archive.rs:157`, `:175` → `emit_rows` `jit_cache.rs:814`) | none | stores the selected expression |
| Extracted producers | skipped | skipped | schedule passes only | `FrameImages::extracted` `images.rs:189` | none | per entry |

No `build.rs` compiles kernels.

**The run-time saturation call.** `Job::execute_with_definitions`,
`runtime.rs:1706`, call at `:1728`. It is guarded by `SATURATION_CACHE`
(`:1569`), a process static: LRU, 256 keys or 24 MiB, keyed on canonical
bytes and the saturation configuration. The key excludes the extent and the
prices, so one saturation serves every size. A guide, mask or scheduling
callback bypasses it.

**`kernel!` output is saturated again.** The macro emits a plain arena
builder. Nothing marks it as optimized, and the run-time rule set, vocabulary
and shape differ from the macro's, so every `kernel!` kernel goes through RT
at its first compile.

**What is shared and what is parallel.**

- Shared: `rows_machine` serves the JIT and `aot::compile`.
  `extract_dag_over` serves the macro, the run time and storage placement.
- Two saturate-and-extract drivers: `Saturate::optimize`
  (`saturate_pass.rs:118`) and `Job::optimize` (`runtime.rs:1119`).
- Four artifact formats at `c092108f9`: static AOT tiers (svg),
  `.pixelflow` objects, the scene archive (`0x50465302`, `0x50465304`), and
  PFP3. #1692 removed the first.
- Three arena serializers, three load-time linkers, seven identity schemes
  at `c092108f9`. #1692 removed one serializer and one linker
  (`aot::link`, `jit_cache/linked.rs`, `read_arena`). `SceneLibrary::link`
  keeps its own format and bypasses the registry.
- About 85 public compile or optimize entry points across core, codegen,
  search and graphics. Five switches change the compiled result:
  `PIXELFLOW_ISA`, `PF_FRAME_POLICY`, `PF_COORDINATE_CLASSES`, `PF_PRICING`,
  `PF_EXPERIMENT_PIXELS`.

**What the artifacts carry.** One chosen implementation each. The
KernelRef `Contract` has an optional cost matrix
(`linker/v1alpha1.rs:914`). Three facts about it, at `fae879758`:

- It is computed from the *source* term (`CostMatrix::from_term`,
  `v1alpha1.rs:693`), not from the program that was extracted and emitted.
- Fold trips are numbers, baked at build, with a default of 32 for a
  run-time bound. It is a matrix of constants, not a polynomial.
  `call_overhead` is always 0 (`:714`).
- It has one reader since #1692: `impl LinkOracle for LinkRegistry`
  (`dynamic_link.rs:816-826`), which lets *extraction* price keeping a
  `Ref` against inlining it. That is a reader inside the search. Nothing on
  the scheduling path reads it.

The scene archive is the opposite case. It carries the saved symbolic rows
of its emitted residual and one real alternative, the two tail covers, both
linked, and `SpanPlan::schedule` reads them on every resize
(`manifold/spans.rs:299-335`). It is not a KernelRef unit.

Research's table holds. Three corrections:

1. A resize of an ordinary kernel or a raw scene re-extracts and re-emits.
   It re-saturates only under a frame policy (§3, finding 3).
2. `pfc` saturates twice in one process.
3. The linked-scene path, the only one that meets the goal, is called only
   from tests. `aot::resident` has no caller.

## 3. Measured split of a cold compile

Apple M2 Max, NEON tier, release profile, one thread, `c092108f9`. Wall
times are medians of four fresh processes. Phase shares come from macOS
`sample` at 1 ms, attributed by symbol and scaled to the unsampled median.
The machine was loaded (load average 8 to 13) throughout. No x86 tier was
measured. Entry point: `Lattice::compile_scene`, the call the game makes.

| Scene | What it is |
|---|---|
| chrome | The scene3d chrome sphere over a checker floor, 1920×1080 |
| menu | `examples/menu.rs`, a text UI, 960×480 |
| wardrobe | `examples/vesper_wardrobe`, a portrait from the game's art, 560×640 |
| wardrobe-auto | The same portrait with `Automatic { frames: 120 }`, the policy the game passes |

**Cold compile, milliseconds.**

| Phase | chrome | menu | wardrobe | wardrobe-auto |
|---|---:|---:|---:|---:|
| **Total** | **21.5** | **43.0** | **1269** | **4291** |
| Saturation | 3.5 | 4.5 | 19 | 81 |
| Shared-expression pricing, in application and tile search | 7.8 | 19.2 | – | 2386 |
| Shared-expression pricing, for captured planes | – | – | – | 1076 |
| Shared-expression pricing, on plain rows | – | – | 574 | – |
| Other extraction | 0.6 | 1.0 | 29 | 23 |
| Frame placement (`Plan::frame`) | 5.8 | 6.9 | 423 | 566 |
| Scheduling (`RowEmitter::prepare`) | 0.4 | 0.6 | 69 | 20 |
| Emission, with register allocation | 0.9 | 1.2 | 96 | 40 |
| Packing kernel and other | 2.6 | 9.5 | 59 | 99 |

On the largest scene, 81% of samples are in `extract::shared_dag_dp_pass`.
Saturation is 2%. Emission is 1%.

**Warm and resize, milliseconds.**

| | chrome | menu | wardrobe | wardrobe-auto |
|---|---:|---:|---:|---:|
| Cold | 21.5 | 43.0 | 1269 | 4291 |
| Warm: same kernel, same extent | 5.3 | 5.7 | 465 | 517 |
| Resize to a new extent | 16.8 | 36.9 | 1320 | 4935 |
| Resize back to the first extent | 5.4 | 5.7 | 419 | 505 |

Four findings:

1. **A warm compile is not free.** The JIT cache hits, but frame placement
   and scene packing rerun in full. They are over 90% of the warm samples:
   half a second for the portrait, on a cache hit.
2. **A resize costs a cold compile.** Without a policy it skips only
   saturation (one cache hit, two JIT misses).
3. **Under `Automatic`, a resize saturates again**: 18 saturation misses
   cold and 18 more on resize. The saturation cache does not serve it.
4. **Every run-time saturation stopped on the class cap**, never at
   quiescence. The portrait inserts 47,621 classes against a cap of 50,000
   and gets one iteration.

Tile selection is not separable from extraction: the tile search *is* an
extraction (`tiles::applications::search_with` → `extract_dag_over`).
The portrait's first render under `Automatic` adds 2.4 s on the raster
thread filling tables, which is execution, not compilation.

The game's own 40-second scene was not reproduced. It builds against a
different engine checkout. The in-tree portrait shows the same hot spot at
a tenth of the size.

## 4. Denotation

### The problem in plain words

An author describes a picture as a function of position and of a few
numbers that change each frame. Before the picture can be drawn the
description must be turned into machine code, and there are many correct
ways to do that. Which one is fastest depends on how many pixels there are
and on how many times each loop runs, and neither is known until the window
exists. Finding the candidates is slow. Choosing among them, once they are
known and priced, is arithmetic.

So the work divides by what it needs to know. Finding and pricing the
candidates needs the description and the processor family. Choosing needs
the window size and the loop counts. Drawing needs the numbers for this
frame. The window may change size at any time, and that must cost a choice,
never a search.

A description may be built from other descriptions. The meaning of the
whole is determined by the meaning of the parts, but the fastest code for
the whole is not: two parts may share work that neither would compute
alone.

### Nouns

| Noun | Meaning |
|---|---|
| Kernel `k` | `⟦k⟧ : D × U → T`. A function of coordinates and frame uniforms. Unchanged from [DENOTATION §1](../DENOTATION.md). |
| Target `t` | One of the ISA tiers. Fixes the price vector `w` and the instruction semantics. |
| Schedule point `s` | The values fixed for the life of a plan: the extent and every schedule parameter. `s = (W, H, N₁ … N_k)`. |
| Domain `Δ` | The set of schedule points an artifact promises to serve. A box: `W₀ ≤ W ≤ W₁`, and so on. An upper end may be unbounded. |
| Implementation `i` | Code that computes `⟦k⟧` on any lattice of extent in `Δ`, with a price `C_i : Δ → ℕ`, a polynomial in `s`. |
| Compiled kernel `𝒜` | A finite family `I` of implementations of the same kernel for the same target, and a selector `σ : Δ → I`. |
| Plan | One implementation, with its traversal fixed for one `s`. |

The meaning of a compiled kernel forgets everything but the function:

```text
μ(𝒜) = ⟦k⟧ restricted to lattices in Δ
```

`I`, `σ` and every price are absent from `μ`. That one line is why
scheduling cannot change values: a choice among members of `I` is invisible
to `μ`.

### Verbs

```text
bake     : Kernel × Δ × Target → 𝒜          the only place search or emission happens
link     : bytes → 𝒜  or a named refusal    no search, no emission
schedule : 𝒜 × Δ → Plan                     σ, evaluated
collapse : Plan × U → T^lattice             bind and run
```

`bake` is [DENOTATION §8](../DENOTATION.md)'s `P` with its shape argument
widened from one shape to a domain. "There is no tier" stays true: a bake in
a build script and a bake in the running process are one function called at
two times.

Composition stays where it is, on descriptions. `at`, `select`, arithmetic
and folds are `Kernel → Kernel` and never optimize. **There is no
composition of compiled kernels at run time in this design**, and §5.4 gives
the reason.

### Laws

| | Law | Why it holds |
|---|---|---|
| L1 | `μ(bake(f ∘ g)) ≈ μ(bake(f)) ∘ μ(bake(g))` within the documented tolerance | `μ ∘ bake = ⟦·⟧` by the optimizer's soundness, and `⟦·⟧` is a homomorphism. Composing compiled kernels and compiling the composition agree because both equal the composition of the meanings. |
| L2 | `μ(schedule(𝒜, s)) = μ(𝒜)` at `s`, for every `s ∈ Δ` | `σ` selects among members that all denote `⟦k⟧`. |
| L3 | `schedule` and `collapse` never call `bake` | By type: neither takes a `Kernel`. |
| L4 | Equal source, domain, target and compiler give equal bytes | Budgets are counts of rule applications, never wall time. Ties break by a fixed order. |
| L5 | `link` returns an artifact or names what is missing | No path from a refused link to `bake`. |
| L6 | Outside `Δ`, `schedule` is a named refusal | `Δ` is part of the artifact. |

L1 is free, and that matters. It would be a strong obligation on a link-time
operation that combined artifacts. Here it is discharged at build, by the
existing oracle tests.

L4 is stronger than what CLAUDE.md promises today, which is only that a
kernel *should* build the same on two machines. A shipped artifact needs it
as a check: bake twice, compare bytes (§12, step 3).

### Not concepts

- A compiled kernel is not a function of the extent. The extent is an
  argument of `schedule`.
- There is no "JIT path" and no "AOT path". There is `bake`, and the time
  it was called.
- A Pareto set per sub-kernel is not a concept. Alternatives exist only at
  a root, where sharing is visible (§5.4).
- The frozen e-graph is not an artifact. It is the build's scratch space.

## 5. Which decisions depend on the schedule

### 5.1 The setting

With the target fixed, contract the operation matrix once: `c = M w ∈ ℕ⁴`,
one entry per dependency row (`∅`, `X`, `Y`, `XY`). This is
`OperationMatrix::contract` (`pixelflow-ir/src/operations.rs:66`). A
traversal supplies visits `v(s)` and the price is `⟨v(s), c⟩`
(`Frequencies::contract`, `pixelflow-search/src/runtime/tiles/work.rs:121`).
With symbolic fold counts, `c` is itself a polynomial in the counts
(`SymbolicRows`).

A candidate is a pair: a form, and a way to traverse it. Its price includes
what the traversal adds: stores, reads, retained bytes, setup. So the object
to compare is the whole price of the root under each candidate:

```text
p_i(s) = ⟨v_i(s), c_i⟩ + storage_i(s)        a polynomial in s with integer coefficients
```

### 5.2 The test

Let `δ = p_i − p_j`. Candidate `j` never loses to `i` on `Δ` exactly when
`δ ≥ 0` on `Δ`.

**Theorem (corners).** If `δ` is multilinear in `s` (degree at most one in
each variable) and `Δ` is a box, then `δ ≥ 0` on `Δ` if and only if `δ ≥ 0`
at every corner of `Δ`.

*Proof.* Fix all variables but one. `δ` is affine in the remaining one, so
on an interval it is least at an end. Repeat for each variable. ∎

For an unbounded side, substitute `u = W − W₀` and so on and read off the
coefficients of `δ` in the shifted variables. All coefficients non-negative
is the same test with the far corners at infinity. One judge checked this
against `Frequencies::rows` and `::projected` (`work.rs:91-103`): with
`dS` the difference in row `S`, the shifted coefficients are
`(Σd, dX+dXY, dY+dXY, dXY)` for the projected traversal.

The test costs `2^(k+2)` evaluations for `k` schedule counts. It is exact,
and it prices what the comparison actually is: two polynomials, never a
judgement about extents "in practice".

Where it stops being exact, it stays sound, because it only ever retains
too much:

| Departure | Treatment |
|---|---|
| The same count nested in itself, or a triangular bound: degree above one | Corner values are sufficient for `δ ≥ 0` only after rewriting `δ` in the Bernstein basis of the box. Non-negative Bernstein coefficients imply `δ ≥ 0`. In the multilinear case they *are* the corner values. Question R2. |
| `max(n − 1, 0)` in a fold's combine count (`operations.rs:320`) | Not a polynomial. Split the domain at `N = 0` and `N ≥ 1` and test each piece. |
| `If` demand | Not a function of `s` at all: it depends on frame data. The price is the fixed convention `(a + b) / 2`. No schedule-time decision. |
| A refit of `w` | Invalidates every discharged comparison. The artifact records the price checkpoint, as `cache_digest` does today. |

### 5.3 The classification

**Invariant: decided once, at bake.**

| Decision | Why |
|---|---|
| Which equalities hold (saturation) | Depends on the term and the rules. The saturation cache key already excludes extent and prices (`runtime.rs:1401`). |
| Variance of every class, and so where work is hoisted | A property of the term ([DENOTATION §7](../DENOTATION.md)). The schedule changes how often a row is visited, never which row a value belongs to. |
| Choice between forms whose `δ` passes the corner test | The theorem. This covers every choice that only removes work within a row, and every choice that moves work to a coarser row without adding any elsewhere. |
| Derivative lowering | Symbolic, after composition. Composition is complete at bake. |
| Constant folding, except the target-divergent rows | Those are declined on every host (`algebra.rs:1168`), so a baked body is the same for all tiers. |
| Register allocation and emission of a chosen form | Per tier, at a fixed entry shape (a 64×1 span, a 1×1 point). |
| Literal fold bounds: unroll or loop | The bound is data of the term. |

**Dependent: `δ` changes sign inside `Δ`.**

| Decision | The polynomial | Where it exists today |
|---|---|---|
| Evaluate a narrower-variance producer directly, or fill a strip or plane and read it | `direct = W H (b + N p)`; `strip = a + W (b + N p + t) + W H r` | `uniform_strip.rs`, one X-only fold; frame placement at bake |
| A row-moving rewrite, such as separating `sin(X+Y)` | 1 `sin` at `XY`, against 2 `mul` at `XY` plus `sin`, `cos` at `X` and at `Y` | the separation experiment only |
| How to cover the width remainder: points, or an overlapping span | `H·r·point + text` against `H·span` | `bands.cover`, `spans.rs:299` |
| Band height and worker split | linear in `H` | `band_cover` `images.rs:129` |

Every dependent decision is a choice of *traversal*, or a rewrite that
exists only to enable one. Ordinary algebra is invariant. That is the
answer to "how does scheduling impact compilation": it reaches the compiler
only through the rows work is assigned to, and a form that does not move
work between rows cannot be affected by it.

### 5.4 What the artifact retains, and why not a Pareto set per kernel

For each dependent decision the artifact retains both sides as linked code
and the inequality `δ > 0` as coefficients. That is the same object as "a
piecewise selection with breakpoints in the extent": the breakpoints are the
zero set of `δ`. `schedule` evaluates the inequalities. This is exactly what
`bands.cover` and `Comparison::compile` do now, for one decision each.

A per-kernel Pareto set, selected independently at link time, is **wrong**,
and the judges produced the counterexamples.

- *Pruning.* Unit A has forms `a₁ = s + 3` with `s` costing 4, total 7, and
  `a₂ = 5`. `a₂` dominates at every extent, so `a₁` is pruned. A sibling
  unit must compute `s` anyway. In the composition `a₁` costs 3 and wins.
- *Selection.* Two units can each fill a strip `F(X)` at setup 10, saving
  6. Each refuses alone. Together they share one strip and gain 2.

Dominance would have to be conditional on every subset of work the rest of
the program might share, which is exponential. The extractor already
concedes that two choices can win together and lose apart
([DENOTATION §8](../DENOTATION.md), law 5). So the classification in §5.3 is
run on the **root**, with every sharing visible, against the build's joint
selection: for each alternative the extractor weighed, `δ` is the change in
the whole root's price with the rest of the selection held fixed.

This gives the guarantee the extractor gives today and no more: no single
swap improves the selection, now at every `s ∈ Δ` rather than at one extent.

**How large it gets.** Decisions that share no producer and no reader are
independent: `k` of them cost `k` inequalities. But each combination of
materialized producers needs its own residual code, so `k` independent
binary decisions want `2^k` residuals. That is the real bound, and it is on
code size. The treatment is the one linked scenes already use: producer
selection is fixed at a reference extent, plus at most one guarded variant.
The mathematics adds what was missing, a number for what freezing costs:

```text
regret(decision) = max over corners of Δ of (p_frozen − p_alternative), where positive
```

The corner theorem makes that exact for multilinear prices. A decision is
retained when its regret exceeds a threshold and frozen otherwise, and the
bake reports every frozen decision with its regret. The cap on variants is a
policy with a measured cost. It is never a silent truncation.

### 5.5 What cannot be decided ahead of time

| Thing | Why | Cheapest correct treatment |
|---|---|---|
| Derivative under a warp | `(Dwrt f).at(g)` means `∂(f ∘ g)`, which needs `f`'s body | Compose before baking. At a closed root this is today's behaviour and costs nothing. A unit linked opaquely refuses `Dwrt` by name (`OptimizationError::OpaqueRef` in #1692). |
| Target-divergent folds | The build host's answer is the wrong value on the target | Leave them unfolded. A constant expression sits in row `∅`, visited once per call. The cost is a handful of instructions per frame. |
| Host ISA | Known at process start | One set of entries per tier of the target architecture, as `aot::compile` emits now. The loader takes the host's tier or refuses. Roughly doubles text on x86-64. |
| Run-time fold bounds | A count arrives at setup | The count is a schedule parameter. One loop serves every count; the price is a polynomial in it. Computed or triangular bounds are refused by `OperationSummary::symbolic` today. |
| Extent-dependent tiling | The extent arrives at setup | Entries at a fixed span and a point; the cover is an inequality. |
| Precision rows | An interval certificate over `X ∈ [0, W)` depends on `W` | `Δ` bounds `W`. Outside it, L6. |
| A description that does not exist until run time: text the user types, a font or SVG loaded from disk, a level built from data | There is nothing to bake | Either the varying part is *data* (a table and a count, bound like any argument) so one baked kernel serves every instance, or the application calls `bake` itself, visibly. §13, J1. |

## 6. The run-time step is a projection

### 6.1 What it is

An artifact is a family indexed by the schedule point: for every `s ∈ Δ`
it holds a member that is correct at `s` and a price for it. Scheduling
picks the fibre over the actual `s`:

```text
schedule(𝒜, s) = π_s(𝒜)
```

It is a projection in the plain sense. It discards what does not apply at
`s` and computes nothing new. Two laws follow, and both are testable:

```text
π_s(π_s(𝒜)) = π_s(𝒜)                   scheduling twice at one point is scheduling once
π_s'(𝒜) needs only 𝒜 and s'            a resize never depends on the previous size
```

The second says a plan is a pure function of the artifact and the point.
The scheduler may keep the last point to update incrementally, but the
result must equal the from-scratch one. `SpanPlan::schedule` already works
this way (`manifold/spans.rs:299-335`).

"The JIT" under this design is link followed by this projection. It emits
nothing and searches nothing.

### 6.2 The derivative information

Three things could be meant, and the artifact carries all three because
they are one family: each is a derivative, taken at bake, of something the
run time would otherwise have to recompute.

| Derivative of | With respect to | What it is called here | What the projection does with it |
|---|---|---|---|
| A value | A coordinate | The dependency row. `b ∉ var(v)` means `∂v/∂b = 0`: variance is the Boolean shadow of the derivative ([DENOTATION §7](../DENOTATION.md)). | Decides how often the value is visited at this extent, and which coordinate bits identify a cached plane. |
| A price | A schedule variable | The coefficients of `p` in the shifted variables `W − W₀`, `H − H₀`, `N`. For a multilinear price these *are* its finite differences. | Reprices by differences when the extent changes, as `Difference::update` does now (`spans.rs:205`, `:334`). |
| A decision `δ = p_i − p_j` | A schedule variable | The sign of `∂δ/∂W` over `Δ`, tested at bake by the corner theorem applied to the derivative. | When the sign is constant, the decision is monotone in `W`: it flips at most once, at a threshold the bake can solve for. The run time compares against a stored number. |

The third row is the literal reading of "where the optimum moves", and it
is worth having. A monotone decision has a single breakpoint
`W*(H) = −(α + γv) / (β + εv)` in the notation of §5.2. The artifact can
store the inequality in cleared-denominator form, so the run time does one
multiply-add and one comparison with no division, and a resize by a few
pixels provably cannot flip a decision whose breakpoint is far away.

The kernel's own derivatives (`Dwrt`) are a fourth kind and are not
run-time data: they are lowered at bake, after composition (§5.5).

### 6.3 The budget

What `schedule` may loop over:

| It may loop over | Bound |
|---|---|
| Retained decisions | `D`, a few per root (R3 measures it) |
| Terms of one inequality | at most `2^(k+2)` for `k` schedule counts |
| Schedule-count slots | `k` |
| Pages of the reference extent that cover the viewport | `⌈W / W_ref⌉ · ⌈H / H_ref⌉` |
| Code variants | the cap `V` |

What it may never loop over: expression nodes, e-classes, operation
columns, rows, pixels, or bytes of machine code. `link` may loop over
units, entries and table descriptors, and may touch each byte of metadata
once to check the digest. It maps text and tables; it does not copy or
patch them (the entries carry zero relocations).

So `schedule` is `O(D · 2^k + pages)` integer operations, and `link` is
`O(units + metadata bytes)`.

Targets, for a scene the size of the game portrait in §3:

| Step | Target | Today, same scene, JIT |
|---|---:|---:|
| `schedule` at a new extent | under 20 µs | 1.3 s to 4.9 s |
| `schedule` at an unchanged point | under 1 µs | 0.5 s |
| `link`, cold, per scene | under 1 ms | 1.3 s to 4.3 s |

The one number measured so far is on the tree's linked-span fixture (one
fold, one count, two entries): `schedule` takes
250 ns at the median and 333 ns at the 99th percentile over 20,000 calls
cycling through seven extents up to 3840×2160 and counts up to 31, with one
20 µs outlier. Reading the manifest and resolving its two entries took
4 µs, once. M2 Max, NEON, release, loaded machine, a temporary probe built
from §12 step 0's fixture and not kept in the tree. That link figure
resolves entries already in memory; it does not include mapping text from
a binary. The targets above allow two orders of magnitude over the fixture
for a real scene's decisions and pages.

**How to measure it.** Wall time is not a CI assertion in this repository.
It is not stable there, and the as-if contract forbids it. So the budget
is held in three ways:

1. **By type.** `schedule` and `collapse` take no `Kernel`, and after
   step 4 of §12 the crate that holds them does not depend on
   `pixelflow-search`. The loop bounds above are then facts about what the
   function can reach.
2. **By count, in CI.** §12 step 0's test: no request to either compiler
   cache. Step 2 extends it to a real scene.
3. **By the clock, in a report.** Step 2's `cold_start` report: 10,000
   `schedule` calls cycling through extents, median and 99th percentile,
   and `link` over 100 fresh processes, per tier, written to
   `docs/results/`. A regression there is a finding to act on, by adding a
   count that would have caught it.

## 7. What the ABI carries, and who reads it

The rule: **every field below has a named reader on the run-time path or
in a parent's bake, and a test that fails when the field is perturbed.** A
field nothing reads is deleted, which is the state the contract's cost
matrix was in before #1692 gave it one build-time reader.

### 7.1 The fields

| Field | Contents | Read by | Today |
|---|---|---|---|
| Signature | Domain and range sorts; uniforms, tables, and **schedule parameters as their own kind**, each with its binding stage | `link` (type and slot check); `schedule` (which arguments are counts) | Uniforms and buffers only (`v1alpha1.rs` `KernelSignature`). No stage. |
| Domain `Δ` | The box of extents and counts the unit serves | `schedule` (L6 refusal) | Absent. `ExtentSpec::Fixed` only. |
| Entries | Per tier: span and point entries, producer entries, each with its entry shape | `link` (selects the host tier or refuses) | One `Collapse` entry per fixed extent. `ExtentSpec::Dynamic` reserved. |
| Price rows | The contracted rows `c = M w` **of the emitted residual**, symbolic in the counts (`LinkedRows`), and the identity of the price checkpoint `w` | `schedule`; a parent's bake, through `LinkOracle` | A constant matrix of the *source* term, default trips baked in. The scene archive has the right thing, outside the ABI. |
| Dependency rows | Result variance; per producer, the coordinate bits it reads | The plane cache (identity of a resident plane); a parent's bake (pullback) | `DependencySummary { variance, cofactors }`: result only. |
| Decisions | An ordered list. Each: coefficients of `δ` in shifted variables, and the variant on each side | `schedule` | One, `bands.cover`, in the scene archive. |
| Tables and planes | Immutable table bytes; plane shapes, demand windows, gates | `link`; the plane cache | Scene archive, and out of band for svg. |
| Assumptions | Total, pure, derivatives lowered or opaque | `link`; a parent's bake (`Dwrt` across an opaque unit is refused) | Present. `NO_DWRT_REQUIRED` is defined and never read. |
| Digest | Over text and every field above, with the ABI version | `link` | `cache_digest` over the key and checkpoint, not over the text. |

Two things are deliberately not in it. No expression: a closed root needs
no wire body at run time, and the body stays a build-time realization for
units a parent bake may inline. No e-graph.

### 7.2 The readers, and the tests that prove them

- Perturb one price coefficient in a baked artifact; the chosen tail cover
  changes at the extent the arithmetic predicts. (Extends
  `linked_spans.rs`.)
- Bind the symbolic rows at three counts; they equal the rows of the same
  residual baked with those counts as literals. (The shape of
  `keep_caller_counts_open_and_close_only_the_captured_bounds`.)
- Narrow `Δ`; `schedule` outside it is a named refusal.
- Flip the tier tag; `link` refuses by name.
- Change one byte of text; `link` refuses by name.
- Clear the "derivatives lowered" assumption on a unit; a parent bake that
  differentiates across it is refused by name.

### 7.3 "AC in the ABI": the other readings

The table in §7.1 is the reading "the cost data in the ABI". If JP meant
something else, this is what each would add, and none conflicts with §7.1.

| Reading | What it would add | Cost |
|---|---|---|
| **Algebraic normal form.** The selector as a polynomial over GF(2) in the decisions' sign bits. | Variant selection becomes one branch-free evaluation by the packed GF(2) kernel the tree already has (`pixelflow-codegen/src/packed.rs`). It also gives coupled decisions a canonical form: the cofactors of the selector say which decisions interact. | A few words per root. Worth it only once roots have more than a handful of coupled decisions (R3). |
| **Associative-commutative normal form** of a unit's body as its identity. | `PortableKey` would identify bodies equal up to reordering, so equal units from separately baked artifacts share text and tables at link. | A canonicalization pass at bake and a wider key than today's 64-bit FNV, which the codegen judge already flagged as trusting a hash. |
| **The contract** ("a contract in the ABI"). | Nothing: this is §7.1. | none |

## 8. Why the 40 seconds is not a saturation problem

Research's report places the game's 40-second first scene in extraction's
shared-expression pricing during tile selection. §3 confirms it on a scene
in this tree: 81% of a 4.3-second cold compile is that pass, and 2% is
saturation. Two consequences:

- Shipping the saturated e-graph (candidate A) removes the phase that is
  not the problem.
- Any design that selects at link time over shared work (candidate B as
  drafted) relocates the same non-additive pricing to start-up.

Closing the root at build moves the whole cost, whatever phase it is in,
to the build. It does not make the compile cheaper. That is Research's
problem (R1), and this design makes it a build-time problem.

## 9. Candidates and scores

- **A. Ship the frozen e-graph; extract at link time.**
- **B. Ship a small Pareto set of extracted forms per unit with cost rows;
  select bottom-up at link time; splice and emit once without search.**
- **C. Ship native code only, per tier; composition is calls between
  compiled units.**

Scores are 1 to 5, 5 best. Judges: algebraist, codegen mechanic, refactor.

| Axis | A | B | C |
|---|---|---|---|
| Laws | 2, 3, 4 | 3, 3, 3 | 4, 3, 3 |
| Start-up and resize | 2, 1, 1 | 4, 3, 3 | 5, 4, 5 |
| Artifact size, build time | 2, 3, 2 | 3, 3, 2 | 3, 2, 4 |
| What it deletes | 2, 2, 1 | 3, 3, 2 | 3, 3, 3 |
| Fit with the KernelRef ABI | 2, 1, 2 | 2, 2, 4 | 3, 4, 3 |
| **Mean** | **1.9** | **2.9** | **3.5** |

What they found:

- **A** keeps extraction and emission at run time, so the measured cost
  stays. A resize re-extracts, which breaks L3 by construction. A saturated
  graph cannot hold a `Dwrt`.
- **B** has four defects. Its Pareto sets do not compose (§5.4). Its
  bottom-up selection over shared factors is the 40-second pricing moved to
  start-up. Its splice rebuilds the 133,515-node program the register
  allocator refuses (`regalloc/local.rs:1700`). First-order derivative
  units do not close under nesting.
- **C** makes the laws trivial and start-up a table lookup. It pays every
  frame: a callee recomputes row-constant work per batch, which forfeits
  the hoisting that DENOTATION §7 calls "the whole 2.3×". A call costs about
  100% on small bodies ([composition is linking](../language/2026-09-09-composition-is-linking.md) §9.1).
  It passes lanes in registers across a unit boundary.
- A correction to my brief: the batch call is not unbuilt. `Apply` lowers to
  a call on NEON (`program/lower.rs:521`, `emit/aarch64.rs:994`, tested in
  `pipeline/tests/native_calls.rs`). x86-64 panics (`emit/mod.rs:721`).

All three judges independently proposed a fourth design and ranked it
first. Their versions differ in one place.

- **D. Close roots at build.** Generalize the linked scene. Composition,
  joint selection and derivative lowering happen at bake, where sharing is
  visible. The artifact holds per-tier entries, saved rows and the residual
  inequalities. Run time is link, schedule, collapse.
- The refactor judge and the algebraist: a composition the build never saw
  is a named refusal.
- The mechanic: let the existing emitter compile a small outer term of
  calls at run time. This needs x86 calls, non-leaf callees and a per-row
  entry.

## 10. Recommendation

**D, with the refusal reading.** JP's direction (§1.1) settles the part
the judges split on: nothing searches or emits at run time, so the engine's
run path is link, project, draw, and `bake` is a separate thing an
application calls on purpose (§13, J1).

Reasons, in order of weight:

1. It is the only candidate whose run-time work is already written, tested
   and measured: `SceneLibrary::schedule_with`, `SpanPlan::schedule`.
2. Its run-time step is a projection with a stated bound (§6). §5 is used
   at bake to decide what to retain.
3. It deletes more than it adds (§10.3).
4. `Dwrt` under a warp, shared work across kernels and the allocator limit
   stop being link-time problems, because nothing is composed at link time.
5. It does not depend on Research making extraction faster. It benefits
   when they do.

What it does not do: it does not make any compile cheaper, and it does not
help an application that builds a new description every frame.

### 10.1 The one surface

```text
describe   kernel!, Kernel combinators, .pf                      Kernel
bake       one verb; a domain Δ and a target                     Kernel → artifact
link       bytes → library, or a named refusal
schedule   library × (extent, counts) → plan
collapse   plan × uniforms → pixels
```

An application author writes a scene as a function returning a field,
names the domain of sizes it must serve, and bakes it. Where the bake runs
is deployment: a build script for a release, or the process itself while
developing. The code after `link` is identical in both.

What disappears from the application's vocabulary: `compile_scene` on a raw
field, `Manifold::compile` at one extent, `Lattice::bake` as a hidden
compile, `bake_with_search` as a second verb (the model is an argument of
the one verb), the JIT cache as something an application can observe, and
the difference between "live" and "linked" scenes.

A manifold changes meaning, and DENOTATION §5 changes with it: a manifold is
a kernel compiled for a **domain of shapes**. Today it is compiled at one
shape, and a new shape is a new compile.

### 10.2 How each existing path maps

| Today | Becomes |
|---|---|
| `kernel!` | Unchanged as a description. Its macro-time saturation is redundant once every root is baked. Whether to delete it is question R9. |
| `include_svg!` | A bake in a proc macro. After #1692 it already emits v1alpha units. It gains a domain in place of one extent per producer shape. |
| `pfc` | A bake from the command line. Loses its second saturation. Gains `--domain` beside `--extent`. |
| Baked linked scenes | The model. The archive becomes v1alpha units with the `ExtentSpec::Dynamic` realization that the ABI reserves: span and point entries, saved rows, the cover inequality. |
| `compile_scene` | `bake` then `link`, in process. A resize of a live scene becomes a reschedule. |
| Scene requests (`claude/compassionate-moser-62546c`) | The place an in-process bake runs, off the engine thread. Orthogonal, and needed for the development loop. |
| Glyph bakes, `PixelImage` | Open. §11, R8. |
| Metal, WebGPU | Not designed here. Their schedule is the vendor's. |

### 10.3 What it removes

In the order of §12:

- The scene archive formats `0x50465302` and `0x50465304`, and with them
  `SceneLibrary::link`'s private resolver, `aot::resident` and
  `aot::host_slot`. One format, one loader, one registry.
- `CostMatrix::from_term` over the source term. The contract's rows come
  from the emitted residual.
- The live scene's resize path: re-placement, re-extraction and
  re-emission on a new extent (`contract.rs:143`, `:177`,
  `Codes::with` in `manifold.rs:900-917`).
- `pfc`'s macro-tier pass (`pfc/src/main.rs:88`).
- `bake_with_search`, `compile_pixel_bands_with_search`,
  `CpuScene::compile_with_search` as separate verbs.
- From shipped binaries, if J1 is answered "no compiler in release":
  `SATURATION_CACHE`, `PF_SATURATION_CAPACITY`, `PF_SATURATION_BYTES`, the
  JIT cache and its two sizing switches, and `PF_FRAME_POLICY` and
  `PF_COORDINATE_CLASSES` as run-time reads. They become arguments of
  `bake`.
- Possibly `Saturate::optimize`, the second saturate-and-extract driver
  (R9).

### 10.4 The run-time saturation call and its cache

`runtime.rs:1728` stays, because `bake` stays. What changes is who can reach
it. After step 7 of §12 the only callers are `bake` and the tools. Neither
`schedule` nor `collapse` can reach it, and step 0's test pins that.

The cache stays a process-local memo for a build that bakes many roots. It
is not persisted. A disk cache of frozen graphs would be candidate A.

## 11. Questions for Research

**R1. Make the root compile finish, and bound it.** On the Rime impact
frame, how does the time in `extract_dag_over`'s shared pass grow with the
number of live classes and shared producers? Is there an incremental
formulation of the shared-producer price whose cost per accepted edit is
bounded by the edit's readers? Target: a bake of that frame in a stated
number of seconds on one thread, deterministic in rule applications.
Related and blocking: the five wrong values with references by default
([a reference is a call](2026-12-21-a-reference-is-a-call.md) §4).

**R2. The exact test beyond multilinear.** For `δ` of degree above one in
a count, on a box: are non-negative Bernstein coefficients the right
sufficient test, how much does it over-retain on the corpus, and is one
subdivision enough in practice? Give the exact treatment of triangular
bounds.

**R3. How many decisions are dependent?** Over the corpus and the game's
frames, with `Δ = [64, 8192]²`: the number of extractor alternatives whose
`δ` changes sign on `Δ`, how many are coupled through a shared producer or
reader, and the regret of freezing each at 1920×1080. This sets the variant
cap and the threshold.

**R4. Is one-swap classification stable?** Extract the same roots at four
extents. Do the selections differ only at decisions §5.3 calls dependent?
A difference elsewhere is either a tie broken differently or a hole in the
classification.

**R5. Price what runs.** `Frequencies::rows` and `::projected` describe a
row-major frame. A span plan runs `∅` and `Y` work once per span and `X`
work per batch per row unless it is a producer; column sweeps
(`program/lattice.rs:162-168`) are outside both. Give `v(s)` for a span
plan so that the saved polynomials price the code that is linked.

**R6. Weights.** Should an artifact carry `M`, so a refit of `w` re-decides
without a re-bake, or `c = M w`, a quarter of the size? How often does a
refit within its own uncertainty flip a discharged comparison?

**R7. Is `(a + b) / 2` good enough for `If`?** It is the one price that no
schedule argument can improve. Not blocking.

**R8. One glyph kernel.** Is glyph coverage one kernel over an arc table
and a count, so that it is baked once and bound per glyph? What does that
cost per glyph against the per-structure compile in `fonts/atlas.rs:176`?

**R9. Does macro-time saturation of `kernel!` entries still pay** once the
root is baked? Compare bake time and frame time with `kernel!` and
`kernel_raw!` entries on the same roots.

## 12. Order of changes

Each step is small, keeps CI green, and names what pins it. "Cold start"
is the game's 40 seconds.

| # | Change | Pinned by | Effect on cold start |
|---|---|---|---|
| 0 | **Done on this branch.** A test that scheduling and drawing a linked plan at five extents and counts makes no request to either compiler cache. | `pixelflow-core/tests/resize_is_a_reschedule.rs` | none; pins L3 |
| 1 | **Merged** (`fae879758`): #1692, the single linker. | its own tests | none |
| 2 | The same law at the graphics level: `CpuField::bake` → `SceneLibrary::link` → `lattice.scene` → first frame, zero compiler requests. Add a `cold_start` report to `pixelflow-pipeline` printing saturation, extraction, placement, emission and link time for a scene. | new test; the report's output in `docs/results/` | none; makes it measurable |
| 3 | Scene archives carry entries for every tier of the target architecture and a header (ABI version, tier, price checkpoint, digest of text). `link` checks it and refuses by name. Bake twice, compare bytes. | refusal tests; reproducibility test | none; makes a baked scene shippable |
| 4 | The archive becomes KernelRef units with an `ExtentSpec::Dynamic` realization carrying the fields of §7.1, registered through `LinkRegistry`. Delete both archive formats, `aot::resident`, `aot::host_slot`. `schedule` and `collapse` then live where `pixelflow-search` is not a dependency. | steps 0 and 2 unchanged; `linker_object_roundtrip`; the six perturbation tests of §7.2 | none. The budget of §6.3 becomes a fact of the dependency graph. |
| 5 | Build glue: one function a build script calls to bake a list of roots and write the object and the generated `link` call, with the `unsafe` inside it. First production consumer in this tree: an example, then core-term's frame. | example in CI; step 2's test on the example | **An adopting application's first frame costs a link.** The 40 seconds moves to its build. |
| 6 | Contract rows come from the emitted residual and are symbolic in the counts. `LinkOracle` reads the same rows `schedule` reads. Delete `CostMatrix::from_term` on the source and its default trip count. | `symbolic_prices`; a test that the rows reprice to the scheduler's own total; `linker_lto_integration` | none. A parent's bake prices a unit by what it emits. |
| 7 | `compile_scene` on a raw field is `bake` then `link` in process. Delete the live resize path. | step 0's law on a live scene | A live resize stops costing a cold compile (§3: 1.3 s and 4.9 s on the portrait), and a repeated request stops re-running placement (0.5 s on a cache hit). Cold start is unchanged for applications that do not bake at build. |
| 8 | One decision list. `bands.cover` and `uniform_strip::Comparison` become instances of one retained inequality. The bake classifies each extractor alternative by the corner test, solves monotone decisions for their breakpoint (§6.2), and reports frozen decisions with their regret. | the theorem against brute-force enumeration over a box; the two projection laws of §6.1; `uniform_strip` unchanged | none; frame time at sizes far from the reference |
| 9 | `pfc` bakes once. Decide R9 and delete `Saturate::optimize` or keep it. | `pf_to_dylib` | build time |
| 10 | A domain on the public verb; DENOTATION §5 and §8 updated; `bake_with_search` and the `_with_search` family folded into one verb. | signature baseline | none |
| 11 | Glyphs and `PixelImage`, after R8. | glyph goldens | first text frame |

Steps 2 to 5 are the critical path for the 40 seconds and need nothing from
Research. Step 2's report is also where §6.3's targets get their first
real numbers. Steps 6 to 10 are the consolidation. R1 determines how long the
build takes, never whether this works.

## 13. Decisions that are JP's

**J1. Does a shipped binary contain the compiler?** Recommendation under
the direction of §1.1: **the engine's run path does not, and cannot reach
one.** `link`, `schedule` and `collapse` live where `pixelflow-search` and
the emitters are not dependencies. `bake` is the build-side library. An
application that wants to compile at run time depends on it and calls it
by name; the engine never does so on its behalf. An unbaked root handed to
the run path is a refusal that names the root.

This is stricter than the first draft, which kept an in-process bake as an
ordinary option. "No search of any kind at run time" and "lightning fast"
are properties of the run path only if the run path cannot call the
compiler, and a dependency edge is the one enforcement that does not rely
on discipline.

What breaks, and what each needs:

| Run-time-composed thing | Today | Under this rule |
|---|---|---|
| Glyphs of a font chosen at run time (core-term, the menu) | One bake per glyph structure (`fonts/atlas.rs:176`). The menu's glyph build is 56 ms in §3. | One coverage kernel over an arc table and a count, baked once in `pixelflow-graphics`; a glyph is a table binding. Needs R8. **Until it lands, core-term depends on `bake` explicitly.** This is the largest item: the flagship application composes at run time. |
| An SVG read from disk at run time | Compiled on load | The same move as glyphs, a path table, or an explicit `bake`. `include_svg!` is unaffected. |
| A scene assembled by Rust control flow from run-time data (a level, `n` objects) | Composed, then compiled at first use | Three legal forms. Enumerate the roots at build. Or make the varying part data: a fold over an object table with a schedule count. Or select among baked arms with a uniform. A form the build never saw is refused. |
| `Kernel::at` with a warp chosen at run time | Composed, compiled | A warp whose *parameters* vary is a uniform and costs nothing. A warp whose *form* varies is a new root. |
| The `Automatic` frame policy | Adapts at run time and saturates again on resize (§3) | An argument of `bake`. No run-time adaptation. |
| `PixelImage` (PFP3) | Emits at load, without search | It emits, so it is outside the rule. It carries per-tier text or it calls `bake`. |
| Metal and WebGPU | Search, then the vendor's shader compile | The search moves to `bake`. The vendor's compile stays where the device is. |
| Tools, tests, examples, the research bins | Call the JIT | Depend on `bake`. Unchanged in substance. |
| The edit-run loop | Implicit JIT at first use | An explicit bake at start-up, off the engine thread (scene requests). It is as slow as today, and visibly so. |

The cost of the rule is the first and third rows. The alternative is a
softer rule: the run path may depend on the compiler, and only the default
entry points refuse. That keeps core-term working with no glyph change,
and leaves "lightning fast" resting on nobody calling the wrong function.

**J2. A manifold is compiled for a domain of shapes.** This changes
DENOTATION §5 and the three-objects sentence in CLAUDE.md. Confirm, and
name the verbs.

**J3. Authors state `Δ`.** Without a bound on the extent there is no exact
test and no precision certificate. Is a default acceptable, and which?

**J4. The form of the build glue:** a build-script helper with the scene
constructors in their own crate, a proc macro, or `pfc` and `.pf` only.

**J5. A frozen decision with regret above the threshold and no room under
the variant cap:** warn in the build output, or fail the build?

**J6. Run-time composition by calls** (the mechanic's reading of D). It is
half built on NEON. It is off the critical path and costs frame time. Park
it, or keep it moving?

**J7.** The four open items of
[a reference is a call](2026-12-21-a-reference-is-a-call.md) §7 are
unchanged by this design, and the first now matters only at build.

## 14. Not verified

- **The game's 40-second scene.** Not reproduced; it builds against another
  checkout. Every statement about its cold start after adoption is a
  prediction from the in-tree portrait.
- **Link time of a baked scene with worker code.** No in-tree example links
  one, so "a first frame costs a link" has no number yet. Step 2 produces
  it.
- **x86-64.** All measurements are NEON. No AVX2 or AVX-512 number exists
  here.
- **#1692.** Merged and rebased onto. Its contract code was re-read at
  `fae879758`; of its tests only this branch's own test was run on top of
  it.
- **§6.3's targets.** Only the fixture number is measured. The portrait-size
  targets are a budget, not a result.
- **"AC" and "derivative information".** Readings, not confirmations
  (§1.1).
- **The corner theorem in code.** Proved above and checked by one judge
  against `Frequencies`. No test in the tree exercises it; step 8 adds one.
- **The dependent-decision count** (R3). §5.4's claim that the set is small
  rests on how linked scenes behave, not on a corpus measurement.
- **Cross-compilation of a bake** from one architecture to another.
  `aot::compile` emits every tier and filters by architecture at use; I did
  not run it across architectures.
- **Metal and WebGPU** program caches, and whether a retained `Ref` becomes
  a native call in production on any tier.
- **Why a warm `include_svg!` composite still shows one JIT miss.**
- The entry-point count (about 85) is two agents' inventories that agree
  to within ten; re-export visibility was not checked item by item.
- The measured phase shares on the small scenes are ±1 ms.

Raw measurement output and the two probe harnesses are in the shared notes
folder under `compile-split/`.
