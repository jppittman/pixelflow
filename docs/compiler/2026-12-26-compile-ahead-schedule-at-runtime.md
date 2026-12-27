# Compile ahead of time, schedule at run time

**2026-12-26 · Design for decision. One change is implemented (§12, step 0).**
Verified against `fae879758` (origin/main, with #1689 and #1692 merged).
The measurements in §3 were taken at `c092108f9`, before #1692.

**Revision 4, same day: read §1.2 first.** JP corrected the design's
central mechanism. The artifact does not hold pre-emitted alternatives for
the run time to choose among. It holds the code that does not depend on
any trip count, and a mathematical description of how the loop structure
depends on the trip counts. The run time evaluates that description and
emits only the loop structure. §1.2 states the model and lists which later
sections it supersedes. They are not yet rewritten.

**Revision 3.** An independent review of the first draft
returned "adopt with changes". Its ten points are answered where they
apply and indexed in §15. JP named the method behind "AC": the
Ashenhurst–Curtis decomposition (§7). The largest change is §5.4:
decisions are coupled, and the artifact represents them in groups.

**Revision 2.** JP's direction on the first draft is recorded in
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
| "AC in the ABI" | Since clarified by JP: the factorization and the dependency information, derived by Ashenhurst–Curtis decomposition. | §7 |

### 1.2 The corrected model: store the schedule, emit only what depends on it

JP, 2026-12-26, in three statements:

1. The schedule, on the CPU, is everything that depends on the number of
   iterations of the loops.
2. Do not emit speculative code that may never run. Store how the schedule
   changes with the loop bounds in an abstract form, which is what the
   Ashenhurst–Curtis factorization gives.
3. At run time, given the loop bounds, project, and emit the code for just
   the part that depended on them, incrementally.

**The artifact, restated.**

| Part | What it is | Depends on trip counts |
|---|---|---|
| Bodies | The straight-line code of each factor: every `h` and the residual `g` of §7.0. Searched, extracted and emitted at bake, per target. Every body is used by every schedule; none is speculative. | no |
| Factorization | Which body reads which, each cut's bound set, and its codomain size as a polynomial in the counts. | it is the description of the dependence |
| Prices | One polynomial per way of arranging the bodies. No code is attached to an arrangement. | evaluated at the counts |

**The run-time step, restated.** Evaluate the prices at the actual counts.
That fixes the loop nest: which body sits at which loop level, which cuts
are filled into storage and which are evaluated in place, how each loop is
covered and unrolled. Then emit that nest: loop counters, bounds, branches
and the loads and stores at the seams, around bodies that already exist.
When a count changes, only the loops whose arrangement changed are
re-emitted.

**What this supersedes in the sections below.**

- §5.4's code variants, and with them the cap `G` as a bound on *code*.
  A coupled group still needs its joint prices to be chosen correctly. It
  no longer needs linked code per joint alternative, so a larger group
  costs polynomials, not text.
- §6.3's rule that the run time never emits. It never *searches*. It emits
  loop structure, bounded by the number of loops and seams, not by the
  size of the bodies.
- §7.1's "Decisions" and "Entries" rows. Entries are bodies with a seam
  convention, not whole loop nests at a fixed span.
- §13 J1. The run path cannot reach search or the body emitter. It holds a
  small loop emitter.
- The unrolling row of §5.3. Nothing is emitted at several factors in
  advance. The factor is computed and that one loop is emitted.

**What it needs that the tree does not have.**

1. *A seam convention.* Bodies emitted separately must agree on where a
   value crossing from one to the next lives: a register or a slot. Today
   one allocator sees the whole program and no such agreement exists. This
   is the same question as the per-row and per-batch entry in
   [a reference is a call](2026-12-21-a-reference-is-a-call.md) §2.5, with
   one difference that matters: bodies are placed inline by the loop
   emitter, so no call is paid.
2. *A loop emitter* that takes an arrangement and bodies and writes the
   nest, with no register allocation of its own beyond the loop counters.
3. *A measurement of what the seams cost per frame* against today's
   single-allocation code. A seam is at least a move, and across a loop
   boundary it may be a store and a load.

**What exists already, as a first stage.** The tree can emit a selected
expression with no search: `FrameImages::extracted`
(`jit_cache/images.rs`) and `emit_rows` (`jit_cache.rs`), which is how a
`PixelImage` loads. Shipping the extracted expression and the
factorization, and running only scheduling and emission at run time, is
JP's model with the whole program as one body. §3 prices it: scheduling
plus emission is 1 to 2 ms on the small scenes and about 165 ms on the
portrait, against 1.3 s to 4.3 s today. It is not the end state, because
it re-emits the bodies, but it removes all search from run time with code
that is already in the tree, and it gives the frame-time baseline the seam
design must match.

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
| Target `t` | An ISA tier and a set of optional features. Fixes the price vector `w` and the instruction semantics. On x86-64 that is four targets today, not two: AVX2 and AVX-512, each with or without GFNI (`isa/mod.rs:182-222`, `:473-475`). |
| Schedule point `s` | The trip count of every loop: `s = (W, H, N₁ … N_k, bands)`. The lattice's width and height are the counts of its two loops, a fold's bound is the count of its loop, and the worker split is the count of the band loop. They are one kind of thing. |
| Schedule | **On the CPU, everything that depends on a trip count, and nothing else** (JP, 2026-12-26). |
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
| L2 | `μ(schedule(𝒜, s)) ≈ μ(𝒜)` at `s`, for every `s ∈ Δ`, within the documented per-operation tolerance | `σ` selects among members that each denote `⟦k⟧` within tolerance. |
| L2′ | Within one plan, every entry that covers part of one frame is lowered from one selected expression | So no seam is visible inside a frame. This is how exact band coverage already works ([linked scenes](2026-12-24-linked-cpu-scenes.md), "Exact band coverage"). |
| L3 | `schedule` and `collapse` never call `bake` | By type: neither takes a `Kernel`. |
| L4 | Equal source, domain, target and compiler give equal bytes | Budgets are counts of rule applications, never wall time. Ties break by a fixed order. |
| L5 | `link` returns an artifact or names what is missing | No path from a refused link to `bake`. |
| L6 | Outside `Δ`, `schedule` is a named refusal | `Δ` is part of the artifact. |

**L2 is a tolerance law, on purpose.** Two retained members may be
different extracted forms, so a resize across a breakpoint can change low
bits. The as-if contract already says two compilations agree only within
tolerance. The alternative is to retain only pure traversal changes, which
evaluate one form and are bit-exact. That would forbid row-moving rewrites
such as the `sin(X+Y)` separation, which are the reason to have the
mathematics. So the law is stated at tolerance, L2′ keeps a single frame
seamless, and the first implementation retains traversal changes only,
because those are all the tree produces today.

**Which laws hold in code today.**

| Law | Status at `fae879758` |
|---|---|
| L1, L2 | Hold, by the existing oracle tests. |
| L2′ | Holds for band and tail on the JIT path. Not checked for span against point entries of a linked plan. |
| L3 | Holds for linked plans; pinned by §12 step 0. False for live scenes. |
| L4 | **Unproven.** `aot::compile` shares one `RowSearch` across tiers, and `PF_PRICING` is read from the build environment (`isa/named_rows.rs:16`) without entering any digest. Step 3. |
| L5 | Holds for KernelRef objects. The scene archive loader is `unsafe` and checks nothing. Step 3. |
| L6 | **No code.** `SpanPlan::schedule` accepts any non-zero extent (`spans.rs:304`). Step 4. |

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

The definition in §4 is the test this section applies: a decision belongs
to the schedule exactly when its answer can change as a trip count
changes. Everything else is compilation and is done once, at bake.

Three things follow from taking it literally.

- **The extent is not special.** `W` and `H` are trip counts like a fold's
  `N`, so one mechanism serves all of them: a price that is a polynomial in
  the counts. Tail cover and unrolling are the same decision on different
  loops.
- **It is a definition for the CPU.** On a GPU the loops are the vendor's,
  which is why §10.2 leaves those targets alone.
- **Two things that vary are not schedule.** A cache size is a fact of the
  target, known at bake for a tier or at start-up for a host, and it sets
  prices. How often an `If` takes each arm depends on the frame's data.
  Neither is a count, so neither is decided by the projection.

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
| Which equalities hold (saturation) | Depends on the term and the rules. The saturation cache key excludes extent and prices (`runtime.rs:1401`). **This is invariance for a fixed term.** Producer placement chooses the terms, and it is a dependent decision (below). §3 shows the consequence: under `Automatic` a resize re-places, hands saturation 18 new terms, and misses 18 times. Saturation is schedule-invariant only after placement is fixed. |
| Variance of every class, and so where work is hoisted | A property of the term ([DENOTATION §7](../DENOTATION.md)). The schedule changes how often a row is visited, never which row a value belongs to. |
| Choice between forms whose `δ` passes the corner test | The theorem. This covers every choice that only removes work within a row, and every choice that moves work to a coarser row without adding any elsewhere. |
| Derivative lowering | Symbolic, after composition. Composition is complete at bake. |
| Constant folding, except the target-divergent rows | Those are declined on every host (`algebra.rs:1168`), so a baked body is the same for all tiers. |
| Register allocation and emission of a chosen form | Per tier, at a fixed entry shape (a 64×1 span, a 1×1 point). |
| Literal fold bounds: unroll or loop | The bound is data of the term. |

**Dependent: `δ` changes sign inside `Δ`.**

| Decision | The polynomial | Where it exists today |
|---|---|---|
| **Producer placement:** which sub-kernels are cut out as producers at all. Every other decision, and saturation's input, is downstream of it. | The sum of the materialization rows below, over the chosen set | `Plan::frame` → `Frontier::frame`, per extent on the JIT path; once, at the reference extent, in a linked scene |
| Evaluate a narrower-variance producer directly, or fill a strip or plane and read it | `direct = W H (b + N p)`; `strip = a + W (b + N p + t) + W H r` | `uniform_strip.rs`, one X-only fold; frame placement at bake |
| A row-moving rewrite, such as separating `sin(X+Y)` | 1 `sin` at `XY`, against 2 `mul` at `XY` plus `sin`, `cos` at `X` and at `Y` | the separation experiment only |
| How to cover the width remainder: points, or an overlapping span | `H·r·point + text` against `H·span` | `bands.cover`, `spans.rs:299` |
| **Unrolling a fold whose bound is a schedule parameter** (JP, 2026-12-26). The bake emits the loop body at a few unroll factors, say 1, 4 and 8, each with a remainder. The projection picks the factor from the count. A trip count is covered by unrolled chunks and a remainder exactly as a row is covered by 64-pixel spans and points, so this is the tail-cover inequality on a different axis. | `loop = N·(p + c)`; `unrolled by u = ⌊N/u⌋·(u·p + c) + (N mod u)·(p + c) + text`, with `p` the body and `c` the per-trip overhead | not built. Today a literal bound may unroll at bake and a run-time bound never does. |
| Band height and worker split | Linear in `H` and in the worker count, which is a host fact in `s`. A split is a division, so it is stored with the denominator cleared: `H ≥ rows · workers`. | `band_cover` `images.rs:129` |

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

**Decisions are coupled, and this is the central problem.** The first
draft claimed that no single swap improves the selection at every `s`.
The review refuted it. Form `a₁` wins because it reuses a term that a
directly evaluated producer computes per pixel. When the schedule fills a
strip instead, that term is no longer per pixel, and `a₂` wins. A decision
classified as invariant against one state of its neighbour is not
invariant against the other.

So decisions are represented jointly. Let `z ∈ {0,1}^D` be the retained
binary decisions. The root's price is a function of both `z` and `s`, and
any such function has a unique expansion

```text
P(z, s) = Σ over T ⊆ {1 … D} of  a_T(s) · Π_{i ∈ T} z_i
```

with each `a_T` a polynomial in `s`. Decisions `i` and `j` **interact**
when some `a_T` with both in `T` is not zero. The interaction graph's
connected components are the **coupled groups**, and `P` is a sum over
groups, so

```text
argmin over z of P(z, s)  =  the groups' own argmins, taken independently
```

That identity is exact. It is what keeps the projection closed-form:

- A group of `g` decisions has `2^g` joint alternatives. The artifact
  holds one price polynomial per joint alternative, and linked code for
  each one that is retained.
- At a schedule point the projection evaluates each group's polynomials
  and takes the least. No group reads another.
- The classification of §5.3 is applied per joint alternative: one is
  dropped when another in its group never costs more on `Δ`, by the corner
  test on their difference. That is sufficient to drop and never wrong. An
  alternative that is never the least without being beaten by any single
  rival is kept, which costs space and nothing else.

**The bound.** Group size is capped at `G`, so a group costs at most `2^G`
polynomials and code variants. `G = 3` is eight. The interaction graph is
found without pricing every pair: two decisions can interact only if they
share a producer, share a reader, or one lies in the other's cone, and the
extractor's reach sets already answer that. This over-approximates the
graph, which makes groups larger and never wrong.

**What is given up.** A group larger than `G` is cut down by *freezing*
decisions at their reference value until every remaining group fits.
Freezing has a price, and it can be bounded exactly even though it cannot
be computed exactly. For a frozen set, write `proj(z)` for `z` with the
frozen decisions forced. Then at every `s`

```text
regret(s) = min over frozen z of P − min over all z of P
          ≤ max over z of ( P(proj(z), s) − P(z, s) )
```

Each difference on the right is one polynomial, so for multilinear prices
its maximum over `Δ` is at a corner. The bake reports that number for
every frozen decision. The first draft's per-decision regret was a lower
bound, as the two-strips example shows; this is an upper bound, and it is
the one to report.

The guarantee is therefore: at every `s ∈ Δ`, the projection returns the
cheapest of the retained joint alternatives, and the selection is within
the reported bound of the cheapest of all the alternatives the extractor
weighed. It is not a global optimum. The extractor never promised one
([DENOTATION §8](../DENOTATION.md), law 5).

### 5.5 What cannot be decided ahead of time

| Thing | Why | Cheapest correct treatment |
|---|---|---|
| Derivative under a warp | `(Dwrt f).at(g)` means `∂(f ∘ g)`, which needs `f`'s body | Compose before baking. At a closed root this is today's behaviour and costs nothing. A unit linked opaquely refuses `Dwrt` by name (`OptimizationError::OpaqueRef` in #1692). |
| Target-divergent folds | The build host's answer is the wrong value on the target | Leave them unfolded. A constant expression sits in row `∅`, visited once per call. The cost is a handful of instructions per frame. |
| Host ISA | Known at process start | One set of entries per tier of the target architecture, as `aot::compile` emits now. The loader takes the host's tier or refuses. Roughly doubles text on x86-64. |
| Run-time fold bounds | A count arrives at setup | The count is a schedule parameter. One loop serves every count; the price is a polynomial in it. Whether to unroll is not lost by leaving the bound open: it is a retained decision, chosen by the projection (§5.3). What *is* lost against a literal bound is specialization on the table's values, since the data is no longer a constant of the term. |
| Computed or triangular fold bounds | The trip count is a function of other values, so the price is not a polynomial in an argument. `OperationSummary::symbolic` refuses it. | The *code* is unaffected: one loop serves any count. Only the price is. The bake takes a declared estimate of the trips, every decision whose price reads it is frozen, and the bake reports them. The kernel is not refused. |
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
   cache and no emission started. Step 2 extends it to a real scene.
3. **By the clock, in a report.** Step 2's `cold_start` report: 10,000
   `schedule` calls cycling through extents, median and 99th percentile,
   and `link` over 100 fresh processes, per tier, written to
   `docs/results/`. A regression there is a finding to act on, by adding a
   count that would have caught it.

## 7. What the ABI carries, and who reads it

### 7.0 The factorization is an Ashenhurst–Curtis decomposition

JP's "AC" is the Ashenhurst–Curtis decomposition (Ashenhurst, *The
Decomposition of Switching Functions*, 1957; Curtis, *A New Approach to the
Design of Switching Circuits*, 1962). Split a function's inputs into a
**bound set** `B` and a **free set** `F`. The function decomposes as

```text
f(B, F) = g(h(B), F)
```

exactly when its decomposition chart, with one column per assignment of
`B` and one row per assignment of `F`, has few distinct columns. The number
of distinct columns is the **column multiplicity** `μ`, and `h` needs only
enough outputs to name `μ` values. Two bound assignments share a code when
their cofactors on the free inputs agree.

This is what a dependency row and a producer are. The bound set is a set
of coordinates, `h` is the producer, its codomain is the strip or plane,
`g` is the residual that reads it, and `μ` is the number of cells the
plane needs. A value in row `X` is the decomposition with `B = {X}` and `h`
the identity; a joint coordinate `x + s·y` is one with `B = {x, y}` and
`μ ≤ W + s(H − 1)`, far fewer than `W·H`. `μ` is a function of the extent,
so it is a polynomial in `s`, and it is the storage term of the price in
§5.1.

**What the tree builds is narrower than Ashenhurst–Curtis, and says so.**
No decomposition chart is built and no column multiplicity is computed.
Each implementation proves a *sufficient* cut structurally, and bounds `μ`
from above:

| Cut | Bound set, and the code `h` | Proof | Where |
|---|---|---|---|
| Axis projection | A subset of `{X, Y}`; `h` is the identity | Variance: the value does not read the other axis | `pixelflow-ir/src/variance.rs`; the four rows of `OperationMatrix` |
| Joint coordinate | `{x, y}`; `h = a + b·x + c·y` with `c = s·b` | Every path into the residual crosses the code; exact arithmetic on the extended grid | [joint coordinate classes](2026-12-25-joint-coordinate-classes.md); `runtime/tiles/coordinates/` |
| Bounded labels | `{x, y}`; at most two bounded integer labels | Every non-constant path crosses a label | `runtime/tiles/coordinates/bake/nonlinear.rs` |
| Word keys | At most five input bits; `h` is linear over GF(2) | Exhaustive over all assignments in one packed word; tested on all 65,536 functions of four inputs | `egraph/quotient/keys.rs`; [word cofactors](2026-12-26-word-cofactors.md) |
| Guard cofactors | Up to five predicates | Exact Boolean cofactors | `runtime/tiles/cofactor.rs` |

The joint-coordinate note states the limit itself: the proof gives a
sufficient partition, and distinct codes can still produce identical
colours. So the tree finds decompositions Ashenhurst–Curtis would find, by
proof rather than by chart, and misses any whose only evidence is the
chart. Only the word-key case is exhaustive, and only up to five bits.

Two neighbours are not this method and should not be called it.
[Factoring as a port projection](2026-12-23-factoring-as-a-port-projection.md)
is how the matcher recognises `xy + zx`; its closing paragraph separates
itself from lattice factoring. The separation pass (`math/separation.rs`)
finds `f(X, Y) = Σ uᵢ(X) vᵢ(Y)` from the rank of a matrix of mixed
derivatives. That is the real-valued cousin, rank in place of column
multiplicity, and it is an experiment under the provenance journal.

### 7.1 The fields

The rule: **every field below has a named reader on the run-time path or
in a parent's bake, and a test that fails when the field is perturbed.** A
field nothing reads is deleted, which is the state the contract's cost
matrix was in before #1692 gave it one build-time reader.

| Field | Contents | Read by | Today |
|---|---|---|---|
| Signature | Domain and range sorts; uniforms, tables, and **schedule parameters as their own kind**, each with its binding stage | `link` (type and slot check); `schedule` (which arguments are counts) | Uniforms and buffers only (`v1alpha1.rs` `KernelSignature`). No stage. |
| Domain `Δ` | The box of extents and counts the unit serves | `schedule` (L6 refusal) | Absent. `ExtentSpec::Fixed` only. |
| Entries | Per tier: span and point entries, producer entries, each with its entry shape | `link` (selects the host tier or refuses) | One `Collapse` entry per fixed extent. `ExtentSpec::Dynamic` reserved. |
| Price rows | The contracted rows `c = M w` **of the emitted residual**, symbolic in the counts (`LinkedRows`), and the identity of the price checkpoint `w` | `schedule`; a parent's bake, through `LinkOracle` | A constant matrix of the *source* term, default trips baked in. The scene archive has the right thing, outside the ABI. |
| **Factorization** | The decomposition of §7.0, as a list of cuts. Each cut: its bound set (which coordinate bits and fold indices `h` reads), the entry that computes `h`, its codomain size `μ` as a polynomial in `s`, its demand window and gates, and the edges by which the residual or another cut reads it. | `schedule` (plane shapes and storage price at this extent); the plane cache (a resident plane is identified by its cut and the bits of the bound coordinates); a parent's bake (pullback through an argument map) | `DependencySummary { variance, cofactors: [Variance; 2] }` (`v1alpha1.rs:575-581`): the axis projection of the *result* only. The scene archive's `ProgramLayout` has the cuts, outside the ABI. |
| Decisions | The coupled groups of §5.4. Per group: one price polynomial per retained joint alternative, in shifted variables, and the entries each alternative uses | `schedule` | One group of one decision, `bands.cover`, in the scene archive. |
| Tables | Immutable table bytes | `link` | Scene archive, and out of band for svg. |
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
- Change one cut's bound set from `{X}` to `{X, Y}`; the plane it
  schedules grows from `W` cells to `W·H`, and the storage price with it.
- Evaluate each group's polynomials at every point of a small box by brute
  force; the projection's choice is the least at each point.
- Narrow `Δ`; `schedule` outside it is a named refusal.
- Flip the tier tag; `link` refuses by name.
- Change one byte of text; `link` refuses by name.
- Clear the "derivatives lowered" assumption on a unit; a parent bake that
  differentiates across it is refused by name.

### 7.3 What this does to link-time inlining from #1689

#1689 and #1692 let a unit be resolved two ways: inlined from its wire
body (`InliningLinker`) or kept as a reference to native code, with
`LinkOracle` pricing the choice during extraction. Both are search-time
operations and both stay, **at bake**. A parent's bake may inline a unit
that ships a body, or keep the reference; that is the joint selection of
§5.4 with one more alternative.

At run time neither exists. `link` resolves entries by key and tier. It
does not inline, does not consult `LinkOracle`, and does not read a wire
body, so a closed root need not ship one. `LinkRegistry::global()` is
consulted by every production compile today (`pipeline.rs:188`); after
step 7 of §12 it is consulted by `bake` and by `link`, and the second use
is a table lookup. An opaque unit can be linked at run time only as a
whole root, or inside a parent that was baked against it.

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

**The strongest objection: there is no frame-time evidence.** A plan made
of 64-pixel spans and points runs constant and `Y`-row work once per span,
where the JIT's whole-row entry runs it once per row, and it runs `X`-row
work per row unless a cut materializes it. That is a milder form of the
hoisting loss for which §9 rejects candidate C, and nothing in this
document measures it. The linked path has never drawn a production frame.

So the baked path does not become the only path on the strength of this
design. It becomes the only path at step 7 of §12, and step 7 is gated on
a measurement taken at step 2: the same scenes, baked against JIT, frame
time at the reference extent and at two others. If baked is slower beyond
the threshold JP sets (§13, J8), the span plan must first materialize the
work it re-runs, which is a placement change at bake and leaves the run
time alone. Until that gate passes, both paths exist and the JIT is the
default.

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
| Glyph bakes, and the terminal's cell grid (`cell_grid.rs:656`) | One baked coverage program with the piece count as a schedule parameter and the arc table as a binding (§13, J1). A font loaded from disk is data, and needs no compiler. Until step 11 lands the atlas path still compiles per glyph. |
| `Lattice::bake` | **Stays in the vocabulary until step 11.** Glyphs depend on it. It leaves when they stop, and not before. |
| `PixelImage` | Open. It emits at load. |
| Kernels with computed or triangular fold bounds | Baked like any other. Their price uses a declared estimate and their decisions are frozen (§5.5). |
| Metal, WebGPU | **Not designed here, and so the "one surface" is the CPU's.** Their search moves into `bake` like the CPU's; the vendor's shader compile stays at link, where the device is. Their schedule is the vendor's, so §5 and §6 say nothing about them. Until someone designs it they keep today's path. |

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

**R3. How large are the coupled groups?** This is the question the design
rests on. Over the corpus and the game's frames, with `Δ = [64, 8192]²`:
the number of extractor alternatives whose price difference changes sign
on `Δ`; the sizes of the connected components of the interaction graph of
§5.4, both the true one (non-zero `a_T`) and the structural
over-approximation from reach sets; and, for `G = 2, 3, 4`, the regret
bound of what must be frozen. If typical groups exceed four, the closed
form costs too much code and the design needs a different answer.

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

**R8. Frame time of the one glyph program.** That glyph coverage is one
program over an arc table and a count is settled (JP, 2026-12-26), and
building it is Engineering's. What is open is a number: per-glyph draw
time of that program, with unrolling chosen by the projection, against
today's literal-bound kernels and against the per-count programs of
`vector/loop_blinn/program.rs`. It belongs in step 2's report.

**R10. Does GFNI move frame time** enough to justify four x86-64 targets
per artifact in place of two?

**R11. A decomposition chart for small bound sets.** The tree proves cuts
structurally and never computes column multiplicity (§7.0). For bound sets
of a few bounded integers, is building the chart cheap enough at bake to
find the cuts the structural proofs miss, and how many are there?

**R9. Does macro-time saturation of `kernel!` entries still pay** once the
root is baked? Compare bake time and frame time with `kernel!` and
`kernel_raw!` entries on the same roots.

## 12. Order of changes

Each step is small, keeps CI green, and names what pins it. "Cold start"
is the game's 40 seconds.

| # | Change | Pinned by | Effect on cold start |
|---|---|---|---|
| 0 | **Done on this branch.** A test that scheduling and drawing a linked plan at five extents and counts makes no request to either compiler cache and starts no native emission. It first requires the build to have moved both counters. | `pixelflow-core/tests/resize_is_a_reschedule.rs` | none; pins L3 |
| 1 | **Merged** (`fae879758`): #1692, the single linker. | its own tests | none |
| 2 | The same law at the graphics level: `CpuField::bake` → `SceneLibrary::link` → `lattice.scene` → first frame, zero compiler requests and zero emissions. Add a `cold_start` report to `pixelflow-pipeline`: saturation, extraction, placement, emission, link and schedule time for a scene, and **frame time baked against JIT** on the portrait, the sphere and the menu at three extents. | new test; the report's output in `docs/results/` | none; makes it measurable. **Its frame-time table is the gate on step 7.** |
| 3 | Scene archives carry entries for every target of the architecture (tier and optional features, J7) and a header (ABI version, target, price checkpoint, digest of text). `link` checks it and refuses by name. `PF_PRICING` stops being a build-environment read and becomes a recorded argument of `bake`. Bake twice, and on two machines, and compare bytes. | refusal tests; reproducibility test (L4, L5) | none; makes a baked scene shippable |
| 4 | The archive becomes KernelRef units with an `ExtentSpec::Dynamic` realization carrying the fields of §7.1, registered through `LinkRegistry`. Delete both archive formats, `aot::resident`, `aot::host_slot`. `schedule` refuses a point outside `Δ` (L6). `schedule` and `collapse` then live where `pixelflow-search` is not a dependency. | steps 0 and 2 unchanged; `linker_object_roundtrip`; the perturbation tests of §7.2 | none. The budget of §6.3 becomes a fact of the dependency graph. |
| 5 | Build glue: one function a build script calls to bake a list of roots and write the object and the generated `link` call, with the `unsafe` inside it. First production consumer in this tree: an example, then core-term's frame. | example in CI; step 2's test on the example | **An adopting application's first frame costs a link.** The 40 seconds moves to its build. |
| 6 | Contract rows come from the emitted residual and are symbolic in the counts. `LinkOracle` reads the same rows `schedule` reads. Delete `CostMatrix::from_term` on the source and its default trip count. | `symbolic_prices`; a test that the rows reprice to the scheduler's own total; `linker_lto_integration` | none. A parent's bake prices a unit by what it emits. |
| 7 | **Gated on step 2's frame-time table.** `compile_scene` on a raw field is `bake` then `link` in process. Delete the live resize path. | step 0's law on a live scene | A live resize stops costing a cold compile (§3: 1.3 s and 4.9 s on the portrait), and a repeated request stops re-running placement (0.5 s on a cache hit). Cold start is unchanged for applications that do not bake at build. |
| 8 | Coupled decision groups (§5.4). `bands.cover` and `uniform_strip::Comparison` become groups of one. The bake builds the interaction graph from the extractor's reach sets, classifies joint alternatives by the corner test, solves monotone decisions for their breakpoint (§6.2), and reports frozen decisions with their regret bound. | the theorem against brute-force enumeration over a box; the two projection laws of §6.1; `uniform_strip` unchanged | none; frame time at sizes far from the reference |
| 9 | `pfc` bakes once. Decide R9 and delete `Saturate::optimize` or keep it. | `pf_to_dylib` | build time |
| 10 | A domain on the public verb; DENOTATION §5 and §8 updated; `bake_with_search` and the `_with_search` family folded into one verb. | signature baseline | none |
| 11 | One glyph coverage program: the atlas moves off literal-bound folds onto a uniform-bound fold over a bound arc table, with unroll factors as a retained decision. Then `Lattice::bake` leaves the application vocabulary. `PixelImage` separately. | glyph goldens; step 0's law on a text frame; R8's number | first text frame; core-term needs no compiler at run time |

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
| Glyphs of a font chosen at run time (core-term, the menu) | The atlas builds each glyph as a fold with literal bounds over its own table (`fonts/atlas.rs:176` → `vector/loop_blinn.rs:420`), so each glyph structure compiles. The menu's glyph build is 56 ms in §3. `vector/loop_blinn/program.rs` is already most of the way: every glyph value is a uniform, one program per piece count, with no user outside the module. | **Not a compile at all** (JP, 2026-12-26). One coverage program, baked once in `pixelflow-graphics`: the piece count is a schedule parameter, the arc table is a binding, and unrolling is a retained decision. A font from disk is data. This is an engineering step (§12, step 11), not a research question, and the hard rule does not break core-term once it lands. |
| An SVG read from disk at run time | Compiled on load | The same move as glyphs, a path table, or an explicit `bake`. `include_svg!` is unaffected. |
| A scene assembled by Rust control flow from run-time data (a level, `n` objects) | Composed, then compiled at first use | Three legal forms. Enumerate the roots at build. Or make the varying part data: a fold over an object table with a schedule count. Or select among baked arms with a uniform. A form the build never saw is refused. |
| `Kernel::at` with a warp chosen at run time | Composed, compiled | A warp whose *parameters* vary is a uniform and costs nothing. A warp whose *form* varies is a new root. |
| The `Automatic` frame policy | Adapts at run time and saturates again on resize (§3) | An argument of `bake`. No run-time adaptation. |
| `PixelImage` (PFP3) | Emits at load, without search | It emits, so it is outside the rule. It carries per-tier text or it calls `bake`. |
| Metal and WebGPU | Search, then the vendor's shader compile | The search moves to `bake`. The vendor's compile stays where the device is. |
| Tools, tests, examples, the research bins | Call the JIT | Depend on `bake`. Unchanged in substance. |
| The edit-run loop | Implicit JIT at first use | An explicit bake at start-up, off the engine thread (scene requests). It is as slow as today, and visibly so. |

The first draft of this table called glyphs the rule's largest cost. That
was wrong: the varying part of a glyph is a table and a count. The same
holds for the SVG and level rows wherever the varying part is data. What
still needs a compile is a new *form* the build never saw.

The cost of the rule is the third row. The alternative is a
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

**J7. Targets per artifact.** Bake for the guaranteed features of each
tier (two x86-64 targets, as `aot::compile` does), or for every optional
feature set (four today)? I recommend the guaranteed set until R10 says
otherwise.

**J8. The frame-time gate on step 7.** How much slower than the JIT may a
baked scene draw before the baked path is allowed to replace it? I
recommend none at the reference extent beyond measurement noise, and 5%
elsewhere in `Δ`.

**J9.** The four open items of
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
- **Frame time of a baked scene against the JIT.** Not measured, for any
  scene. This is the largest gap and it gates step 7.
- **Group sizes** (R3). §5.4's closed form is cheap only if coupled groups
  are small. That is an assumption taken from how linked scenes behave.
- **L4 and L6** do not hold in code (§4).
- **Band height and worker split** as a function of the host: taken from
  the review; I did not trace where the worker count enters.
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

## 15. The review of the first draft, point by point

| # | Point | Answer |
|---|---|---|
| 1 | "Saturation is schedule-invariant" contradicts 18 misses on resize | Conceded. Invariant for a fixed term only; placement chooses the terms and is now the first dependent decision. §5.3 |
| 2 | L2 holds only within tolerance | Conceded. L2 is a tolerance law, with L2′ for a single frame, and the reason for not restricting to traversal changes. §4 |
| 3 | One-swap optimality is false once a decision flips; regret was a lower bound | Conceded. Decisions are grouped by interaction; the projection is exact per group; the regret reported is an upper bound. §5.4 |
| 4 | The schedule point omits host facts | Conceded. `s` includes them; a split is stored with its denominator cleared. §4, §5.3 |
| 5 | A target is tier plus GFNI | Conceded. Four x86-64 targets. §4; J7; R10 |
| 6 | L6 has no code; L4 is unproven | Conceded. Status table in §4; steps 3 and 4. |
| 7 | No frame-time evidence | Conceded, and it is now a gate on step 7. §10; step 2; J8 |
| 8 | Cell grid, computed bounds, `Lattice::bake`, Metal and WebGPU | §10.2 and §5.5. Metal and WebGPU remain undesigned, and the document now says the one surface is the CPU's. |
| 9 | What happens to link-time inlining from #1689 | It is a bake-time operation only. §7.3 |
| 10 | The test pinned "no saturation request", not "no code generation" | Fixed: the test now also holds `emit::emission_count()` still, and requires the build to have moved it. |
