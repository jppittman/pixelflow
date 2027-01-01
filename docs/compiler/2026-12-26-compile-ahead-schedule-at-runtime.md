# Compile ahead of time, schedule at run time

**2026-12-26 · Design for decision.** One test is implemented (§12, step 0).
Verified against `fae879758` (origin/main, with #1689 and #1692 merged).
The measurements in §3 were taken at `c092108f9`, before #1692.

This is the fifth revision and a rewrite. The first four are in the
branch's history. They proposed that the build emit every alternative and
the run time choose among them. JP replaced that mechanism on 2026-12-26
(§1.1). An independent review of the first draft is answered in §15.

[Compiler paths](../COMPILER_PATHS.md) · [Denotation](../DENOTATION.md) ·
[Cost is a matrix](2026-12-22-expression-cost-is-a-matrix.md) ·
[Schedule parameters](../language/2026-12-23-schedule-parameters.md) ·
[Linked CPU scenes](2026-12-24-linked-cpu-scenes.md) ·
[KernelRef ABI](2026-12-26-kernel-ref-abi.md)

## 1. The design on one page

**The problem.** A game built on the engine blocks for about 40 seconds
the first time it shows a scene, and pays most of that again on a resize.
The engine decides how to compile a scene while the game is running. On a
scene in this tree, 81% of a 4.3-second cold compile is one search step and
1% is writing machine code (§3).

**The model.** Split the work by what it needs to know.

| When | What happens | What it needs |
|---|---|---|
| Build | All search: which equalities hold, which form to use, how the program factors. Emission of every piece of code that no loop count affects. | The description and the target |
| Run time, at setup and on resize | Evaluate how the loop structure depends on the loop counts. Emit that loop structure around the pieces. | The loop counts |
| Every frame | Bind the changing inputs and run. | The frame's values |

**The definition that makes the split exact** (JP): *on the CPU, the
schedule is everything that depends on the number of iterations of the
loops.* A lattice's width and height are the iteration counts of its two
loops. A fold's bound is the count of its loop. The worker split is the
count of the band loop. Nothing else is schedule.

**What is shipped.** Code for the pieces, which no count affects; and, as
mathematics, how the pieces are arranged as a function of the counts. No
code is shipped for an arrangement that might not be used.

**Recommendation.** Build it in two stages. Both remove all search from
run time.

1. *The whole program as one piece.* Ship the selected expression and its
   factorization. At run time, schedule and emit it with no search. The
   tree can already emit a selected expression without searching. From §3
   this is 1 to 2 ms on small scenes and roughly 60 to 165 ms on the game
   portrait, against 1.3 to 4.9 seconds now.
2. *Pieces with seams.* Ship each loop level's code already emitted, with
   a convention for where values cross between levels. At run time emit
   only the loops. A resize re-emits only the loops whose arrangement
   changed.

Stage 2 is gated on a frame-time measurement against stage 1 (§10.5).

What is JP's to decide is in §13.

### 1.1 Direction received

JP, 2026-12-26, in the order given. The first was dictated and relayed by
the Engineering Director; the rest were typed to this session.

1. "I want extraction at ahead of time too. I want […] AC in the ABI, and
   I want like a kind of projection at runtime. […] It uses the derivative
   information, the stuff that we derived at compile time, to figure out
   the runtime schedule dynamically. Does linking and all of that, and then
   is good to go. Should be like lightning fast."
2. "AC" is Ashenhurst–Curtis, the functional decomposition: "the
   factorization, the dependency information in the ABI."
3. There is one program for the fonts. Loops take uniforms as bounds, with
   polynomial cost models, so the bound-dependent part is all that needs
   deciding at run time.
4. The decision to unroll a loop can itself be deferred to run time, as
   part of the schedule.
5. "The definition of the schedule, as far as the CPU is concerned, is
   everything that depends on the number of iterations in the loops."
6. Do not emit speculative code that might not be used. "Store it in a more
   abstract mathematical form and then project. […] Here's how the schedule
   changes with the loop bounds. And then at runtime, here are the loop
   bounds, and you can incrementally say, here's the output code for just
   […] all of the stuff that depended on the loop bounds."

How this document reads them. These readings are mine until JP confirms.

| Statement | Reading | Where |
|---|---|---|
| 1 | No search of any kind at run time. "Derivative information" is §7.2. | §4, §7 |
| 2 | The factorization is a contract field the run time reads. | §6, §8 |
| 3 | A font loaded from disk is a table and a count, not a compile. | §5.4, §12 |
| 4, 5 | Unrolling, tail cover, storage and band split are one kind of decision: a function of trip counts. | §5 |
| 6 | The run time emits, but only loop structure. The artifact carries no code variants. | §4, §7 |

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
3. The linked-scene path, the only one that schedules without searching, is called only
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

### 4.1 The problem in plain words

An author describes a picture as a function of position and of a few
numbers that change each frame. To draw it, the description is turned into
loops over the pixels, with work inside them. Some of that work is the same
for a whole row, some for a whole column, some for the whole frame, and
some is a sum over a table whose length is only known when the program
runs.

Finding a good way to compute the picture is slow. But almost none of what
is found depends on how many pixels there are or how long the table is. The
arithmetic for one pixel is the same arithmetic in a small window and a
large one. What changes with the counts is the arrangement: which work is
done once and remembered, which loop it sits in, how a loop is split into
chunks.

So the slow part is done once, before the program runs, and it produces two
things. One is the code for each piece of work. The other is a description
of how the pieces should be arranged for any counts. When the counts
arrive, the arrangement is computed from that description and the loops are
written around the pieces. When a count changes, only the loops that
arrange differently are written again.

### 4.2 Nouns

| Noun | Meaning |
|---|---|
| Kernel `k` | `⟦k⟧ : D × U → T`. A function of coordinates and frame uniforms. Unchanged from [DENOTATION §1](../DENOTATION.md). |
| Target `t` | An ISA tier and a set of optional features. Fixes the prices `w` and the instruction semantics. On x86-64 that is four today: AVX2 and AVX-512, each with or without GFNI (`pixelflow-codegen/src/isa/mod.rs:182-222`). |
| Trip count | The number of iterations of one loop. |
| Schedule point `s` | The trip count of every loop: `s = (W, H, N₁ … N_k, bands)`. Width and height are the counts of the lattice's two loops. |
| Domain `Δ` | The box of schedule points an artifact serves. |
| Body | The code of one piece of the factorization. Straight-line. It mentions no trip count. |
| Factorization `Φ` | Which body reads which, and for each cut its bound set and its codomain size as a polynomial in `s` (§6). |
| Arrangement `a` | A loop nest over the bodies: which body sits at which loop level, which cuts are filled into storage, how each loop is covered and unrolled. |
| Price `P(a, s)` | The cost of arrangement `a` at schedule point `s`. A polynomial in `s`. |
| Compiled kernel `𝒜` | `(bodies, Φ, P)` for one kernel and one target, valid on `Δ`. |
| Plan | The arrangement chosen at one `s`, emitted. |

The schedule is everything that depends on a trip count, and nothing else.

The meaning of a compiled kernel forgets everything but the function:

```text
μ(𝒜) = ⟦k⟧ restricted to lattices in Δ
```

### 4.3 Verbs

```text
bake     : Kernel × Δ × Target → 𝒜         all search; emission of every body
link     : bytes → 𝒜  or a named refusal   no search, no emission
project  : 𝒜 × Δ → Arrangement             argmin over a of P(a, s); arithmetic
emit     : 𝒜 × Arrangement → Plan          writes loops around bodies; no search
collapse : Plan × U → T^lattice            bind and run
```

`schedule = emit ∘ project`. The JIT, in this design, is `link` followed by
`schedule`.

`bake` is [DENOTATION §8](../DENOTATION.md)'s `P` with its shape argument
widened from one shape to a domain and its output changed from finished
code to bodies and a description. Composition stays on descriptions: `at`,
`select`, arithmetic and folds are `Kernel → Kernel` and never optimize.
There is no composition of compiled kernels at run time (§5.3).

### 4.4 Laws

| | Law | Why it holds |
|---|---|---|
| L1 | `μ(bake(f ∘ g)) ≈ μ(bake(f)) ∘ μ(bake(g))` within the documented tolerance | `μ ∘ bake = ⟦·⟧` by the optimizer's soundness, and `⟦·⟧` is a homomorphism. Discharged at bake by the existing oracle tests. |
| L2 | Every arrangement of one artifact computes the **same bits** | All arrangements run the same bodies. Filling a cut and reading it back returns the value the body produced. Unrolling keeps one accumulator in the original order. |
| L3 | `project`, `emit` and `collapse` never search | By type: none takes a `Kernel`, and none can reach the search crate. |
| L4 | `project(𝒜, s)` depends only on `𝒜` and `s` | A resize does not depend on the previous size. `project(project)` is `project`. |
| L5 | Equal source, domain, target and compiler give equal bytes | Budgets are counts of rule applications. Ties break by a fixed order. |
| L6 | `link` returns an artifact or names what is missing | No path from a refused link to `bake`. |
| L7 | Outside `Δ`, `project` is a named refusal | `Δ` is part of the artifact. |

**L2 is an equality, and that is a consequence of JP's sixth statement.**
The earlier revisions retained alternative *forms* and could only promise
agreement within tolerance, so a resize across a breakpoint could change
low bits. With one set of bodies and no speculative code, nothing the
schedule chooses changes the arithmetic. Two *artifacts* of one kernel
still agree only within tolerance, as the as-if contract says.

What L2 costs is in §5.2: the choice between two different forms cannot be
a schedule decision.

**Which laws hold in code today.**

| Law | Status at `fae879758` |
|---|---|
| L1 | Holds, by the oracle tests. |
| L2 | Not applicable yet: no artifact has more than one arrangement except the linked scene's two tail covers, where it is not checked. |
| L3 | Holds for linked plans, pinned by §12 step 0. False everywhere else. |
| L4 | Holds for `SpanPlan::schedule` by construction; not tested. |
| L5 | **Unproven.** `aot::compile` shares one `RowSearch` across tiers, and `PF_PRICING` is read from the build environment (`isa/named_rows.rs:16`) without entering any digest. |
| L6 | Holds for KernelRef objects. The scene archive loader is `unsafe` and checks nothing. |
| L7 | **No code.** `SpanPlan::schedule` accepts any non-zero extent (`pixelflow-core/src/lattice/manifold/spans.rs:304`). |

### 4.5 Not concepts

- A compiled kernel is not a function of the extent.
- There is no "JIT path" and no "AOT path". There is `bake`, and there is
  `link` then `schedule`.
- A code variant is not a concept. An artifact has one set of bodies.
- The frozen e-graph is not an artifact. It is the build's scratch space.
- A Pareto set per sub-kernel is not a concept (§5.3).

## 5. What depends on a trip count

The definition is the test: a decision belongs to the schedule exactly
when its answer can change as a trip count changes. Three things follow.

- **The extent is not special.** `W` and `H` are trip counts like a fold's
  `N`. One mechanism serves all of them: a price that is a polynomial in
  the counts.
- **It is a definition for the CPU.** On a GPU the loops are the vendor's.
- **Two things that vary are not schedule.** A cache size is a fact of the
  target and sets prices. How often an `If` takes each arm depends on the
  frame's data. Neither is a count.

### 5.1 The price, and the test

With the target fixed, contract the operation matrix once: `c = M w ∈ ℕ⁴`,
one entry per dependency row (`∅`, `X`, `Y`, `XY`). This is
`OperationMatrix::contract` (`pixelflow-ir/src/operations.rs:66`). An
arrangement supplies visits `v(s)` and adds its own work: stores, reads,
loop overhead, retained bytes.

```text
P(a, s) = ⟨v_a(s), c⟩ + overhead_a(s)        a polynomial in s with integer coefficients
```

`Frequencies::contract` (`pixelflow-search/src/runtime/tiles/work.rs:121`)
is the first term. With symbolic fold counts, `c` is itself a polynomial in
them (`SymbolicRows`).

For two arrangements, let `δ = P(a) − P(b)`. `b` never loses to `a` on `Δ`
exactly when `δ ≥ 0` on `Δ`.

**Theorem (corners).** If `δ` is multilinear in `s` and `Δ` is a box, then
`δ ≥ 0` on `Δ` if and only if `δ ≥ 0` at every corner of `Δ`.

*Proof.* Fix all variables but one. `δ` is affine in the remaining one, so
on an interval it is least at an end. Repeat for each variable. ∎

For an unbounded side, substitute `u = W − W₀` and read off the
coefficients of `δ` in the shifted variables. All non-negative is the same
test with the far corners at infinity. It costs `2^(k+2)` evaluations for
`k` fold counts.

The bake uses this to delete arrangements that can never win, so the
description it ships is small. Where the test is not exact it is still
sound, because it only ever keeps too much:

| Departure | Treatment |
|---|---|
| The same count nested in itself, or a triangular bound: degree above one | Non-negative coefficients in the Bernstein basis of the box imply `δ ≥ 0`. In the multilinear case they are the corner values. Question R2. |
| `max(n − 1, 0)` in a fold's combine count | Split the domain at `N = 0` and `N ≥ 1`. |
| A floor or remainder, as in unrolling | Piecewise polynomial on residue classes. The bake does not need to pre-decide these: the run time evaluates the exact expression. |
| A refit of `w` | Invalidates every deleted arrangement. The artifact records the price checkpoint. |

### 5.2 The classification

**Does not depend on a trip count: decided at bake.**

| Decision | Why |
|---|---|
| Which equalities hold (saturation) | Depends on the term and the rules. The saturation cache key excludes extent and prices (`pixelflow-search/src/runtime.rs:1401`). |
| **Which form is extracted** | The price of a form does depend on the counts. But two forms are two sets of bodies, and shipping both is speculative code. So the form is chosen once, at a reference point in `Δ`, and the bake reports the regret of that choice over `Δ` (§5.3). This is the one place the design gives something up on purpose. |
| The factorization: which sub-kernels are cut out as pieces | A property of the chosen form (§6). **Which cuts are filled into storage** is the schedule's. Today these are one step, `Plan::frame`, run per extent, which is why §3 saw 18 new saturation misses on a resize under `Automatic`: re-placing changes the terms. Separating "what the cuts are" from "which are filled" is what makes saturation's input independent of the counts. |
| Variance of every value | A property of the term ([DENOTATION §7](../DENOTATION.md)). The counts change how often a row is visited, never which row a value belongs to. |
| Derivative lowering | Symbolic, after composition. Composition is complete at bake. |
| Constant folding, except the target-divergent rows | Those are declined on every host, so they stay in the body. |
| Instruction selection and register allocation inside a body | No count appears in a body. |

**Depends on a trip count: the schedule.**

| Decision | The price | Today |
|---|---|---|
| Fill a cut into a strip or plane and read it, or evaluate it in place | `in place = W H (b + N p)`; `filled = a + W (b + N p + t) + W H r` | `uniform_strip.rs`, for one X-only fold; frame placement, per extent |
| Loop order: rows outside columns, or the reverse | visits per row exchange | the sweep matrix (`pixelflow-codegen/src/program/lattice.rs:162-168`) |
| How a loop is covered: chunks and a remainder. Across a row this is spans and points. Across a fold it is unrolling. | `⌊N/u⌋ (u p + c) + (N mod u)(p + c)`, against `N (p + c)` | `bands.cover` for rows (`spans.rs:299`); a literal fold bound may unroll at bake; a run-time bound never does |
| Band height and worker split | linear in `H` and in the band count; stored with the denominator cleared, `H ≥ rows · bands` | `band_cover` (`pixelflow-codegen/src/jit_cache/images.rs`) |

Every row of the second table is an arrangement of the same bodies. That
is the content of JP's definition: the schedule moves work between loops,
and never changes the work.

### 5.3 Arrangements interact, and how that stays cheap

Decisions are coupled. Filling one cut changes whether filling another
pays, because they may share a reader or one may feed the other. The review
of the first draft gave the counterexample (§15, point 3).

Let `z ∈ {0,1}^D` be the binary arrangement decisions. The price has a
unique expansion

```text
P(z, s) = Σ over T ⊆ {1 … D} of  a_T(s) · Π_{i ∈ T} z_i
```

with each `a_T` a polynomial in `s`. Decisions `i` and `j` **interact**
when some `a_T` containing both is not zero. The interaction graph's
connected components are the **coupled groups**. `P` is a sum over groups,
so the cheapest arrangement is each group's own cheapest, exactly.

Under the earlier revisions every joint alternative of a group needed its
own linked code, so group size had to be capped hard. Now a joint
alternative is a row of coefficients. A group of `g` decisions costs `2^g`
polynomial evaluations at run time and no code. That moves the practical
cap from about 3 to about 10.

A group larger than the cap `G` is cut down by *freezing* decisions at
their reference value. The regret of a frozen set is bounded above by

```text
max over z of ( P(proj(z), s) − P(z, s) )        proj forces the frozen decisions
```

and each difference is one polynomial, so for multilinear prices its
maximum over `Δ` is at a corner. The bake reports that number. The same
bound, with "frozen" read as "the form not chosen", is the regret reported
for the extracted form in §5.2.

The interaction graph is found from the factorization: two decisions can
interact only if their cuts share a reader, or one cut reads the other.

**Why selection is at the root and not per sub-kernel.** A form pruned as
dominated in isolation can win once a sibling shares its work, and two
units can each refuse to fill a strip that pays when shared. So the bake
searches and factors the whole root, where sharing is visible. Nothing is
selected across a link boundary at run time.

### 5.4 What cannot be decided ahead of time, and its treatment

| Thing | Treatment |
|---|---|
| Derivative under a warp: `(Dwrt f).at(g)` means `∂(f ∘ g)` | Compose before baking. At a closed root this is today's behaviour. An opaque unit refuses `Dwrt` across it by name (`OptimizationError::OpaqueRef`). |
| Target-divergent folds | Left unfolded. A constant expression is in row `∅`, visited once per call. |
| Host ISA | One set of bodies per target of the architecture. `link` takes the host's or refuses. |
| A fold bound that arrives at run time | It is a trip count. One body serves every count, and how the loop is covered is chosen from it. What is lost against a literal bound is specialization on the table's *values*, since the data is no longer a constant of the term. |
| A computed or triangular fold bound | The code is unaffected. The price is not a polynomial in an argument, so the bake takes a declared estimate and freezes the decisions that read it. The kernel is not refused. |
| A font, SVG or level loaded at run time | **Data, not a compile** (JP's third statement). Glyph coverage is one program: the piece count is a trip count and the arc table is a binding. The tree is one step short of this: the atlas builds each glyph as a fold with literal bounds over its own table (`pixelflow-graphics/src/fonts/atlas.rs:176`), and `pixelflow-graphics/src/vector/loop_blinn/program.rs` has one program per piece count. §12, step 9. |
| A new *form* the build never saw | A new root. It needs `bake`. §13, J1. |
| Precision certificates over `X ∈ [0, W)` | `Δ` bounds `W`. Outside it, L7. |

## 6. The factorization

JP's "AC" is the Ashenhurst–Curtis decomposition (Ashenhurst, *The
Decomposition of Switching Functions*, 1957; Curtis, *A New Approach to the
Design of Switching Circuits*, 1962). Split a function's inputs into a
**bound set** `B` and a **free set** `F`. The function decomposes as

```text
f(B, F) = g(h(B), F)
```

exactly when its decomposition chart, one column per assignment of `B` and
one row per assignment of `F`, has few distinct columns. The number of
distinct columns is the **column multiplicity** `μ`, and `h` needs only
enough outputs to name `μ` values.

This is the object the schedule is made from. The bound set is a set of
loop variables, `h` is a body, `g` is the body that reads it, and `μ` is
how many cells `h`'s result occupies if it is filled. `μ` is a function of
the trip counts, so it is a polynomial in `s`: a value bound to `{X}` has
`μ = W`; a joint coordinate `x + σ·y` has `μ ≤ W + σ(H − 1)`, far fewer
than `W·H`. The factorization says *what could be computed once and
reused, over which loops, and at what size*. Which of those to actually
fill at given counts is the projection.

That is why it is the right thing to ship. It is the complete description
of how the loop structure can vary, with no reference to any particular
counts.

**What the tree builds is narrower than Ashenhurst–Curtis.** No
decomposition chart is built and no column multiplicity is computed. Each
implementation proves a *sufficient* cut structurally and bounds `μ` from
above:

| Cut | Bound set, and `h` | Proof | Where |
|---|---|---|---|
| Axis projection | A subset of `{X, Y}`; `h` is the identity | Variance: the value does not read the other axis | `pixelflow-ir/src/variance.rs`; the four rows of `OperationMatrix` |
| Fold scope | A fold's index; `h` is the work that does not read it | The same variance law, at each fold | `pixelflow-codegen/src/program/scopes.rs` |
| Joint coordinate | `{x, y}`; `h = a + b·x + c·y` with `c = σ·b` | Every path into the residual crosses the code; exact arithmetic on the extended grid | [joint coordinate classes](2026-12-25-joint-coordinate-classes.md); `pixelflow-search/src/runtime/tiles/coordinates/` |
| Bounded labels | `{x, y}`; at most two bounded integer labels | Every non-constant path crosses a label | `pixelflow-search/src/runtime/tiles/coordinates/bake/nonlinear.rs` |
| Word keys | At most five input bits; `h` linear over GF(2) | Exhaustive over all assignments in one packed word | `pixelflow-search/src/egraph/quotient/keys.rs`; [word cofactors](2026-12-26-word-cofactors.md) |
| Guard cofactors | Up to five predicates | Exact Boolean cofactors | `pixelflow-search/src/runtime/tiles/cofactor.rs` |

The joint-coordinate note states the limit itself: the proof gives a
sufficient partition, and distinct codes can still produce identical
colours. So the tree finds decompositions Ashenhurst–Curtis would find, by
proof rather than by chart, and misses any whose only evidence is the
chart. Only the word-key case is exhaustive, and only to five bits.

Two neighbours are not this method.
[Factoring as a port projection](2026-12-23-factoring-as-a-port-projection.md)
is how the matcher recognises `xy + zx`. The separation pass
(`pixelflow-search/src/math/separation.rs`) finds
`f(X, Y) = Σ uᵢ(X) vᵢ(Y)` from the rank of a matrix of mixed derivatives:
the real-valued cousin, rank in place of column multiplicity, and an
experiment.

**The code generator already has the pieces, under other names.** Its pass
chain is Nest → Own → Layout → Select → Allocate → Assemble
(`pixelflow-codegen/src/program/intent.md`). Nest assigns each definition
to the outermost scope that binds what it reads. A scope's definitions are
a body. The scopes and their nesting are an arrangement. Today all of it
runs together, per extent, and the trip counts are written into the code as
constants.

## 7. The run-time step

### 7.1 Project, then emit loops

`project` evaluates each coupled group's polynomials at the actual counts
and takes the least. The result is an arrangement: for each cut, filled or
in place; for each loop, its order, cover and unroll factor.

`emit` writes that arrangement:

- loop counters, bounds and branches;
- at each seam, where a value crosses from one body to another, the move,
  or the store and load if the cut is filled;
- the bodies, copied into place. A body has no relocations, so placing it
  is a copy. An unrolled loop is its body copied `u` times.

`emit` allocates no registers except loop counters, selects no
instructions, and never reads an expression.

**Incremental.** A plan records which arrangement each loop nest was
emitted for. When a count changes, `project` runs again, and `emit`
rewrites only the nests whose arrangement differs. A resize that crosses
no breakpoint changes two loop bounds and nothing else. By L4 the result
equals a from-scratch `schedule`.

### 7.2 The derivative information

Three things, and the artifact carries all three. Each is a derivative,
taken at bake, of something the run time would otherwise recompute.

| Derivative of | With respect to | What it is | What the run time does with it |
|---|---|---|---|
| A value | A loop variable | The bound set. `b ∉ var(v)` means `∂v/∂b = 0`: variance is the Boolean shadow of the derivative ([DENOTATION §7](../DENOTATION.md)). | Knows which loops a body may be hoisted out of. |
| A price | A trip count | The coefficients of `P` in shifted variables. For a multilinear price these are its finite differences. | Reprices by differences when a count changes, as `Difference::update` does now (`spans.rs:205`, `:334`). |
| A decision `δ` | A trip count | The sign of `∂δ/∂W` over `Δ`, by the corner test applied to the derivative. | When the sign is constant the decision flips at most once. The bake solves for the breakpoint and stores it with the denominator cleared, so the run time does one multiply-add and one comparison, and a small resize provably cannot flip a decision whose breakpoint is far away. |

This is "how the schedule changes with the loop bounds", stored as
numbers.

### 7.3 The budget

| Step | May loop over | May never loop over |
|---|---|---|
| `link` | units, bodies, table descriptors; each metadata byte once, for the digest | expression nodes |
| `project` | coupled groups; `2^g` joint alternatives per group, `g ≤ G`; terms of one polynomial, at most `2^(k+2)` | expression nodes, e-classes, operation columns, pixels |
| `emit` | loop nests whose arrangement changed; seams; body *bytes*, to copy them | expression nodes, instructions (it selects none), registers (it allocates none) |

Targets for a scene the size of the game portrait in §3, and what is
measured:

| Step | Target | Measured |
|---|---:|---|
| `project` at a new point | under 20 µs | 250 ns median, 333 ns at the 99th percentile, on the tree's linked-span fixture, which has one decision |
| `project` at an unchanged point | under 1 µs | not measured |
| `emit`, stage 1: the whole program as one body | about 100 ms on the portrait, 1 to 2 ms on small scenes | §3: scheduling plus emission is 165 ms and 60 ms on the two portrait runs, 1.3 and 1.8 ms on the small scenes. Those ran inside a JIT compile, not standalone. |
| `emit`, stage 2: loops only, cold | under 1 ms | **not measured; nothing to measure yet** |
| `emit` on a resize that crosses no breakpoint | under 10 µs | not measured |
| `link` | under 1 ms | 4 µs to read the fixture's manifest, without mapping text |
| Today, same scene, JIT | | 1.3 s to 4.9 s cold or resized; 0.5 s on a cache hit |

The fixture numbers are from a temporary probe on an M2 Max, NEON, release,
loaded machine, not kept in the tree.

**How the budget is held.** Wall time is not a CI assertion here. So:

1. **By type and by dependency.** `project`, `emit` and `collapse` take no
   `Kernel`, and the crate that holds them does not depend on
   `pixelflow-search`. In stage 2 it does not depend on the instruction
   selector or the allocator either.
2. **By count, in CI.** §12 step 0's test: no saturation request, no JIT
   cache request, no native emission started. For stage 1 the emission
   count is allowed and bounded: one per root per arrangement change. For
   stage 2, body emissions are zero.
3. **By the clock, in a report** (§12, step 2), per target, written to
   `docs/results/`.

## 8. What the ABI carries, and who reads it

The rule: **every field has a named reader at run time or in a parent's
bake, and a test that fails when the field is perturbed.** A field nothing
reads is deleted.

That rule comes from a finding. The KernelRef `Contract` has an optional
cost matrix (`pixelflow-codegen/src/linker/v1alpha1.rs:914`). At
`fae879758` it is computed from the *source* term (`CostMatrix::from_term`,
`:693`), not the emitted program; its fold trips are numbers baked at build
with a default of 32; `call_overhead` is always 0; and its one reader is
`impl LinkOracle for LinkRegistry`
(`pixelflow-codegen/src/linker/dynamic_link.rs:816-826`), inside the
search. Nothing on a scheduling path reads it. The scene archive is the
opposite case: it carries the symbolic rows of its emitted residual, and
`SpanPlan::schedule` reads them on every resize. It is not a KernelRef
unit.

### 8.1 The fields

| Field | Contents | Read by | Today |
|---|---|---|---|
| Signature | Domain and range sorts; uniforms, tables, and **trip counts as their own kind**, each with its binding stage | `link`; `project` (which arguments are counts) | Uniforms and buffers only. No stage. |
| Domain `Δ` | The box of counts the unit serves | `project` (L7) | Absent. `ExtentSpec::Fixed` only. |
| **Bodies** | Per target, the code of each piece. Stage 1: the selected expression, as wire IR, in place of code. Stage 2: emitted code. | `emit` | One whole loop nest per fixed extent. |
| **Seams** (stage 2) | For each body, where its inputs and outputs live: a register or a frame slot | `emit` | Absent. One allocator sees the whole program. |
| **Factorization** | The cuts of §6. Each: its bound set, its body, `μ` as a polynomial in `s`, its demand window and gates, and the edges by which other bodies read it | `project` (storage price); `emit` (loop level and storage shape); the plane cache (a resident plane is identified by its cut and the bits of its bound coordinates); a parent's bake (pullback through an argument map) | `DependencySummary { variance, cofactors: [Variance; 2] }` (`v1alpha1.rs:575-581`): the axis projection of the *result* only. The scene archive's `ProgramLayout` has the cuts, outside the ABI. |
| **Prices** | Per coupled group, one polynomial per joint arrangement, in shifted variables; breakpoints for monotone decisions; the identity of the price checkpoint `w` | `project`; a parent's bake, through `LinkOracle` | A constant matrix of the source term. |
| Tables | Immutable table bytes | `link` | Scene archive; out of band for svg. |
| Assumptions | Total, pure, derivatives lowered or opaque | `link`; a parent's bake | Present. `NO_DWRT_REQUIRED` is defined and never read. |
| Digest | Over every field above, with the ABI version | `link` | `cache_digest` over the key and checkpoint only. |

No e-graph is carried. In stage 2 no expression is carried either, for a
closed root.

### 8.2 The tests that prove the readers

- Perturb one price coefficient; the chosen arrangement changes at the
  count the arithmetic predicts.
- Change one cut's bound set from `{X}` to `{X, Y}`; the storage it would
  fill grows from `W` cells to `W·H`.
- Evaluate each group's polynomials at every point of a small box by brute
  force; `project` returns the least at each.
- **L2:** for every arrangement reachable in a small box, the output bits
  are identical.
- **L4:** schedule at `s₁` then `s₂`; the plan equals a fresh schedule at
  `s₂`.
- Bind the symbolic rows at three counts; they equal the rows of the same
  program baked with those counts as literals.
- Narrow `Δ`; `project` outside it is a named refusal.
- Flip the target tag, or one byte of a body; `link` refuses by name.

### 8.3 What this does to link-time inlining from #1689

#1689 and #1692 let a unit be resolved by inlining its wire body or by
keeping a reference to native code, with `LinkOracle` pricing the choice
during extraction. Both are search-time operations and both stay, **at
bake**. At run time `link` resolves by key and target. It does not inline
and does not consult `LinkOracle`. `LinkRegistry::global()` is consulted by
every production compile today (`pixelflow-codegen/src/pipeline.rs:188`);
afterwards by `bake`, and by `link` as a table lookup. An opaque unit can
be linked at run time only as a whole root, or inside a parent baked
against it.

## 9. How the recommendation was reached

Three candidates were scored by three independent judges (algebraist,
codegen mechanic, refactor), 1 to 5 on five axes.

| Candidate | Mean | Main finding |
|---|---:|---|
| A. Ship the frozen e-graph; extract at link time | 1.9 | Keeps extraction at run time, which is the measured cost |
| B. Ship a Pareto set of forms per unit; select and splice at link time | 2.9 | Per-unit sets do not compose (§5.3); the splice rebuilds a program the allocator refuses |
| C. Ship native code only; composition is calls | 3.5 | Trivial laws and start-up, but a callee recomputes row-constant work per batch |

All three judges proposed the same fourth design and ranked it first:
close the whole root at build, as linked scenes do, and pre-emit each
alternative. That was this document's recommendation through revision 3.

**The model in this revision is JP's and was not put to the judges.** It
keeps what they agreed on, searching the whole root at build, and replaces
the part they did not question, pre-emitted alternatives. Two of their
findings bear on it directly:

- The codegen judge found the batch call is built on NEON
  (`pixelflow-codegen/src/program/lower.rs:521`,
  `pixelflow-codegen/src/emit/aarch64.rs:994`) and that a callee recomputes
  row-constant work. Stage 2's seams are that problem without the call:
  bodies are copied inline, per loop level, so hoisting is kept.
- The same judge found no timer in the emit pipeline and no per-node
  measurement. Stage 1's cost is therefore read off §3's sampling, and the
  first thing step 2 does is measure it directly.

## 10. Recommendation

### 10.1 The one surface

```text
describe   kernel!, Kernel combinators, .pf                 Kernel
bake       one verb; a domain Δ and a target                Kernel → artifact
link       bytes → library, or a named refusal
schedule   library × trip counts → plan                     project, then emit loops
collapse   plan × uniforms → pixels
```

An author writes a scene as a function returning a field, names the domain
of counts it must serve, and bakes it. Where the bake runs is deployment.

What leaves the application's vocabulary: `compile_scene` on a raw field,
`Manifold::compile` at one extent, `bake_with_search` as a second verb, the
JIT cache as something observable, and the difference between "live" and
"linked" scenes. `Lattice::bake` leaves last, after glyphs stop needing it.

A manifold changes meaning: it is a kernel compiled for a **domain of
trip counts**, not at one shape.

### 10.2 The two stages

**Stage 1: the whole program is one body.** `bake` does everything up to
and including extraction and factorization, and writes the selected
expression, the cuts and the prices. `schedule` projects, then runs the
existing scheduling and emission on the selected expression. The tree
already emits a selected expression without search:
`FrameImages::extracted` (`pixelflow-codegen/src/jit_cache/images.rs`),
`emit_rows` (`pixelflow-codegen/src/jit_cache.rs`), and the load path of a
`PixelImage`. What stage 1 adds is that placement is in the artifact
instead of being recomputed, and that the emitter is reachable without the
search crate.

Stage 1 satisfies statements 1 to 5 of §1.1. It falls short of statement 6
in one way: it re-emits the bodies on every schedule. It is still worth
landing first. It removes every second of search with code that exists,
and it is the frame-time baseline: its code is what the JIT produces today.

**Stage 2: bodies with seams.** `bake` also emits each scope's body, with
a seam convention. `schedule` emits loops only. This is statement 6 in
full. It needs three things the tree does not have: the seam convention,
the loop emitter, and evidence that seams do not cost frame time.

### 10.3 How each existing path maps

| Today | Becomes |
|---|---|
| `kernel!` | Unchanged as a description. Whether its macro-time saturation still pays is R9. |
| `include_svg!` | A bake in a proc macro. Gains a domain in place of one extent per producer shape. |
| `pfc` | A bake from the command line. Loses its second saturation. |
| Linked CPU scenes | The proof that scheduling can be arithmetic. Their mathematics is kept: `LinkedRows`, `Difference`, the cover inequality. Their entries pre-emitted at a fixed 64-pixel span and a point are speculative code in the sense of statement 6, and are replaced when stage 2 lands. |
| `compile_scene` | `bake` then `link` then `schedule`, in process. A live resize becomes a reschedule. |
| Scene requests (`claude/compassionate-moser-62546c`) | Where an in-process bake runs, off the engine thread. |
| Glyphs and the terminal's cell grid | One baked coverage program; a font is data (§5.4). |
| Computed or triangular fold bounds | Baked like any other, with frozen decisions (§5.4). |
| `PixelImage` | Already stage 1 in miniature: it stores a selected expression and emits at load. It becomes an ordinary artifact. |
| Metal, WebGPU | **Not designed here.** The definition of the schedule is the CPU's. Their search moves into `bake`; the vendor's compile stays where the device is. They keep today's path until someone designs it. |

### 10.4 What it removes

- Search from every run-time path: placement per extent
  (`pixelflow-graphics/src/render/contract.rs:143`, `:177`), re-extraction
  and re-emission on a new shape (`Codes::with`,
  `pixelflow-core/src/lattice/manifold.rs:900-917`).
- The scene archive formats `0x50465302` and `0x50465304`, with
  `SceneLibrary::link`'s private resolver, `aot::resident` and
  `aot::host_slot`. One format, one loader, one registry.
- `CostMatrix::from_term` over the source term, and its default trip
  count.
- `pfc`'s macro-tier pass (`pfc/src/main.rs:88`).
- `bake_with_search`, `compile_pixel_bands_with_search`,
  `CpuScene::compile_with_search` as separate verbs.
- The per-piece-count glyph programs and the literal-bound glyph kernels,
  for one program.
- `PF_FRAME_POLICY`, `PF_COORDINATE_CLASSES` and `PF_PRICING` as
  environment reads. They become recorded arguments of `bake`.
- From the run path: `SATURATION_CACHE` and its two sizing switches, and
  the JIT cache as a compile cache. The run-time saturation call at
  `pixelflow-search/src/runtime.rs:1728` stays, reachable only from
  `bake`.
- Possibly `Saturate::optimize`, the second saturate-and-extract driver
  (R9).

### 10.5 The gates

Nothing here has drawn a production frame, so two measurements gate two
replacements.

- **Stage 1 replaces the JIT** only when a baked scene draws as fast as
  the JIT's at the reference point and at two other points in `Δ`. They
  should be equal at the reference point, since the code is the same. Away
  from it, the form was chosen for the reference counts, and the regret of
  §5.3 becomes frame time.
- **Stage 2 replaces stage 1** only when bodies with seams draw within the
  threshold JP sets (J5) of stage 1's single-allocation code. A seam is at
  least a move, and across a loop boundary it may be a store and a load.
  That cost is unknown.

Until a gate passes, the path it guards stays the default.

## 11. Questions for Research

**R1. Make the root's search finish, and bound it.** On the Rime impact
frame, how does the time in `extract_dag_over`'s shared pass grow with live
classes and shared producers? Is there an incremental formulation whose
cost per accepted edit is bounded by the edit's readers? This design moves
that cost to the build; it does not reduce it. Related and blocking: the
five wrong values with references by default
([a reference is a call](2026-12-21-a-reference-is-a-call.md) §4).

**R2. The exact test beyond multilinear.** For `δ` of degree above one in
a count, and for the floor and remainder terms of unrolling: are
non-negative Bernstein coefficients the right sufficient test, and how
much does it over-keep on the corpus?

**R3. How large are the coupled groups?** Over the corpus and the game's
frames, with `Δ = [64, 8192]²`: the sizes of the connected components of
the interaction graph of §5.3, and the regret bound of what must be frozen
at `G = 6, 8, 10`.

**R4. What does choosing the form once cost?** This is the price of L2
and of shipping no speculative code. Extract the same roots at four points
in `Δ`. How often do the extracted *forms* differ, and what is the regret
of the reference form at the others? If it is large for a class of
kernels, that class needs a declared narrower `Δ`, or a second artifact.

**R5. Price what runs.** Give `v(s)` for the arrangements of §5.2 as the
emitter will write them, including column sweeps, so the shipped
polynomials price the loops that are emitted.

**R6. Weights.** Should an artifact carry `M`, so a refit of `w`
re-decides without a re-bake, or `c = M w`, a quarter of the size?

**R7. Is `(a + b) / 2` good enough for `If`?** Not blocking.

**R8. Frame time of the one glyph program,** with its cover chosen at run
time, against today's literal-bound kernels and the per-count programs.

**R9. Does macro-time saturation of `kernel!` entries still pay** once the
root is baked?

**R10. Does GFNI move frame time** enough to justify four x86-64 targets
per artifact in place of two?

**R11. A decomposition chart for small bound sets.** The tree proves cuts
structurally and never computes column multiplicity (§6). For bound sets
of a few bounded integers, is building the chart cheap enough at bake to
find the cuts the proofs miss, and how many are there?

**R12. The seam convention.** Which values cross between loop levels on
the corpus, how many per seam, and what does pinning them to fixed
registers or slots cost the allocator inside each body? This decides
whether stage 2 can pass its gate.

## 12. Order of changes

| # | Change | Pinned by | Effect on the 40 seconds |
|---|---|---|---|
| 0 | **Restored on `Manifold` / `Lattice` / `Raster`.** A dedicated-process test that scheduling and drawing pre-compiled resident row spans, packed resizable frames, and polynomial-cost (`SymbolicRows` / `uniform_strip::Comparison`) schedules across extents and symbolic fold counts requests no saturation, no JIT cache lookup, and starts no native emission, while proving the build phase moved those counters. Full runtime loop-nest emission over symbolic counts (steps 3–10) remains follow-up. | `pixelflow/tests/resize_is_a_reschedule.rs`, `pixelflow-graphics/tests/resizable_packed_scene.rs` | none; pins L3 where it already holds |
| 1 | **Merged** (`fae879758`): #1692, the single linker. | its own tests | none |
| 2 | A `cold_start` report in `pixelflow-pipeline`: per phase, for the portrait, the sphere and the menu, with **scheduling and emission of a selected expression timed standalone**, and frame time at three extents. | **Done.** [The report](../results/2026-12-26-cold-start.md): emit alone is 1.6 to 4 ms on the sphere and menu with identical pixels; the portrait was refused by the emit-only path until its derivative carried its axis (the report's addendum: about 214 ms to first call stored against 1185 ms live, one run), and frame time needs an interleaved protocol before gate 1 can be read | none; replaces §3's sampled estimate of stage 1 with a number for the small scenes only |
| 3 | Separate "what the cuts are" from "which are filled" in frame placement, so placement at bake yields the factorization and the terms handed to saturation no longer depend on the extent. | `uniform_strip`, `coverage_contract`, zero saturation misses on a resize under `Automatic` | a resize stops re-saturating |
| 4 | The emitter takes prices as data, so it is reachable without `pixelflow-search`. | signature baseline; the dependency graph | none |
| 5 | **Stage 1 artifact.** `bake` writes a KernelRef unit carrying the selected expression, the factorization, symbolic prices from the emitted program, `Δ`, tables and a digest over all of it. `link` checks it. `schedule` projects and emits with no search. `PF_PRICING` becomes a recorded argument. Bake twice and on two machines; compare bytes. | step 0's law with emissions bounded at one per root; the tests of §8.2; reproducibility | **A baked scene's first frame costs a link and one emission: predicted 1 to 2 ms on small scenes and about 100 ms on the portrait, to be confirmed by step 2.** |
| 6 | Build glue: one function a build script calls to bake a list of roots, with the `unsafe` inside it. First consumer: an example, then core-term's frame. | example in CI | an adopting application's search moves to its build |
| 7 | **Gate 1**, then `compile_scene` on a raw field becomes `bake`, `link`, `schedule` in process. Delete the live resize path and the scene archive formats. | step 2's frame-time table; step 0's law on a live scene | live resize and repeat requests stop searching (§3: 1.3 s, 4.9 s and 0.5 s on the portrait) |
| 8 | Coupled groups in the artifact; breakpoints for monotone decisions; loop cover, including unrolling, chosen from the count; regret reported for frozen decisions and for the form. | the corner theorem against brute force; L2 and L4 tests | frame time away from the reference point |
| 9 | One glyph coverage program: a fold with its count as a trip count over a bound arc table. The atlas moves onto it. `Lattice::bake` leaves the application vocabulary. | glyph goldens; step 0's law on a text frame; R8 | core-term needs no search at run time |
| 10 | **Stage 2.** A seam convention per scope; bodies emitted at bake; a loop emitter; incremental re-emission. | L2 bit-equality against stage 1; body emissions at run time are zero; **gate 2** | `emit` falls from about 100 ms to loops only; a resize rewrites the loops that changed |
| 11 | `pfc` bakes once; decide R9; a domain on the public verb; DENOTATION §5 and §8 updated. | `pf_to_dylib`; signature baseline | build time |

Steps 2 to 6 are the critical path and need nothing from Research.

## 13. Decisions that are JP's

**J1. What the run path may contain.** Under the corrected model the
answer has three parts, and I recommend all three: it cannot reach
**search**; in stage 1 it holds the existing emitter; in stage 2 it holds
only a loop emitter. `bake` is a build-side library an application calls by
name. An unbaked root handed to the run path is a refusal that names it.

With fonts, SVGs and levels as data (§5.4), what this breaks is narrow: a
new *form* constructed at run time, which is a new root and needs `bake`;
the `Automatic` frame policy, which becomes an argument of `bake`; and the
tools, tests and research bins, which depend on `bake` and are unchanged in
substance. The softer alternative, a run path that may depend on the
search crate but does not call it by default, keeps "lightning fast"
resting on discipline.

**J2. A manifold is compiled for a domain of trip counts.** This changes
DENOTATION §5 and the three-objects sentence in CLAUDE.md. Confirm, and
name the verbs.

**J3. Authors state `Δ`.** Without a bound on the counts there is no exact
test, no regret figure and no precision certificate. Is a default
acceptable, and which?

**J4. One form per artifact. Decided: yes** (JP, 2026-12-26). §5.2 chooses
the extracted form once and reports its regret, because shipping two forms
is speculative code and breaks L2's equality. R4 measures what it costs.

**J5. The two gates of §10.5.** I recommend no loss beyond measurement
noise for gate 1 at the reference point, and 3% for gate 2.

**J6. A frozen decision whose regret bound exceeds a threshold:** warn in
the build output, or fail the build?

**J7. Targets per artifact.** The guaranteed features of each tier, two on
x86-64, or every optional feature set, four today? I recommend the
guaranteed set until R10 says otherwise.

**J8. The form of the build glue:** a build-script helper with the scene
constructors in their own crate, a proc macro, or `pfc` and `.pf` only.

**J9.** The four open items of
[a reference is a call](2026-12-21-a-reference-is-a-call.md) §7 are
unchanged by this design. Its per-row and per-batch entry question is now
the seam convention (R12).

## 14. Not verified

- **Frame time of a baked scene against the JIT.** Not measured, for any
  scene. Gate 1.
- **What a seam costs per frame.** Not measured. Stage 2 does not exist.
  Gate 2.
- **Stage 1's emit time.** Read off §3's sampling of scheduling plus
  emission inside a JIT compile. The codegen judge found no timer in the
  emit pipeline. Step 2 measures it standalone.
- **That the existing emitter can be driven from a stored selected
  expression plus a stored placement** for a full scene. It is done for
  rows and for `PixelImage`; I did not trace it for a packed scene with
  resident planes.
- **Group sizes** (R3) and **the cost of one form** (R4). §5.3's closed
  form and §5.2's trade both rest on these being small.
- **L2 as bit equality.** Argued from "same bodies, same accumulator
  order". No test exists, and FMA contraction across a seam is the case to
  check.
- **L5 and L7** do not hold in code (§4.4).
- **The game's 40-second scene.** Not reproduced; it builds against
  another checkout.
- **x86-64.** All measurements are NEON.
- **Band height and worker split** as a function of the host: taken from
  the review; I did not trace where the worker count enters.
- **Cross-compilation of a bake** from one architecture to another.
- **Metal and WebGPU.**
- The entry-point count (about 85) is two inventories that agree to within
  ten.
- The readings of JP's statements in §1.1.

Raw measurement output and the probe harnesses are in the shared notes
folder under `compile-split/`.

## 15. The review of the first draft, point by point

The review was of revision 1. Its points are answered against this
revision.

| # | Point | Answer |
|---|---|---|
| 1 | "Saturation is schedule-invariant" contradicts 18 misses on resize | Conceded. Placement chose the terms per extent. §5.2 separates what the cuts are from which are filled; step 3 implements it. |
| 2 | L2 holds only within tolerance | True of revision 1, which retained alternative forms. With one set of bodies L2 is an equality (§4.4), at the cost stated in J4. |
| 3 | One-swap optimality is false once a decision flips; regret was a lower bound | Conceded. Decisions are grouped by interaction, the choice is exact per group, and the regret reported is an upper bound. §5.3 |
| 4 | The schedule point omits host facts | The band count is a trip count and is in `s`. Cache sizes are target facts and set prices. §5 |
| 5 | A target is tier plus GFNI | Conceded. §4.2; J7; R10 |
| 6 | L6 has no code; L4 is unproven | Conceded, as L7 and L5 in this revision's numbering. §4.4; step 5 |
| 7 | No frame-time evidence | Conceded. Two gates. §10.5 |
| 8 | Cell grid, computed bounds, `Lattice::bake`, Metal and WebGPU | §5.4 and §10.3. Metal and WebGPU remain undesigned. |
| 9 | What happens to link-time inlining from #1689 | A bake-time operation only. §8.3 |
| 10 | The test pinned "no saturation request", not "no code generation" | Fixed: it also holds `emit::emission_count()` still, and requires the build to have moved it. |
