# A reference is a call until the e-graph inlines it

**Date:** 2026-12-21
**Status:** Proposal. Nothing here is built in the tree. §1's numbers come
from scratch worktrees of the engine at `c834c5be1` and Vesper at `4033b07`;
the experiments are described in §6 so they can be repeated.
**Author:** JP (the framing: "we have an inliner but no outliner"; "the
splice is the inliner"; "don't inline unless the e-graph tells you to"),
Claude (draft, measurements).
**Builds on:**
[composition-is-linking](../language/2026-09-09-composition-is-linking.md)
§3 (inlining is an e-graph rule), §5.1 (the gate), §5.2 (the calling
convention), §9 (the inline-everything curve);
[the-language-is-kernel](../language/2026-09-25-the-language-is-kernel.md)
§4, O1 (a reference is an optimization unit).

---

## The observation

The linker only inlines. O1 made a reference an optimization unit, which
changed *when* a body is spliced — after it is optimized alone instead of
before — and left *whether* unchanged: every body is spliced, and the emitter
receives one program. `program/lower.rs` and `program/lattice.rs` panic if a
`Ref` or an `Apply` reaches them.

So a unit is a boundary for the optimizer and for nothing after it. A frame
built from units saturates well and then hands the emitter everything at once.

## 1. What was measured

Vesper's Rime impact frame, one thread, NEON.

| | Today (`c834c5be1`) | Every `kernel!` entry a reference |
|---|---|---|
| Saturations | 993 | 661 |
| Quiesced | 46 | 383 |
| Outer term handed to the optimizer | 95,961 classes, 0 rule applications | 3,406 nodes |
| Outer term after extraction | — | 2,791 nodes |
| Largest unit | 95,961 classes | about 13,900 classes (four of them) |
| Saturation, total | 29.4 s | 2.5 s |
| Program after `link` | — | 133,515 nodes, from 1,241 bodies (376 warped) |
| Emit | runs, 154 ms per frame | `BudgetExceeded`, `regalloc/local.rs:1444` |

Three readings.

- **Today the frame is inserted and never rewritten.** 95,961 classes is past
  the class cap before the first rule; the frame runs on whatever insertion
  and extraction give it.
- **Units fix the optimizer.** More than half the units reach quiescence.
- **The frame does not render as units.** `link` rebuilds one program, larger
  than the one inlined at construction, and the allocator refuses it: it
  needs a general register to address a far spill slot and has none.

A larger budget is not the alternative. Raising the class cap 80× on the
pinned frame bought about 10% once (the first sweep finishing) and nothing
after; the frame never quiesced (`$P/sweep/results.txt`).

## 2. The decision

**A reference is a call. The e-graph may inline it.**

```
Ref(k)  ⟷  body(k)
```

That is composition-is-linking §3, with the default stated: the left side is
what is written and what compiles if nothing else happens. The rule taken
left to right is inlining; extraction chooses between the two forms by cost.
There is no pass ordering between inlining and hoisting because the inlined
body is simplified in the class it shares with the reference, in its real
context, before anything is chosen.

Five pieces make that true. The first four are optimizer work that mostly
exists; the fifth does not exist.

### 2.1 `kernel!` entries produce references

`emit/host.rs`, `kernel_from`: a term-valued entry returns
`Kernel::from_parts(arena, root).by_ref()`.

Open: `by_ref()` is `std`-gated and the emitter serves `no_std`; and it
interns in a process-wide store, whose growth per frame is unchecked when
keys include uniform defaults.

### 2.2 A unit carries what it reads

`passes::lift_applies` refuses to hold a warped reference whose referent
declares a uniform or a buffer, and expands it. On the frame that expanded 93
references (368,543 summed nodes) for the buffer alone.

- A referent's **uniforms** are slots of the composite. Closedness already
  excludes only coordinates and fold indices.
- A referent's **buffers** are carried on the composite
  (`with_buffer_data`). This is sound because a buffer is immutable (JP,
  2026-12-20, by decree). `DiscreteParam`, which rebinds a table under one
  identity, is a table-valued uniform and has to be treated as one; the
  experiment does not yet distinguish it.
- A warp that reads a fold binder still expands (15,419 on the frame). That
  is the unit law, not a gap.
- `compile_pixel_bands` (`lattice/manifold.rs`) links before optimizing. It
  must keep names, or no unit reaches the walk.

### 2.3 The inlining rule, gated by a price it can read

composition-is-linking §5.1 asks for the rule to be gated by the size of what
it would introduce, and records that the gate exists
(`EGraph::predicted_growth`). The rule itself is what is missing.

For this rule the price is not predicted or learned. It is recorded: a unit
was saturated and extracted alone, so its size is known before the rule
fires. The schedule is:

1. Record each unit's inserted classes and extracted cost when it is
   obtained.
2. Offer `Ref(k) → body(k)` smallest body first.
3. Refuse an application whose body does not fit the classes the parent has
   left. A refusal is the default holding, not an error.

This is the guided-traversal interface with a scorer that is a table lookup.
A learned scorer is for rules whose growth cannot be read off.

### 2.4 A surviving reference has a price

`egraph/cost.rs` prices a reference at 0 in its context, so extraction would
always keep it. It costs the call (§2.5) at each site, and its body once,
however many sites name it. composition-is-linking §9.1 has the break-even
with the call's cost as a parameter; this piece replaces the parameter with a
measurement.

### 2.5 The call (L5)

composition-is-linking §5.2, unchanged in substance:

- A unit compiles to a function: coordinate lanes in, result lanes out.
- The emitter has a call instruction. The allocator treats it as clobbering
  what that callee uses, which is known, since the callee was compiled first.
- An `Apply` is a call with warped arguments. The frame's 746 lifted warps of
  a few bodies become one body each and 746 argument set-ups.
- Each function is allocated alone. The refusal in §1 is one function with
  too much live at once.

One part is specific to this compiler. Work that is constant along a row is
hoisted out of the pixel loop. A callee entered once per batch must not
repeat its row-constant work per batch, so a unit has a per-row entry and a
per-batch entry, or its caller passes the hoisted values.

#### What the code generator has today

Read from the tree on 2026-12-21 (a read-only pass; nothing below was run).

- **One entry, whole extent.** `KernelFn` is
  `extern "C" fn(ctx, out, pitch)`. One call fills the frame; the row and
  column loops are inside and the extent is baked in. There is no per-batch
  entry, no vector argument and no vector return.
- **Hoisting is scopes.** A value sits in the outermost scope that binds all
  its binders: the body (once per call), the row fold (once per row), the
  column fold (once per batch). The column fold's `outer` list is exactly the
  set of values computed outside and read per batch — the environment a
  two-entry callee would pass between its entries.
- **The allocator has no clobbers and no fixed operands.** The only fixed
  registers are the three entry arguments. Every allocatable register is
  caller-saved (on NEON: v0–v7, v16–v31, x0–x17), on the stated ground that
  "a leaf kernel makes no call". v8–v15 and x19–x30 are never touched.
- **Loop-carried values are pinned to registers** (`plan_carries`, `kept`,
  `latch`): the column index, the output cursor, fold accumulators. A call in
  a loop has to home these in slots, or in the callee-saved vector registers
  generated code does not use.
- **`BL` is nearly there.** The 26-bit branch field and its patcher exist.
  The link register is never saved.
- **Context.** Generated code reaches uniforms and tables through one `ctx`
  pointer. A callee relinked to its caller's slot order can take the caller's
  `ctx` unchanged, at the price of being specific to that caller's layout.
- **A `Ref` under coordinate collapse already becomes `Apply(k, x, y)`** with
  explicit lane operands (`substitute_vars_with`), which is the call's
  argument list.
- **The refusal in §1** needs a frame past about 64 KiB and no free general
  register at the definition being spilled. It is a property of one very
  large function.

Three places would stop a reference before it reached any of this:
`legalize_front` expands every reference from the stored, unoptimized body;
a term holding a closed `Apply` takes the application search
(`tiles::frame`) and never reaches the unit walk; and `link` returns one
arena, with nowhere to put the optimized bodies it did not splice.

### 2.6 Who decides: the earlier reading, and what changes it

composition-is-linking §9.1 concluded the other way: "extraction prices
time, and time does not separate the two", so inline-or-call "is codegen's
(a unit's emitted size against its call-site count), after extraction,
rather than a rewrite". That was measured on units of tens to hundreds of
nodes, where it holds.

The Rime frame adds two things that ruler did not contain: an outer term that
cannot be rewritten at all when everything is inlined (§1), and an emit that
fails on size. Read together, there are two decisions, not one:

- **Whether to optimize across the boundary** is the e-graph's (§2.3). It
  changes time, which extraction prices, and it is bounded by the class
  budget.
- **Whether a reference that survives extraction is pasted or called** is
  codegen's, as §9.1 says: emitted bytes against call sites, and whether the
  enclosing function still allocates.

This note's title is the default for both. JP to confirm or overrule (§7).

## 3. What this does not do

- It does not make a body faster. A call costs time at each site
  (composition-is-linking §9: "what a call can buy is code size, not time").
  What it buys here is an optimizer that finishes, an emitter that accepts
  the program, and shared code under warps.
- It does not decide numeric representation. Ranges and steps in types,
  table lowering and narrow lanes are a separate design; a tabulated unit is
  a third thing a reference can become, beside inlined and called.

## 4. Defects found on the way

- **A composite equal to its referent links to itself.** A referent that
  reads no coordinate is its own composite at every warp; the lifted leaf
  then resolves to an `Apply` of itself and `link` recurses without bound.
  Fixed in scratch by keeping the plain name when the keys are equal.
- **Wrong values with references by default** (`pixelflow-compiler`, 24
  failures, most of them program keys; five are values):
  `derivative_under_warp` (two tests) and
  `kernel_typed_parameters::a_derivative_inside_an_argument_follows_the_warp`
  return 12 for 24;
  `rustc_is_the_oracle::an_argument_holding_a_fold_inside_a_fold_is_rusts`
  gives 156 for 132;
  `fold_is_kernel_over::a_baked_fold_is_its_terms_written_out` gives 0 for 1.
  Not diagnosed. These gate §2.1.

## 5. Order, and what decides each step

1. **The five wrong values.** References by default cannot land while a
   derivative under a warp is wrong.
2. **§2.2** in the tree, with its tests. Gate: the frame's outer term stays
   near 3,400 nodes and the self-reference case has a test.
3. **§2.5 for one shape:** a same-coordinates `Ref`, outside a fold, no
   derivative, on NEON, chosen by explicit opt-in and not by cost. In order:
   `Program::optimize` returns the bodies it did not splice; a
   `legalize_front` that keeps chosen references; `lattice.rs` and
   `lower.rs` accept them and lower to a `Call` op; `Inst::Call` (`BL`, link
   register saved); the allocator spills what is live across a call and
   gives a loop holding one no carried registers; a callee entry taking
   `ctx`, x and y and returning lanes, appended to the caller's code. The
   last two are most of the work. Gate: called output equals inlined output,
   and `ref_reuse_cost` gains a measured call column.
4. **§2.4**, from that measurement.
5. **§2.3.** Gate: the Rime frame renders, and its frame time is known.
6. `Apply`, folds, derivatives, the other targets.

Until step 5 there is no frame time for any of this.

## 6. Reproducing §1

`$P` is the scratch root used for the measurements,
`/private/tmp/claude-501/s/680914739476/scratchpad/perf`. It does not survive
a reboot; the changes are small enough to restate.

- Engine worktree `$P/pixelflow-ref` at `c834c5be1`, with: the
  `saturation-telemetry` feature on `pixelflow-search` in
  `pixelflow-codegen/Cargo.toml`; §2.1; §2.2 (three refusals removed from
  `passes/lift.rs`, buffers carried, the equal-key case); names kept in
  `compile_pixel_bands`.
- Vesper worktree `$P/vesper-ref` at `4033b07`, its `engine` link pointing at
  the above, with the scratch test `perf_scene_spin` in
  `$P/vesper-ref/src/fx/perf_scene.rs`.
- `$P/sweep/trace.sh <label>` builds, runs the impact and idle moments with
  `PIXELFLOW_SATURATION_TELEMETRY` and `PF_UNIT_TRACE`, and summarizes into
  `$P/sweep/ref_<label>/`.

## 7. Open, for JP

- §2.6: is inline-or-call two decisions (the e-graph's and codegen's), or
  does §9.1's reading stand and the e-graph stay out of it?

- Is the per-row / per-batch split of a callee two entry points, or values
  the caller passes?
- Does a unit's price count its body once per program, or once per compile
  cache?
- Does `DiscreteParam` become a uniform in the language, or stay a buffer
  with a marked exception to the decree?
