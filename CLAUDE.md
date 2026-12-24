# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**core-term** is a GPU-free terminal emulator built on PixelFlow, a pull-based functional graphics engine using CPU SIMD.
**pixelflow** is an eDSL built on rust isomorphic to the typed lambda calculus.
**pixelflow-graphics** is a graphic library built using the aforementioned eDSL.
**pixelflow-runtime** offers a platform agnostic runtime for applications using pixelflow rendering.
**actor-scheduler** offers a user space cooperative scheduler for actor model based libraries/applications

## Critical Constraints

- **NO TERMINAL LOGIC GOES IN PIXELFLOW.** PixelFlow is a general-purpose graphics library being extracted to its own crate/repo. Keep it terminal-agnostic.
- Exporting direct manipulation of fields from pixelflow-core is strictly forbidden. Construct compute kernels at load time and render them.
- **NO RAW LANE ARITHMETIC.** Do not perform raw operations on SIMD values without explicit direction. ALWAYS build the arena — `Kernel` values and the `kernel!` macro — and let the compiler emit the instructions.
- **SIMD is an implementation detail.** pixelflow-core holds no vector type and no width. The one width in the workspace is the JIT's (`pixelflow_codegen::jit_vector_bytes()`), and which tier that is — AVX2+FMA as the floor and AVX-512 where the host has it on x86-64; NEON on aarch64 — is decided once, at process startup, by CPUID (`pixelflow_codegen::isa::detect`), never by build flags (docs/codegen/2026-09-22-the-isa-is-decided-at-startup.md). Nothing outside `pixelflow-codegen`'s emitters names a lane. Do not change that. pixelflow-core is an algebra; writing it should look like Halide, not assembly. Nothing crosses the compiled kernel's ABI as a vector: a collapse is `fn(ctx, out, pitch)`. Today the lattice's rows, batches and lanes are folds the kernel is wrapped in before it is scheduled (docs/archive/plans/2026-09-16-collapse-is-a-fold.md); that is the CPU schedule baked into a target-agnostic crate, and it moves into the CPU backend's own pass chain (docs/language/2026-10-15-kernels-evaluate-kernels.md §3).
- **Minimal public API** - Do NOT change visibility of internal APIs without explicit permission. Keep `pub(crate)` and private items encapsulated. Compose `Kernel` values instead of exposing internals.
- **Subtract before you add.** The good version of a primitive is reached by removing machinery, not stacking it. If a type's signature already refuses the wrong shape, you don't need a macro, a lint, or a doc to forbid it — the opinion lives in the types. Reach for a new dependency or a new abstraction only after subtraction has failed.

- **The control plane is 64-bit.** Every index, id, count, extent and bound describing *a program* — `ExprId`, `ValueId`, a fold's ends, a binder slot, a class id — is 64 bits wide. A narrower one needs a **documented reason that came from a profiler**, in the type's own doc, naming the measurement. "It fits today" is not a reason, and neither is a byte budget: see `ExprData`'s size test (`pixelflow-ir/src/expr.rs`), which measures a node and is explicitly not a width to design against.

  This is not about memory being free. It is about **which mistake is recoverable**. A control-plane value sized to the biggest program anyone has written so far is a limit on what the language can express, discovered later by someone whose program is bigger — and by then it is load-bearing. `Fold`'s `u16` ends capped a reduction at 65,535 terms because a 16-byte node budget, itself only "whatever the largest variant then needed", was mistaken for a requirement. The design was tuned on a psychedelic shader and broke on a glyph.

  The **data** plane is the opposite and stays narrow on purpose: `f32` lanes, `u32` pixels, ISA-defined encoding fields (`imm12`, `rel32`, register numbers). Those widths are dictated by the hardware or the format, not chosen by us, and they are what the SIMD work is for.

- **Arithmetic is finite, and `f32` is a choice.** Integer, bit-matrix and finite-field (GF(2), GF(2⁸)) arithmetic are first-class in pixelflow, for pixels, for training on CPU, and above all for the compiler's own evaluation of its cost matrix. **This is settled: do not re-argue it, and do not default to `f32` or ask for proof that integers belong.** Read `docs/language/2026-12-22-arithmetic-is-finite.md` before touching arithmetic; §0 is the rulings and §6 the objections already answered. What gets broken most easily:
  - *The type names the algebra.* Use only the laws that algebra has. Integers mod 2³² are a ring, not a field (2 has no inverse). `min`/`max` distribute over saturating unsigned `+`, not over wrapping `+`.
  - *Dependency and reachability are OR of ANDs.* XOR of ANDs, which is what GFNI computes, cancels a pair of paths and drops a real dependency.
  - *Tables and matrices are operands*, replaced without a recompile. The cost model picks among low-level operations; an operation does not inspect its table to pick instructions.
  - *Rounding is an explicit step.* In an exact algebra, forms that differ by a tolerance are separate candidates and never share an e-class.

- **Denote before you build.** Say what a thing *means* — as a mathematical object, in the type system — before writing the code that manipulates it. Design is choosing the denotation; the implementation is then obliged to it. Where this codebase is good, it already works this way: `Lattice`/`DiscreteManifold` are a representable functor whose law is written down (`index(collapse(f)) = f`), and that law is *why* a buffer can BE a manifold rather than merely back one.

  Where it is bad, the meaning lives in a comment instead of a type, and every such place has cost us a bug. One `f32` lane carries continuous values, integers, and bit patterns at once — `OpKind::is_bitwise_domain()` exists to recover at runtime what a type would have given for free, and a mask (all-ones, i.e. NaN read as a number) is one careless fold away from corruption. `Var(u8)` means a coordinate axis or a reduce binder depending on magic ranges — it used to mean a manifold-param slot as well, and that third meaning went out with the macro parameter that needed it. `push_reduce` encodes an `OpKind` as a `Const(f32)`. Each convention held right up until the optimizer grew strong enough to violate it — **a convention written in a comment is an invariant something else will eventually break.**

  So: **when you extend a type's meaning, extend its type.** The escape hatch — "reinterpret is free", "this operand must be a literal", "these coordinates are in the caller's space" — is the moment to pay. Afterwards it is a bug hunt rather than a refactor, and the fix arrives as a runtime guard defending what a type should have made unrepresentable. Prioritize by whether a wrong value would be *silently* representable: a domain confusion produces plausible pixels and deserves a type; an out-of-range index that panics on the next line does not.

  The procedure is `.claude/skills/denotational-design/SKILL.md`: the problem in plain English (Abbott), a meaning and a law for each of its nouns and verbs (Elliott), then code in which the algebra is invisible (Pike). Run it forward before building anything new, and backward when symptoms converge — a desloppify review's roots each carry the brief it starts from, and a `/simplify` run that keeps meeting the same recurring parameters or name family is the same signal.

### Floating point at the edges

**Rust already ships reasonably fast IEEE-754 arithmetic.** `f32::min`,
`f32::round`, ordered comparisons — correct, conformant, and quick enough for
almost everything. Reaching for pixelflow *is* the decision that "almost
everything" excludes you: the library exists because conformant-and-quick was
judged inadequate on performance grounds. So the trade is made deliberately and
in one direction — **the language gives you the instruction.** Edge-case IEEE
conformance is not on offer, and code that needs it should compute that part in
scalar `f32` where it is already available and already fast.

That is the whole contract. The tables below are reference material for what the
instructions do, not a list of defects, and nothing here should be "fixed" by
spending hot-path instructions to match scalar Rust.

Behavior every target agrees on, pinned by
`pixelflow-codegen/tests/transcendental_jit.rs`:

| Op | Behavior |
|---|---|
| `Lt`, `Le` | ordered — false for NaN |
| `Eq`, `Ne` | **exact** comparison; NaN never equal, always unequal |
| every comparison's *result* | an **all-ones** lane for true, all-zero for false — a mask, never `1.0` |
| `exp`, `exp2` | saturate past ±126 exponents rather than overflowing to `inf` |

A mask is a bit pattern, not a number, and that is a load-bearing distinction:
`If`'s final **select** is a bitwise blend on every backend
(`andps`/`andnps`/`orps`, `vpternlogd 0xCA`, `BSL`) and `BitAnd`/`BitOr` are
literal bitwise ops. (The blend is the last step of `If`, after both guarded arms, not a
path of its own — see "`If` guards its arms" below.) Spell a
true mask `1.0` and `mask & 1.0` is `0x3f800000`, which blends `7.0` against
`9.0` into `4.5` — a value neither branch held. So a constant mask is its own
literal: `Lit::Mask(bool)` (`pixelflow-ir/src/lit.rs`), beside `Lit::Real(f32)`,
and the folder's comparison arms yield one. A mask is never spelled as a float,
the e-graph keys a constant by its typed value, so a true mask and the NaN that
shares its lane are two e-classes, and the backend is the one place a mask
becomes bits (`Lit::bits`). A word is its own literal too: `Lit::Int(i32)`, which
is what `TruncToInt`, `Bits`, the integer ops, the shifts and `BitAnd`/`BitOr` of
two words fold to, and only `Bits` takes a real's bits as a word. The folder's
"refuse non-finite results" guard therefore sees only reals, and
`OpKind::is_bitwise_domain()` matters to it for `If` alone, which hands a
non-finite arm through; `Float` of a word that reads as an infinity or a NaN is
left unfolded. The predicate lasts until every node has a type of its own.

Behavior that differs by target, because the instructions do:

| Op | x86 | aarch64 |
|---|---|---|
| `Min`, `Max` (NaN operand) | `(a OP b) ? a : b` → the **second** operand | `FMIN`/`FMAX` **propagate** NaN |
| `Min`, `Max` (opposite-signed zeros) | operand order → the **second** zero | `FMIN` picks `-0.0`, `FMAX` picks `+0.0` |
| `Gt`, `Ge` (NaN operand) | unordered (imm8 6/5) — **true** | `FCMGT`/`FCMGE` ordered — **false** |
| `Round` (exact tie) | nearest-**even** (imm 0x00) → `round(2.5) == 2` | `FRINTA` ties-**away** → `3` |
| `Round` (`-0.5 ≤ x ≤ -0.0`) | `-0.0` (sign preserved) | `-0.0` |
| `Recip`, `Rsqrt` | `rcpps` ~12 bits; `vrcp14ps` ~14 | `FRECPE` + one `FRECPS` step |
| `MulAdd` | **one** rounding (`vfmadd231ps`; every selectable tier has FMA3), under any register pressure | one (`FMLA`) |
| `TruncToInt` (NaN, or `x >= 2^31`) | `cvttps2dq` → **`i32::MIN`** (integer indefinite) | `FCVTZS` **saturates**; NaN → 0 |
| `Shl`, `Shr` (count outside `0..32`) | count > 31 zeroes the **whole** destination | immediate carries into `immh` → decodes as **`.2D`**, crossing lanes |

(This table had a third column, for a combinator tier that evaluated the same ops in Rust one
SIMD batch at a time. That tier is retired — see
`docs/archive/plans/2026-09-06-kernel-with-a-lattice.md` — so there is one answer per target.)

The `Recip` row is the reminder that "target" is finer than "architecture": it
differs between *ISA tiers of the same machine*, which is what
`cargo xtask isa-matrix` exists to keep honest. `Recip`/`Rsqrt` are
estimates — only ever guaranteed close, never equal — so no argument to them is
ever foldable. `MulAdd` is the opposite case and is *not* fold-refused: an FMA
instruction is on every selectable tier (the x86-64 floor requires FMA3),
and the emitter always uses it, whatever the register pressure. The folder
and the oracle round once too (`libm::fmaf`); a differential check bounds the
product's rounding as tolerance rather than skipping the point.

Unifying any row costs instructions — x86 has no ties-away rounding mode, and
NaN or signed-zero blending is a compare plus a select — so none of them are
unified. Portable code should not depend on a single row's answer;
`OpKind::fold_is_platform_specific(args)` marks them, and is value-aware because
the divergence is: `min(1.0, 2.0)` is perfectly foldable, `min(-0.0, 0.0)` is
not. Note `==` cannot see the signed-zero case (`-0.0 == 0.0`), so compare bit
patterns — `1.0 / x` turns it into `+inf` versus `-inf`.

**The one thing this does not license: folding on the wrong machine.** Constant
folding runs on the *build host* at macro-expansion time while the constant
executes on the *target*, so folding a row from the second table bakes the build
machine's answer into a binary that runs somewhere else. That is not a
speed-for-conformance trade — it is simply the wrong value for that target — so
`ConstantFold` declines those cases. Everything else folds.

Corollary, easy to get wrong: **within a target, the optimizer may still produce
a different answer than the unoptimized code.** `Min`/`Max` are not commutative
on NaN (`min(1.0, NaN)` vs `min(NaN, 1.0)` differ on x86), yet the e-graph
installs commutativity for them. That is sound precisely because no value was
promised; it would be a miscompile the moment anything promised one.

The rule that follows from all of it: **take what the hardware gives, and never
hand-roll something worse.** The retired combinator tier's `Round` was the
worked counter-example — `(x + 0.5).floor()`, two instructions where `roundps`
is one, and not any IEEE rounding mode (`round(-1.5)` was -1 there, -2
everywhere else). Slower *and* wrong is never the trade.

### Precision is on the table; range is not

The trade above buys speed with *accuracy* — an answer close to the true one,
off in the last bits. It never licenses an answer **outside the function's
range**. `sin` returning 8.64e8 is not an imprecise sine, it is not a sine; no
budget was saved by computing it, and nothing downstream can recover from it.
So range is a hard property, asserted with no tolerance, while accuracy is a
tunable. It is pinned on the JIT by `pixelflow-codegen/tests/trig_range_jit.rs`,
which replaces the claim `pixelflow-ir/tests/trig_range.rs` made through the
since-deleted scalar interpreter.

Where a function cannot be computed over the whole input type, it gets a
**documented domain** and returns **NaN** outside it. `sin`/`cos`/`tan` are
defined for `|x| < TRIG_DOMAIN` (2²⁰); beyond that, Cody-Waite argument
reduction stops being exact, and full-range Payne-Hanek reduction costs far
more than the polynomial it would protect. Past 2²⁴ the question is meaningless
anyway — `ulp(x)` exceeds 1 radian, so an f32 no longer names a phase.

NaN specifically, and not a clamp into `[-1, 1]`: a clamped value is a wrong
answer wearing a right answer's clothes. That is precisely how the reduction bug
survived — the JIT and the `eval_scalar` oracle (since deleted, along with
every same-form suite built on it) ran the *same* expansion, so they agreed
bit-for-bit on the garbage and every same-form equivalence test
passed, while outputs in the 1e2–1e6 range slipped under the `>1e30`
"ill-conditioned" filter and were admitted as valid training labels. A
same-form check cannot see a shared-definition bug; only an external bound can.
This is the no-silent-failures rule in a data-parallel setting, where a lane
cannot panic but a NaN does propagate.

Two consequences of that domain, both pinned by tests rather than left to drift:
`sin(-0.0)` is `+0.0` (the reduction's last step is `Sub(-0.0, -0.0)`; the
all-positive split that would preserve the sign costs 15× the drift across the
whole domain), and `asin`/`acos` must guard `|x| ≤ 1` explicitly, because the
expansion's `sqrt` is the fast one — it *has* to select 0 for a non-positive
radicand, since `rsqrt(0)` is `inf` and `0·inf` is NaN, which also silently
turns an out-of-domain argument into `atan2(x, 0) = ±π/2` unless you stop it.

Corollary for the two-tier structure: **one definition, imported, not restated.**
`sin` had four copies, each with its own range reduction — the two reachable
ones had the same bug and had drifted to different polynomials besides. The
expansion in `pixelflow-ir`'s `passes` is now the only definition; the copies
went with the tiers that held them. A copy is a future divergence.

### Philosophy

- **Pull-based rendering**: Pixels are sampled, not pushed. Nothing computes until a lattice demands it.
- **A kernel with a lattice is the evaluation API**: `Kernel` describes, `Manifold::compile` specializes it at a shape, `Lattice::collapse` tabulates it. There is no per-batch entry and no interpreter.
- **SIMD as algebra**: users write equations; the compiler owns the loop nest, the hoisting, the pack and the register allocation, and emits the assembly. Lane width is never in the vocabulary.
- **The Fixed Observer**: Camera is at origin. Movement is achieved by warping coordinate space.
- **The language is a DAG**: the fold is its one binder, and no fold's bound is a function of a coordinate (X, Y) or of a lattice binder. A bound is a value placed by its variance: a literal is the fold's data, which extraction may unroll; a per-call count is a uniform, computed once per call, so one program serves every count; a count is an integer in `0..=2²⁴`, and a fold with a bound that is not one is NaN, up to the optimizer's rules unsound at NaN (Linear JP-12) (docs/language/2026-10-20-a-bound-is-a-value.md).
- **Zero allocations** - No per-frame heap allocation (ping-pong buffer strategy).
- **Platform on main thread** - Especially macOS Cocoa (Apple requirement).

## Workspace Structure

Cargo workspace with 15 member crates:

| Crate | Purpose |
|-------|---------|
| `pixelflow-core` | Lattices, the compiled `Manifold`, `collapse`, and the cell grid. Targets x86-64 and aarch64 only — no portable/scalar fallback — and holds no vector code of its own: the ISA tier is the JIT's, decided at startup. Edition 2024. |
| `pixelflow-compiler` | Proc-macro front end: `kernel!` and `kernel_raw!`, parser, sema, arena lowering, then optimization as an `Optimize` value over the arena. Edition 2024. |
| `pixelflow-ir` | Shared IR. `ExprArena` (sole IR), OpKind enum, the `Kernel` value/AST. |
| `pixelflow-codegen` | Expression graphs to machine code: per-ISA emitters (x86-64 AVX2 and AVX-512, aarch64 NEON), the startup ISA decision (`isa`), register allocation, executable memory, the JIT compile cache (`jit_cache`, `CompiledKernel`). Runs the optimizer itself, so a compiled kernel is never obtained unoptimized. |
| `pixelflow-graphics` | Font loading (TTF, SDF), colors (`Rgba8`, `Color`), the packed frame program, analytic 3-D scenes. |
| `pixelflow-svg` | `include_svg!`: an SVG document as a kernel whose producers were compiled at build time and linked into the binary (`pixelflow_codegen::aot`). |
| `pixelflow-ml` | Graphics ML experiments (harmonic attention, SH feature maps). Not part of the compiler cost model. |
| `pixelflow-search` | E-graph optimization. Rewrite rules, saturation, static latency-prior extraction, rule provenance + hindsight labeling, the saturation Guide. |
| `pixelflow-pipeline` | Measurement harness. JIT bench session, corpus generation (quarantine/split/mint), Guide-program research bins. |
| `pixelflow-runtime` | Display drivers (macOS Cocoa, X11, Metal; Web WASM driver exists but can't compile yet — pixelflow-ir's JIT emitter has no wasm32 backend), input handling, vsync, render pool. |
| `actor-scheduler` | Priority channels with `troupe!` macro. Control > Management > Data lanes. |
| `actor-scheduler-macros` | Procedural macros for actor system. |
| `core-term` | Terminal application: PTY management, ANSI processing, terminal emulator, key translation. |
| `xtask` | Build tooling: macOS app bundling (`bundle-run`), codegen tasks. |
| `desloppify` | Review tooling: per-rule code review over a unit, the diagnosis and synthesis passes over its findings, and the model backends behind them. Not part of the rendering pipeline. |

Each crate and each `mod.rs` directory carries an `intent.md`: what the module
is, owns, never does, and is behind on (`docs/process/2026-10-15-intent-lives-with-the-module.md`).
Read the module's before changing it. The role personas (algebraist, numerics,
language mechanic, refactor, reviewer) live in `.claude/agents/`.

## Core Concepts

What every object below *means*, with its laws and the list of what is not a
concept, is one page: `docs/DENOTATION.md`. This section is the working summary;
the denotation wins where they differ.

### The Manifold Abstraction

Three objects and one verb:

```text
Kernel ──Manifold::compile(extent)──▶ Manifold ──Lattice::collapse──▶ DiscreteManifold
```

A **kernel** is the description (an arena fragment with a root), a **manifold** is that
kernel compiled at a lattice's shape, a **lattice** is the domain, and **collapse** is the
one verb that produces numbers. Kernels compose as values: `Kernel::at` contramaps
coordinates, `Kernel::select` is the conditional, `Kernel::dx`/`dy` differentiate
symbolically, `Kernel::sum_over` and friends are bounded reductions.

A **discrete kernel** — a kernel on a lattice, a value, which may be tabulated in
memory — is a different type from a continuous one; lifting between them is explicit
(docs/language/2026-10-15-kernels-evaluate-kernels.md §2). There are no bound buffers and
no memory reads in the language.

### Actor Model

The actor architecture separates input from rendering:

Priority lanes: **Control > Management > Data**

Control/Management prioritize latency over throughput.
Control creates backpressure by timing out senders who are too aggressive. If the timeout exceeds a threshold, an error is returned, likely causing a crash.

### Compiler Pipeline

```
Source → Parser → Sema → Arena lowering → Optimize → Rust TokenStream
            ↓                                 ↓
          Scopes                   E-graph + latency prior
```

Two representations, the AST and `ExprArena`, and **optimization runs on the arena**.
It used to run on the AST — `kernel!` went AST → e-graph → extracted DAG → back to a
synthesized AST → and only then to the arena the e-graph had already built and discarded.
Each boundary was a place two stages could disagree about what the language is, and three
defects were found there in one week, every one a stage accepting what a later stage
refused. See docs/archive/plans/2026-09-08-macro-tier-is-arena-native.md.

Both macros are `expand(input, optimizer)`; the optimizer is the only difference, and
"do not optimize" is a value rather than a skipped branch — `kernel_raw!` passes
`Identity`. Both emit code that rebuilds an `ExprArena` at load time as a `Kernel` — zero
params gives a `Kernel`, N params a builder closure that folds them in as constants.

**The macro tier does not resolve `Dwrt`.** A surviving `Dwrt` is what makes the chain
rule work under composition: `Kernel::at` warps by substituting into `Var` leaves, so the
warp reaches the `Dwrt`'s operand and differentiates the warped function. Saturation
*would* resolve it (the chain rule is in the rule set, and a `Dwrt` is priced so the
extractor never keeps one), so the macro tier declines any term carrying one and the
runtime tier lowers it at bake time, after composition. Resolving derivatives at expansion
time was a miscompilation for four months, visible only under a warp, and the production
glyph kernels escaped it by coincidence — a `&` mask made the e-graph decline their arena.
`pixelflow-compiler/tests/derivative_under_warp.rs` is the guard.

The compiler uses e-graphs (equality graphs) to find optimal instruction sequences:
1. **Build e-graph** from the arena
2. **Saturate** by applying rewrite rules (associativity, FMA fusion, etc.)
3. **Extract** minimum-cost implementation using the **static latency-prior cost model**
   (`CostModel::latency_prior()` — handwritten per-op cycle estimates, the only policy;
   both tiers choose it through `env_extraction_policy()`)

A learned NNUE extraction cost model was tried (2026-07 to 2026-09) and measured a tie with
the static table on schedule-free expression kernels (the workshop paper on branch
`claude/workshop-writeup`, PR #1072, closed without merging — not in this tree; see
docs/compiler/2026-09-01-schedule-cost-model-denotation.md for the citations and numbers in-repo).
That closed its *shape* — a bag-of-edges MLP predicting total cost in place of the table — not
the idea: extraction is where codegen's schedule choice will be made, and a non-additive
schedule cost belongs there as a residual over the table. The shape is deleted (history in
VCS); the seams it needs are kept — the `Reranker` trait over the swap-refinement search
(`egraph/extract.rs`, no implementation shipped), the prior-seeded `OpEmbeddings`, the typed
edge stream, and per-node variance classification (`Extraction::chosen_variance`). The
successor is denoted, not built: docs/compiler/2026-09-01-schedule-cost-model-denotation.md.
The e-graph also records **rule provenance** (node origins + union journal,
`pixelflow-search/src/egraph/provenance.rs`), enabling hindsight labeling of which rule
applications were load-bearing for an extraction (`labeler.rs`) — the substrate for the
successor program, the saturation Guide (docs/archive/plans/2026-08-31-guide-design-revision.md).

### ExprArena

One term representation, two phases (docs/compiler/2026-12-14-one-term-two-phases.md). `ExprArena` is the **open** phase: a graph still being built or rewritten — e-graph extraction, the passes, codegen's lowering, rewrite rule templates. A kernel's layout (`Rooted<ExprData>` plus its declarations) is the **finished** phase. A reader of a term takes a `Term` — `k.term()` or `arena.term(id)` — and gets one answer from either phase. Nothing maps a `Kernel` to an arena: a kernel enters an open pass by `ExprArena::splice_term(k.term())`, at that pass's own boundary, and an arena becomes a kernel by `Kernel::from_parts`. The old `Expr` (Arc-based tree) is deleted.

## Development Workflow

### CI is the gate

**Green CI is permission to submit.** Not one signal to weigh against your own
judgement — the gate itself. A change that passes goes in; do not hold it back
for a second opinion, and do not attach caveats about what the suite might not
have covered. An advisory reviewer is advisory *because* it does not block: if
a signal is worth blocking on, it belongs in CI, where it blocks.

The corollary is where doubt goes instead. **A gap in CI is a check to write,
not a caveat to attach.** Noticing that no job can catch some class of bug is a
finding about CI's design, and the deliverable for that finding is a test, a
lint, or a job — something that fails next time, for everyone. Prose in a PR
description warns one reader, once, and then is never read again.

And the corollary to that: **when a bug ships green, the retrospective is about
the gate, not the author.** "Should have looked harder" is not a finding.
"This class of bug is invisible to every job we run" is one, and it has a fix.

A CL that touches only `docs/` and Markdown skips the build-and-test jobs
(`scripts/ci-change-scope.sh` classifies the diff; the four metadata jobs still
run). The skip is a job-level `if`, so the required checks report "skipped" and
merge; a workflow-level `paths-ignore` would leave them pending.

**That last sentence is true of a scalar job and false of a matrix one**, which
cost three docs-only CLs (#1233, #1207, #1215) weeks of being unmergeable. A job
skipped by its own `if` never expands its `strategy`, so it reports one check
run under the *unexpanded* template name — literally `Test on ${{ matrix.os }}`.
The name branch protection requires, `Test on ubuntu-latest`,
is never reported, and "never reported" blocks exactly
as hard as "pending". So the `test:` matrix job carries no job-level `if`: it
always runs and always expands, and the docs-only guard sits on each of its
steps. A new step there needs the guard, or it runs on a docs-only CL whose
checkout step was skipped.

Shift left where it is cheap, and *measure* the cheapness rather than assuming
it. A check that costs an hour presubmit belongs in postsubmit — but a fast
fraction of it usually belongs presubmit, and finding that fraction is the
work. `xtask isa-matrix --smoke` is the worked example: per ISA tier
(`PIXELFLOW_ISA=avx2|avx512`, one build for both), running only the crates
whose output *is* per-tier machine code costs about a minute against several
for the whole workspace, because the build those tests need happened once, for
the lint.

### Which tests to run

`cargo test -p <crate>` while iterating, `cargo test --workspace` once before
pushing, and nothing wider: CI runs every feature, OS and ISA tier, and
postsubmit runs what is too slow for either. Do not run the workspace suite
after each edit. A test has 30 seconds; one that needs more is made cheaper or
goes to the postsubmit tier. The tiers, and what each slow test is worth, are
in `docs/process/TESTING.md`.

### Build Commands

```bash
cargo build                       # Auto-detects display driver
cargo build --release             # opt-level=3
cargo build --profile dist        # LTO, strip, codegen-units=1
cargo test -p pixelflow-core      # While iterating: the crate you are changing
cargo test --workspace            # Once, before pushing (about a minute)
cargo bench -p pixelflow-core     # Benchmarks
cargo run --release -p core-term  # Run terminal directly
cargo bundle-run            # macOS bundled app
cargo bundle-run --features profiling  # Flamegraph on exit
```

### Build Profiles

- **dev** - opt-level=0, panic=abort, except the compiler (`pixelflow-ir`, `pixelflow-search`, `pixelflow-codegen`) at opt-level=1: the tests spend their time in it (docs/process/TESTING.md). The former opt-level=1/2 workaround for deeply nested expression-template types is obsolete: the JIT-first `Kernel`/`ExprArena` architecture superseded that layer (see `docs/language/2026-07-20-kernel-unification.md`).
- **release** - opt-level=3, panic=abort
- **bench** - LTO, codegen-units=1
- **dist** - LTO, strip, codegen-units=1, panic=abort

### Workspace Lints

```toml
[workspace.lints.rust]
unused_must_use = "deny"  # Can't ignore Results with `let _ =`

[workspace.lints.clippy]
let_underscore_must_use = "deny"  # Catches `let _ = expr` on #[must_use]
must_use_candidate = "warn"       # Suggests adding #[must_use]
```

All errors must be explicitly handled. No silent failures.

### Toolchain

- **Rust stable** (configured in `rust-toolchain.toml`)
- The JIT's ISA tier is detected at process startup by CPUID, not by build flags — no `-C target-feature`, no `build.rs` probe
- Platform features automatically selected based on OS

### SIMD Backend Selection

Decided once per process, at the first compile, by `pixelflow_codegen::isa::detect()`
(`pixelflow-codegen/src/isa/`): on x86-64 the widest of AVX-512 (needs `avx512f`,
`avx512dq` and `avx512bw`) and AVX2 (needs `avx2` and `fma` — the floor; a host below it is
refused with the missing feature named), on aarch64 NEON. There is no SSE2 tier
and no scalar fallback. GFNI, which no tier implies, is probed on its own, and the
tier plus that extension is the *target*. `PIXELFLOW_ISA=avx2|avx2+gfni|avx512|avx512+gfni|neon`
names a target exactly (a bare tier has no extension) among those
the host can run (diagnosis, and how `xtask isa-matrix` runs every x86
target on one machine); naming one the host cannot run is refused, never
downgraded. Ahead-of-time code uses only what its tier guarantees (`aot.rs`). The width follows the tier (`pixelflow_codegen::jit_vector_bytes()`)
and nothing else in the workspace holds one. See
docs/codegen/2026-09-22-the-isa-is-decided-at-startup.md.

## Code Style

- **Clarity over comments** - Refactor unclear code rather than explaining it
- **Rustdoc (`///`)** for public API, **`//`** for WHY not what
- `match` over `else if` for enums
- Functions < 4 arguments (group into structs), and no three adjacent ones of one type.
  A tuple or an array is not a group: it hides the names. Name the group
  (`scripts/check-signatures.sh`; its baseline only shrinks)
- No boolean arguments (use enums or separate functions)
- `#[expect(lint, reason = "...")]`, never `#[allow]`: an expectation fails once it is stale
- Named constants, no magic numbers
- **Name vs namespace** - When a function name stacks several concepts
  (`compile_arena_dag_jet` = compile + arena-dag + jet), ask: is this a *name*
  or a *namespace*? A namespace inside a name is a smell — it usually means the
  concepts want to be a module, a method on a struct, or a builder, not suffixes
  on a free function. Especially watch for an accreting family of `*_with_ctx`,
  `*_scanline`, `*_jet` variants: that's the cue to introduce the struct/builder.
- **Fold before you dispatch** - a fold leaves fewer live possibilities than
  it found: `if x > 0.0 { x *= -1.0 }` takes "any sign" down to
  "non-positive", and needs no `else` because there is nothing left to say.
  Dispatch does the opposite — it keeps every case alive, and each surviving
  case is carried by everything downstream of it. So these are not two peers
  with separate jobs: fold wherever the cases can be collapsed, and reach for
  `match` (over an enum, or a trait) only for the ones that genuinely cannot
  be. An `else` doing double duty is usually a fold that wasn't taken.

  Guard clauses and early returns are this rule at function scope, and the
  strongest fold available: a `return` doesn't collapse a case into another,
  it deletes the case outright — and it takes the join point with it, which
  is why `else` stops being *discouraged* in code written this way and starts
  being unsayable. Nothing rejoins, so nothing can attach. A function reads as
  a proof: discharge, discharge, discharge, conclude. By the last line exactly
  one case is still inhabited, and the code handling it asks no questions
  because every condition was already spent above it. Flat control flow is the
  symptom of this; eliminating cases is the reason.

  **Branchless is the limit**: no case survives to runtime at all, because one
  expression is correct for every input. It is what this codebase is made of —
  a comparison yields a mask rather than a `bool`, and the language is a DAG
  whose one binder, the fold, has no bound that varies with a coordinate — so
  take it wherever the hardware offers it. `If` is
  **not** an example of it, however much it looks like one; see "`If`
  guards its arms" below. What it does not license is hand-rolling a
  *worse* branchless form than the instruction already there: the retired
  `Round` expansion (`(x + 0.5).floor()`, two instructions where `roundps` is
  one, and not any IEEE rounding mode) is the worked counter-example, and
  "Floating point at the edges" above is the long version.

  **`If` guards its arms.** `If(m, a, b)` compiles to exactly: `if any(m)` runs
  the true arm's own block, `if !all(m)` runs the false arm's own block, then one
  select. The guards are read at runtime, per batch, so a mixed batch runs both
  arms before the select. An arm that owns nothing (a constant, or a value the
  condition or the other arm also reads) has no block and no guard. Both arms
  stay live until the select, so `If` is dispatch, not a fold. There is no
  uniform-only path, no blend-only path and no mispredict pricing, and nothing in
  the compiler estimates how often `m` is true. See
  docs/language/2026-10-15-kernels-evaluate-kernels.md §1. The version before it
  bought a branch per `If` by pricing mispredicts and searched the schedule for
  contiguous arms (`emit/guards.rs`, deleted): 73% of a glyph bake to find 282
  bytes (docs/results/2026-09-10-glyph-bake-hump.md).

  Extraction prices `If` as `cost(m) + (cost(a) + cost(b)) / 2 + cost(select)`.
  That cost chooses among equivalent forms; it never changes which batches run
  which arm.
- **Platform `cfg` is encapsulation, not sprinkle** - a platform-predicate
  `#[cfg(...)]` (`target_os`, `target_arch`, `target_family`,
  `target_feature`, `target_pointer_width`, `target_endian`, `windows`,
  `unix`, or a bare arch/os name like `aarch64`/`x86_64`/`wasm32`) is only
  allowed to (1) gate a whole file or module — `#![cfg(...)]` at the top of a
  file, or `#[cfg(...)]` directly on a `mod foo;`/`mod foo { ... }` item — or
  (2) select a platform implementation as a single-line dispatch item in
  `mod.rs` (e.g. `#[cfg(aarch64)] pub use native::Foo as PlatformFoo;`).
  Scattering it on an individual `fn`/`struct`/`impl`/field inside an
  otherwise platform-agnostic file means the platform split is `grep -r cfg`
  instead of a file boundary, and the two halves silently drift back into
  each other's file. Put the platform-specific code in its own file and
  select it once, at the seam. Enforced by `scripts/check-cfg-encapsulation.sh`
  (CI job `cfg-encapsulation`), baselined against pre-existing violations in
  `scripts/cfg_encapsulation_baseline.txt` — new violations fail, old ones
  are tracked, not silently regenerated as debt.
- **No new platform/web forks or target checks without explicit human authorization** -
  Do not write platform-gnostic code or introduce new `wasi`/`wasm32`/`target_os`/`target_arch`
  checks outside the three target-selection seams:
  1. `pixelflow-codegen/src/mod.rs` (CPU ISA and GPU codegen: `x86_64`/`aarch64`/`wasm32`, `metal`/`webgpu`),
  2. `pixelflow-core/src/lattice/` (`lattice/backend/mod.rs`, `lattice/mod.rs` — `LatticeBackend`),
  3. `pixelflow-runtime/src/platform/` and `pixelflow-runtime/src/engine_troupe/launch/` (OS drivers: `linux/`, `macos/`, `web/`).
  Do not add a web-only crate, file, or API without a Linux **and** macOS parallel, and never gate out the JIT, threads, rasterizer, or shared graphics/runtime modules on a platform ("no-JIT / no-threads" exclusions are forbidden). All browser host glue lives inside `pixelflow-runtime/src/platform/web/`.
- **New implementation of an existing category → trait first** - Before
  adding a second way of doing something the codebase already does one way,
  check whether that category is already a trait. If it is, implement the new
  behavior as another `impl`. If it isn't, that's the signal the first
  implementation was written before anything needed to vary — extract a trait
  around the existing implementation *first*, then add the new one as a
  second `impl`. Don't grow the second implementation as a parallel free
  function, a copy of the first, or a mode flag/enum bolted onto it. Worked
  example already in this tree: `pixelflow-codegen`'s `RegisterAllocator`
  trait with `LinearScan` as its one `impl` — a second allocator is a second
  `impl RegisterAllocator`, not a fork of `LinearScan`.

  This is "fold before you dispatch" at type scope, which is why the two rules
  don't contradict each other. A case matched at twenty call sites is live at
  all twenty; extracting a trait moves the distinction to the one point where
  the concrete type is chosen, and every use downstream goes unconditional —
  it calls a method rather than taking a branch. Dispatch that happens **once,
  at construction** is not what the fold rule is warning about; dispatch
  **repeated at every use** is. Same factoring as a guard clause, one level up:
  put the case at the boundary so the interior is straight-line.

  That also ranks the ways of varying behavior. A `match` over an enum, or a
  monomorphized generic, settles the case at one point and leaves every use
  unconditional. A `Box<dyn Trait>` does not — it pays the dispatch per call,
  at every use, which is the shape this rule is against; on a hot path it is
  usually better as one of the other two.

## Common Patterns

### Using the `kernel!` Macro

```rust
use pixelflow_compiler::kernel;
use pixelflow_core::{Kernel, Lattice};

let circle = kernel!(|cx: f32, cy: f32, r: f32| {
    let dx = X - cx;
    let dy = Y - cy;
    (dx * dx + dy * dy).sqrt() - r
});

let unit_circle: Kernel = circle(0.0, 0.0, 1.0);
let plane = Lattice::frame(64, 64).bake(&unit_circle);
```

Use `kernel_raw!` to skip optimization (for benchmarking exact expression forms).

### Composing Kernels

```rust
let warped = k.at(&Kernel::x().mul(&Kernel::constant(2.0)), &y);
let selected = mask.select(&if_true, &if_false);
let radius = Kernel::x().mul(&x).add(&y.mul(&y)).sqrt();
// A scalar that is the same at every sample is an argument, not an axis.
let breathing = radius.mul(&clock.kernel());
```

### Actor Message Sending

```rust
handle.send(Message::Control(MyControlMsg))?;    // Highest priority
handle.send(Message::Management(MyMgmtMsg))?;    // Medium
handle.send(Message::Data(MyDataMsg))?;           // Lowest (backpressure)
```

## Platform Notes

### macOS
- Cocoa MUST run on main thread
- `cargo bundle-run` creates `CoreTerm.app`
- PTY I/O: kqueue-based on dedicated thread

### Linux
- X11 via the `x11` crate (feature-gated with `display_x11`)
- Requires: `libx11-dev libxext-dev libxft-dev libfontconfig1-dev libfreetype6-dev libxkbcommon-dev`
- PTY I/O: epoll-based

## Debugging Pitfalls

- **Different kernels on two machines**: the tier is the CPU's, so an AVX-512 host and an AVX2 host emit different code by design. `PIXELFLOW_ISA=avx2` on the wider host reproduces the narrower one, and `PIXELFLOW_ISA=avx512` a host with no GFNI; the `pixelflow-pipeline` journal's fingerprint records the target a measurement ran on.
- **Unexpectedly slow**: the tier is not a build setting, so `RUSTFLAGS`/`target-cpu` change nothing about the emitted kernels. Check `PIXELFLOW_ISA` is not set to a narrower tier than the host has; `core-term` logs the target it selected at startup. There is no scalar tier to "fall back" to — see `xtask isa-matrix`.
- **"this CPU lacks `avx2`" at startup**: the floor. The JIT emits AVX2+FMA or AVX-512 on x86-64 and nothing narrower; the refusal names the feature, and there is no override that lowers it.
- **Cocoa main thread panic**: Ensure `pixelflow_runtime::run()` called from `fn main()`, not a spawned thread.
- **Looking for `Field`**: there is none. pixelflow-core holds no vector; the width is the JIT's (`pixelflow_codegen::jit_vector_bytes()`). Compose `Kernel` values and collapse them; there is no per-batch value to hold.
- **Why did the e-graph pick that?**: Build with `--features saturation-telemetry` (e.g. `cargo run -p core-term --features saturation-telemetry`) and every production saturation run — macro-tier `kernel!` expansions and runtime-tier `Lattice::bake`/glyph bakes alike — appends a JSONL record (budget, stop reason, cost, wall clock) to `$PIXELFLOW_SATURATION_TELEMETRY` if set, else stderr; see `pixelflow-search/src/telemetry.rs`.
- **A kernel built differently on two machines?** By design it should not be, and a difference is worth investigating — but it is engineering intent, not a promise to callers: output is promised only within tolerance (`docs/process/2026-10-13-tests-check-the-as-if-contract.md`, item 4). Production saturation budgets are denominated in **rule applications** (`SaturationConfig::max_applications`: 20,000/80,000 blitz/rapid; classical 200,000, rising to 2,000,000 with the input's inserted classes past 625), plus the minted-id cap (`max_minted`: e-class ids ever minted, which only rises) and the iteration cap — all three deterministic functions of the input, with the tier read off the class count the input inserts to. Wall clock is **not** a budget dimension; it is `SaturationConfig::safety_ceiling` (30s/120s, classical 300s–3,000s), a fail-loud assertion that **panics the build** rather than silently truncating saturation and emitting a worse kernel. A panic there means the budget is wrong for that input or the host is pathologically slow — investigate it, don't raise it. `PIXELFLOW_SATURATION_CEILING_MS` (ms; `0`/`off` disables) overrides the ceiling *for diagnosis only*: it can change whether the build panics, never which kernel is emitted. See `docs/archive/plans/2026-09-01-production-budget-determinism.md`.
- **Need rule provenance (origins, union journal, derivation ancestry, the hindsight labeler)?**: build `pixelflow-search` with `--features provenance-journal` (default OFF; `pixelflow-pipeline` and `pixelflow-search`'s own tests enable it already) — without it, `Provenance::origins`/`applications`/`unions` and friends don't exist as types, they don't just return empty; `Saturation::application_count()` (the saturation budget's denominator) stays available either way. The journal is chosen when the graph is built: `Optimizer::egraph()` keeps one exactly when an observer is attached, and a graph built without one has no journal to query (`EGraph::provenance()` is `None`).

## Execution Notes

- **Hot paths:** the loop nest is inside the emitted code — one collapse call per stripe, not one per row or per SIMD batch
- **Glyph caching:** a glyph bakes once into a tile of the glyph atlas, which the cell-grid kernel samples (`fonts/atlas.rs`)
- **Glyph coverage:** the exact area of the pixel under ink, `min(|Σ_p σ_p·A_p|, 1)` — one fold over a table of monotone quadratic arcs, each piece's area `A_p` written in closed form (`fonts/loop_blinn.rs`, `RisingArc::pixel_area`; `fonts/monotone.rs`). Nothing integrates: the IR, the e-graph and `kernel!` have no integral (deleted 2026-09-29 — a closed form is a formula to write down, not a derivation to rediscover under a saturation budget). The closed form bakes the ±½ pixel in the kernel's frame, so a glyph kernel is correct under translation only — a scaling `at` covers a pixel of the wrong size
- **Antialiasing:** is the area — no ramp, no distance. `Kernel::dx()`/`dy()` remain the symbolic derivatives, resolved before emission, for a kernel that does ramp on a distance
- **One kernel per scene:** four channel kernels compile together, so shared geometry is emitted once

## Cost Model and the Guide (offline, supervised)

Two learned programs have had their code removed here, each with its record in the tree:
- The AlphaZero-style self-play/critic/REINFORCE loop, removed July 2026 after a four-agent
  audit found it methodologically unsound (docs/compiler/2026-07-07-guided-saturation-redesign.md).
- The extraction head (learned NNUE cost model for extraction): its shape was deleted in
  September 2026 after it tied the static table on schedule-free kernels (workshop paper on
  branch `claude/workshop-writeup`, PR #1072, closed without merging — not in this tree); its
  denotation — schedule cost as the analytic table plus a learned residual that reranks
  extractions — is kept behind the `Reranker` seam and specified in
  docs/compiler/2026-09-01-schedule-cost-model-denotation.md, which also carries the citations and
  numbers in-repo. Not built until codegen gives the e-graph schedules to choose.

What remains:
- The static latency prior (`CostModel::latency_prior()`) is the extraction cost model.
  `pixelflow-pipeline`'s `measure_latency_prior` example and `jit_bench` (`BenchSession`,
  median-of-samples, sentinel drift normalization) are how the table is re-derived.
- `gen_bench_corpus` minted quarantined, tier-split expression corpora for the
  Guide program's research bins. **Deleted**: its quarantine gate decided
  acceptance by comparing against the scalar interpreter, so it went with it.
  A corpus needs a new acceptance criterion before that tooling comes back.
- The saturation Guide trains on hindsight provenance labels from `pixelflow-search`'s
  `egraph::labeler` — no critic, no RL (docs/archive/plans/2026-08-31-guide-design-revision.md).
