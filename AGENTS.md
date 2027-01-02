# Repository guidelines

How to work in this repository, for people and for every coding agent. This is
the one copy: `CLAUDE.md` and `GEMINI.md` import it, so a rule goes here and
nowhere else. Two documents carry the depth:

- [`docs/process/STYLE.md`](docs/process/STYLE.md) is how code is written, with
  examples. Read it before writing any.
- [`docs/DENOTATION.md`](docs/DENOTATION.md) is what each object means.

## Project Overview

**core-term** is a GPU-free terminal emulator built on PixelFlow, a pull-based functional graphics engine using CPU SIMD.
**pixelflow** is an eDSL built on rust isomorphic to the typed lambda calculus.
**pixelflow-graphics** is a graphic library built using the aforementioned eDSL.
**pixelflow-runtime** offers a platform agnostic runtime for applications using pixelflow rendering.
**actor-scheduler** offers a user space cooperative scheduler for actor model based libraries/applications

## Build Systems

Bazel is the primary build system (`MODULE.bazel`, `BUILD.bazel`, `.bazelrc`). Cargo manifests (`Cargo.toml`, `Cargo.lock`, and minimal `build.rs` shims) stay working so crates can be published to crates.io and consumed by Cargo projects, but CI, native/Objective-C compilation, linking, and bundling live in Bazel.

## Architecture map

For work spanning PixelFlow crates, start with the [master plan](docs/MASTER_PLAN.md). Use [DENOTATION](docs/DENOTATION.md) for semantics and the [module map](docs/MODULES.md) to reach each module’s `intent.md`. The [path audit](docs/COMPILER_PATHS.md) identifies shared work, legitimate specializations and the decisions connecting them. Check the linked implementation and tests before proposing new machinery. Distinguish local experiments from committed behavior and update the relevant section of the map when an architectural decision changes.

## Critical Constraints

- **Platform-dependent behavior always belongs behind a driver.** Only the selection point chooses the implementation. Everything outside the driver uses the same contract and remains unaware of which implementation was chosen. This applies at build time and runtime, including code generation, linking, installation and presentation.
- **Report broken abstractions immediately.** State the promised behavior, the actual failure and the combination that exposes it, even if you can fix it. Reproduce through the original interface. Fix the layer that owns the guarantee and keep a regression test there. If blocked, leave the failure visible. Never compensate in a caller, silently switch paths, weaken a check or add an escape hatch.

- **NO TERMINAL LOGIC GOES IN PIXELFLOW.** PixelFlow is a general-purpose graphics library being extracted to its own crate/repo. Keep it terminal-agnostic.
- Exporting direct manipulation of fields from pixelflow-core is strictly forbidden. Construct compute kernels at load time and render them.
- **NO RAW LANE ARITHMETIC.** Do not perform raw operations on SIMD values without explicit direction. ALWAYS build the arena — `Kernel` values and the `kernel!` macro — and let the compiler emit the instructions.
- **SIMD is an implementation detail.** pixelflow-core holds no vector type and no width. Which tier the JIT emits for — AVX2+FMA as the floor and AVX-512 where the host has it on x86-64; NEON on aarch64 — and its vector width are decided once, at process startup, by CPUID inside `pixelflow-codegen`'s private `isa` module, never by build flags or public ISA-checking APIs (docs/codegen/2026-09-22-the-isa-is-decided-at-startup.md). Nothing outside `pixelflow-codegen`'s emitters names a lane or observes vector width. Do not change that. pixelflow-core is an algebra; writing it should look like Halide, not assembly. Nothing crosses the compiled kernel's ABI as a vector: a collapse is `fn(ctx, out, pitch)`. Today the lattice's rows, batches and lanes are folds the kernel is wrapped in before it is scheduled (docs/archive/plans/2026-09-16-collapse-is-a-fold.md); that is the CPU schedule baked into a target-agnostic crate, and it moves into the CPU backend's own pass chain (docs/language/2026-10-15-kernels-evaluate-kernels.md §3).
- **Minimal public API** - Do NOT change visibility of internal APIs without explicit permission. Keep `pub(crate)` and private items encapsulated. Compose `Kernel` values instead of exposing internals.
- **Subtract before you add.** The good version of a primitive is reached by removing machinery, not stacking it. If a type's signature already refuses the wrong shape, you don't need a macro, a lint, or a doc to forbid it — the opinion lives in the types. Reach for a new dependency or a new abstraction only after subtraction has failed.

- **The control plane is 64-bit.** Every index, id, count, extent and bound describing *a program* — `ExprId`, `ValueId`, a fold's ends, a binder slot, a class id — is 64 bits wide. A narrower one needs a **documented reason that came from a profiler**, in the type's own doc, naming the measurement. "It fits today" is not a reason, and neither is a byte budget: see `ExprData`'s size test (`pixelflow/src/ir/expr.rs`), which measures a node and is explicitly not a width to design against.

  This is not about memory being free. It is about **which mistake is recoverable**. A control-plane value sized to the biggest program anyone has written so far is a limit on what the language can express, discovered later by someone whose program is bigger, and by then it is load-bearing.

  The **data** plane is the opposite and stays narrow on purpose: `f32` lanes, `u32` pixels, ISA-defined encoding fields (`imm12`, `rel32`, register numbers). Those widths are dictated by the hardware or the format, not chosen by us, and they are what the SIMD work is for.

- **Arithmetic is finite, and `f32` is a choice.** Integer, bit-matrix and finite-field (GF(2), GF(2⁸)) arithmetic are first-class in pixelflow, for pixels, for training on CPU, and above all for the compiler's own evaluation of its cost matrix. **This is settled: do not re-argue it, and do not default to `f32` or ask for proof that integers belong.** Read `docs/language/2026-12-22-arithmetic-is-finite.md` before touching arithmetic; §0 is the rulings and §6 the objections already answered. What gets broken most easily:
  - *The type names the algebra.* Use only the laws that algebra has. Integers mod 2³² are a ring, not a field (2 has no inverse). `min`/`max` distribute over saturating unsigned `+`, not over wrapping `+`.
  - *Dependency and reachability are OR of ANDs.* XOR of ANDs, which is what GFNI computes, cancels a pair of paths and drops a real dependency.
  - *Tables and matrices are operands*, replaced without a recompile. The cost model picks among low-level operations; an operation does not inspect its table to pick instructions.
  - *Rounding is an explicit step.* In an exact algebra, forms that differ by a tolerance are separate candidates and never share an e-class.

- **Denote before you build.** Say what a thing *means* — as a mathematical object, in the type system — before writing the code that manipulates it. Design is choosing the denotation; the implementation is then obliged to it. Where this codebase is good, it already works this way: `Lattice`/`DiscreteManifold` are a representable functor whose law is written down (`index(collapse(f)) = f`), and that law is *why* a buffer can BE a manifold rather than merely back one.

  Where it is bad, the meaning lives in a comment instead of a type, and every such place is a bug waiting. One `f32` lane carries continuous values, integers, and bit patterns at once — `OpKind::is_bitwise_domain()` exists to recover at runtime what a type would have given for free, and a mask (all-ones, i.e. NaN read as a number) is one careless fold away from corruption. `Var(u8)` means a coordinate axis or a reduce binder depending on magic ranges. Each holds only until the optimizer grows strong enough to violate it — **a convention written in a comment is an invariant something else will eventually break.**

  So: **when you extend a type's meaning, extend its type.** The escape hatch — "reinterpret is free", "this operand must be a literal", "these coordinates are in the caller's space" — is the moment to pay. Afterwards it is a bug hunt rather than a refactor, and the fix arrives as a runtime guard defending what a type should have made unrepresentable. Prioritize by whether a wrong value would be *silently* representable: a domain confusion produces plausible pixels and deserves a type; an out-of-range index that panics on the next line does not.

  The procedure is `.claude/skills/denotational-design/SKILL.md`: the problem in plain English (Abbott), a meaning and a law for each of its nouns and verbs (Elliott), then code in which the algebra is invisible (Pike). Run it forward before building anything new, and backward when symptoms converge — a `/simplify` run that keeps meeting the same recurring parameters or name family is the same signal.

### Platform boundary

**The type carries the decision.** Follow [`PlatformPixel`](pixelflow-graphics/src/render/color.rs). Rust evaluates `#[cfg(target_os = ...)]` for the build target at the selection point. The selected `platform!` invocation defines both the pixel type alias and the matching AOT author entry. [Color packing](pixelflow-graphics/src/colors.rs) uses `P: Pixel` to contramap channels into `ColorCube`. The rasterizer never asks which OS selected `P`.

Use the same pattern for linking. Select the driver type once at the target boundary and carry it through the lattice. Shared linking code is generic over the driver's contract. Never recover the choice by matching a platform enum, inspecting a type or probing the host. When cross-compiling, the application's target supplies the specialization even when the compiler runs on a different host.

**The linker must know as much about Metal and WebGPU as the VSync actor knows about X11 windows. Nothing.** [The VSync actor](pixelflow-runtime/src/vsync_actor.rs) receives a `Refresh` and decides when to request a frame. [The Linux driver](pixelflow-runtime/src/platform/linux/refresh.rs) owns X11 windows and XPresent notifications. The actor never asks which driver produced the refresh.

Apply that same separation to linking. The linker resolves definitions and decides what to inline using the common contract. The selected driver owns emission, artifact formats, packaging and installation. No backend names, target checks, shader source types, archive formats or driver-specific branches belong in shared linker logic. Adding a new driver must leave that logic unchanged.

**Follow the window driver in `pixelflow-runtime/src/platform/`.** Applications supply a `WindowDescriptor` and register a transducer. The macOS driver owns Cocoa, `NSWindow` and native callbacks. Replacing Cocoa changes no application or shared runtime logic. Apply this pattern at every layer. For example, the linker requests a device program and the driver owns the platform's artifact formats and installation.

Applications must know as little about GPU, WebGPU and Wasm as they do about Cocoa and X11. The same boundary applies to their scripts, build rules, macros, tests and packaging. If an application needs to probe an adapter, manage Wasm memory or imports, simulate input to control a renderer, or choose a shader artifact, PixelFlow is missing a driver operation. Report that gap and fix it here. Keep driver-specific tests with their driver.

Before changing platform-dependent code, identify the driver and the operation it owes its callers. Reuse the existing driver. Keep concrete types, dependencies, formats, device probes and compatibility decisions private to it. A flag, capability query, enum, build rule or helper that makes callers choose different behavior still leaks the implementation. A caller may choose a CPU or GPU lattice. It must never need to know which GPU API, shader format or installation procedure that selects.

**Look for implementation queries disguised as operations.** Follow the return value. If a caller asks for a backend name, tag, type ID, flag or capability and switches on the answer to do the driver's job, the abstraction has leaked. Changing the return type from an enum to a string changes nothing. Give the driver the operation and let the caller use its result.

**Review by substitution.** If replacing the driver would require changing a caller, the boundary is broken. Verify the same caller through the original interface on the affected targets. Report anything unverified. A successful build alone cannot prove a runtime guarantee.

Do **not** write platform-gnostic code, platform-specific forks, or new `target_os` / `target_arch` / `wasi` / `wasm32` checks without **explicit human authorization**.

- **Three allowed target-selection seams only**:
  1. `pixelflow/src/codegen/mod.rs` — CPU ISA (`x86_64`, `aarch64`, `wasm32`) and GPU driver/shader codegen (`metal`, `webgpu`).
  2. `pixelflow/src/lattice/` (`lattice/backend/mod.rs`, `lattice/mod.rs`) — `LatticeBackend` (`Cpu`, `Metal`, `WebGpu`).
  3. `pixelflow-runtime/src/platform/` & `pixelflow-runtime/src/engine_troupe/launch/` — OS drivers (`linux/`, `macos/`, `web/`).
- **No single-platform files or crates**: Do not add a web-only (or any single-OS) crate, file, or API without an existing parallel for Linux **and** macOS unless a human explicitly authorizes it. All browser host glue belongs inside `pixelflow-runtime/src/platform/web/`.
- **Never exclude the JIT or threads**: Do not add `cfg` gates that compile out the JIT, threads, rasterizer, or shared graphics/runtime modules on a target. Every target runs the same lattice, JIT, and scheduler architecture behind the three seams.

The seams are enforced by `scripts/check-platform-seams.sh` (CI job `Platform seams`): a platform `cfg` in a non-test file outside them fails. The cfgs that were already outside when the check was written are listed in `scripts/platform_seam_allowlist.txt`, which only shrinks: adding a line to it fails the same check, so the way to get a new one past CI is to put it in a seam.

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
`pixelflow/src/codegen/pipeline/tests/transcendental_jit.rs`:

| Op | Behavior |
|---|---|
| `Lt`, `Le` | ordered — false for NaN |
| `Eq`, `Ne` | **exact** comparison; NaN never equal, always unequal |
| `AbsLt`, `AbsLe` | `Lt`, `Le` of the two magnitudes: ordered — false for NaN |
| `AbsDiff` | `\|a - b\|`: `+0.0` for equal operands of either zero sign; NaN for a NaN operand or `inf - inf` |
| every comparison's *result* | an **all-ones** lane for true, all-zero for false — a mask, never `1.0` |
| `exp`, `exp2` | saturate past ±126 exponents rather than overflowing to `inf` |
| `Round` | nearest, ties to **even**, the sign of a zero kept — `round(2.5) == 2`, `round(-0.25) == -0.0` (`vroundps` imm 0x00, `FRINTN`, `f32x4.nearest`, Metal `rint`, WGSL `round`) |

A mask is a bit pattern, not a number, and that is a load-bearing distinction:
`If`'s final **select** is a bitwise blend on every backend
(`andps`/`andnps`/`orps`, `vpternlogd 0xCA`, `BSL`) and `BitAnd`/`BitOr` are
literal bitwise ops. (The blend is the last step of `If`, after both guarded arms, not a
path of its own — see "`If` guards its arms".) Spell a
true mask `1.0` and `mask & 1.0` is `0x3f800000`, which blends `7.0` against
`9.0` into `4.5` — a value neither branch held. So a constant mask is its own
literal: `Lit::Mask(bool)` (`pixelflow/src/ir/lit.rs`), beside `Lit::Real(f32)`,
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
| `AbsGt`, `AbsGe` (NaN operand) | two `vandps` then the same unordered `vcmpps` — **true** | `FACGT`/`FACGE` ordered — **false** |
| `Recip`, `Rsqrt` | `vdivps` with numerator one, after `vsqrtps` for `Rsqrt` | `FRECPE` + one `FRECPS` step |
| `MulAdd` | **one** rounding (`vfmadd231ps`; every selectable tier has FMA3), under any register pressure | one (`FMLA`) |
| `NegMulAdd` | **one** rounding (`vfnmadd{132,213,231}ps`; every selectable tier has FMA3), under any register pressure | one (`FMLS`) |
| `TruncToInt` (NaN, or `x >= 2^31`) | `cvttps2dq` → **`i32::MIN`** (integer indefinite) | `FCVTZS` **saturates**; NaN → 0 |
| `Shl`, `Shr` (count outside `0..32`) | count > 31 zeroes the **whole** destination | immediate carries into `immh` → decodes as **`.2D`**, crossing lanes |

`AbsDiff` and the four magnitude comparisons are fused ops: each states its
meaning once (`OpKind::meaning`: `Abs(Sub(a, b))`, `Gt(Abs(a), Abs(b))` and its
three siblings), a rewrite rule offers it, and the tier's price decides.
aarch64 has the instruction (`FABD`, `FACGT`, `FACGE`, the last two with
operands swapped for `AbsLt`/`AbsLe`); x86-64, WebAssembly, Metal and WebGPU
emit the meaning's own steps and price the op as those steps, so under such a
target's own prices the fused form costs what its steps do and loses to them
whenever something else reads a step. Only the runtime tier offers these
rules. The `kernel!` step saturates before the target is known and nothing
takes a fused op back to its steps, so a kernel fused there would repeat a
shared subtraction or magnitude on x86, and would hide `Lt(Abs(x - c), c)` from
the passes that read it before saturation. On any one target the op and its
meaning are the same function bit for bit, which is what
`an_absolute_fusion_is_bit_for_bit_its_meaning_on_this_target` pins. There are
four comparison ops and not two because `Lt`/`Le` are ordered everywhere while
`Gt`/`Ge` are not: `|a| < |b|` spelled as `AbsGt(b, a)` would answer a NaN
differently on x86.

The x86 tiers use hardware division here because a shared reciprocal can
feed a cell boundary or a glyph area. A raw `rcpps` changes even `1 / 4`.
NEON retains its refinement step. Across targets `Recip`/`Rsqrt` remain
estimates — only ever guaranteed close, never equal — so no argument to them is
ever foldable. `MulAdd` and `NegMulAdd` are the opposite case and are *not*
fold-refused: an FMA instruction is on every selectable native tier (the
x86-64 floor requires FMA3 and aarch64 has `FMLA`/`FMLS`), and the native
emitters always use it, whatever the register pressure. On WebAssembly,
Baseline SIMD128 decomposes `MulAdd`/`NegMulAdd` into `f32x4.mul` +
`f32x4.add`/`f32x4.sub` (two roundings), and Relaxed SIMD emits
`f32x4.relaxed_madd`/`f32x4.relaxed_nmadd`, which (like WGSL `fma`) by spec
may round once or twice depending on host hardware. The folder and the oracle
round once too (`libm::fmaf`); one rounding versus two stays within the
documented precision tolerance, so a differential check bounds the product's
rounding as tolerance rather than skipping the point.

Unifying any row costs instructions — NaN or signed-zero blending is a compare
plus a select — so none of them are unified. (`Round` was a row until aarch64
moved from `FRINTA`, ties away, to `FRINTN`: that unification was free, one
instruction for another.) Portable code should not depend on a single row's answer;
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
hand-roll something worse.** `(x + 0.5).floor()` is two instructions where
`roundps` is one, and not any IEEE rounding mode. Slower *and* wrong is never
the trade.

### Precision is on the table; range is not

The trade above buys speed with *accuracy* — an answer close to the true one,
off in the last bits. It never licenses an answer **outside the function's
range**. `sin` returning 8.64e8 is not an imprecise sine, it is not a sine; no
budget was saved by computing it, and nothing downstream can recover from it.
So range is a hard property, asserted with no tolerance, while accuracy is a
tunable. It is pinned on the JIT by `pixelflow/src/tests/trig_range_jit.rs`.

Where a function cannot be computed over the whole input type, it gets a
**documented domain** and returns **NaN** outside it. `sin`/`cos`/`tan` are
defined for `|x| < TRIG_DOMAIN` (2²⁰); beyond that, Cody-Waite argument
reduction stops being exact, and full-range Payne-Hanek reduction costs far
more than the polynomial it would protect. Past 2²⁴ the question is meaningless
anyway — `ulp(x)` exceeds 1 radian, so an f32 no longer names a phase.

NaN specifically, and not a clamp into `[-1, 1]`: a clamped value is a wrong
answer wearing a right answer's clothes, and nothing downstream can tell. Nor
can a same-form check, which runs the same expansion on both sides and agrees
with itself on garbage: only an external bound sees a shared-definition bug.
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
The expansion in `pixelflow-ir`'s `passes` is the only definition of `sin`. A
copy is a future divergence.

### Philosophy

- **Pull-based rendering**: Pixels are sampled, not pushed. Nothing computes until a lattice demands it.
- **A kernel with a lattice is the evaluation API**: `Kernel` describes, `Manifold::compile` specializes it at a shape, `Lattice::collapse` tabulates it. There is no per-batch entry and no interpreter.
- **SIMD as algebra**: users write equations; the compiler owns the loop nest, the hoisting, the pack and the register allocation, and emits the assembly. Lane width is never in the vocabulary.
- **The Fixed Observer**: Camera is at origin. Movement is achieved by warping coordinate space.
- **The language is a DAG**: the fold is its one binder, and no fold's bound is a function of a coordinate (X, Y) or of a lattice binder. A bound is a value placed by its variance: a literal is the fold's data, which extraction may unroll; a per-call count is a uniform, computed once per call, so one program serves every count; a count is an integer in `0..=2²⁴`, and a fold with a bound that is not one is NaN, up to the optimizer's rules unsound at NaN (Linear JP-12) (docs/language/2026-10-20-a-bound-is-a-value.md).
- **Zero allocations** - No per-frame heap allocation (ping-pong buffer strategy).
- **Platform on main thread** - Especially macOS Cocoa (Apple requirement).

## Workspace Structure

Workspace with 16 member crates:

| Crate | Purpose |
|-------|---------|
| `pixelflow-core` | Lattices, the compiled `Manifold`, `collapse`, and the cell grid. No portable/scalar fallback, and no vector code of its own: the ISA tier is the JIT's, decided at startup. Its `#![no_std]` is nominal since #1760: its one dependency, `pixelflow`, is not `no_std`, and no CI job holds either to `core` + `alloc`. Edition 2024. |
| `pixelflow-frontend` | Standalone PixelFlow (`.pf`) language front end: parser, sema, arena lowering, macro-tier optimization, Rust token emission, and direct `.pf` AOT compilation (`compile_pf_source`). Edition 2024. |
| `pixelflow-compiler` | Thin `proc-macro = true` crate exposing `kernel!` and `kernel_raw!` by delegating to `pixelflow-frontend`. Edition 2024. |
| `pfc` | Standalone ahead-of-time compiler CLI wiring `pixelflow-frontend` into `pixelflow-codegen::linker` to emit `.o`, `.dylib`, and `.so` artifacts. Edition 2024. |
| `pixelflow-ir` | Shared IR. `ExprArena` (sole IR), OpKind enum, the `Kernel` value/AST. |
| `pixelflow-codegen` | Expression graphs to machine code: per-ISA emitters (x86-64 AVX2 and AVX-512, aarch64 NEON, Wasm SIMD128 under `web/`), the Metal and WebGPU shader backends, the startup ISA decision (`isa`), register allocation, executable memory, the JIT compile cache (`jit_cache`, `CompiledKernel`). Runs the optimizer itself, so a compiled kernel is never obtained unoptimized. |
| `pixelflow-graphics` | Font loading (TTF, SDF), colors (`Rgba8`, `Color`), the packed frame program, analytic 3-D scenes. |
| `pixelflow-svg` | `include_svg!`: an SVG document as a kernel whose producers were compiled at build time and linked into the binary (`pixelflow_codegen::aot`). |
| `pixelflow-ml` | Graphics ML experiments (harmonic attention, SH feature maps). Not part of the compiler cost model. |
| `pixelflow-search` | E-graph optimization. Rewrite rules, saturation, static latency-prior extraction, rule provenance + hindsight labeling, the saturation Guide. |
| `pixelflow-pipeline` | Measurement harness. JIT bench session, corpus generation (quarantine/split/mint), Guide-program research bins. |
| `pixelflow-runtime` | Display drivers (macOS Cocoa, X11, Metal, and the web driver under `platform/web/`, which targets `wasm32-wasip1-threads` through the codegen Wasm SIMD128 and WebGPU backends; only the bare `wasm32-unknown-unknown` build is baselined as failing, in `scripts/wasm_status_baseline.txt`), input handling, vsync, render pool. |
| `actor-scheduler` | The shared run queue, its mailboxes and their priority lanes, Control > Management > Data. |
| `actor-scheduler-macros` | Procedural macros for actor system. |
| `core-term` | Terminal application: PTY management, ANSI processing, terminal emulator, key translation. |
| `xtask` | Build tooling: macOS app bundling (`bundle-run`), codegen tasks. |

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
Every boundary between representations is a place two stages can disagree about
what the language is, so do not add one. See
docs/archive/plans/2026-09-08-macro-tier-is-arena-native.md.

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
time is a miscompilation, visible only under a warp;
`pixelflow-compiler/tests/derivative_under_warp.rs` is the guard.

The compiler uses e-graphs (equality graphs) to find optimal instruction sequences:
1. **Build e-graph** from the arena
2. **Saturate** by applying rewrite rules (associativity, FMA fusion, etc.)
3. **Extract** minimum-cost implementation using the **static latency-prior cost model**
   (`CostModel::latency_prior()` — handwritten per-op cycle estimates, the only policy)

A non-additive schedule cost belongs at extraction as a learned residual over the table, not
a replacement for it, once codegen gives the e-graph schedules to choose. It is denoted, not
built: docs/compiler/2026-09-01-schedule-cost-model-denotation.md, which also records why a
model that replaced the table was dropped. Of the groundwork kept for it, only the prior-seeded
`OpEmbeddings` (`pixelflow/src/search/nnue/factored.rs`) remains, and the Guide uses it. The rest
had no caller and is deleted; a schedule cost brings what it needs when it is built.

The e-graph also records **rule provenance** (node origins + union journal,
`pixelflow/src/search/egraph/provenance.rs`), enabling hindsight labeling of which rule
applications were load-bearing for an extraction (`labeler.rs`) — the substrate for the
saturation Guide (docs/archive/plans/2026-08-31-guide-design-revision.md).

### `If` guards its arms

`If(m, a, b)` compiles to exactly: `if any(m)` runs
the true arm's own block, `if !all(m)` runs the false arm's own block, then one
select. The guards are read at runtime, per batch, so a mixed batch runs both
arms before the select. An arm that owns nothing (a constant, or a value the
condition or the other arm also reads) has no block and no guard. Both arms
stay live until the select, so `If` is dispatch, not a fold. There is no
uniform-only path, no blend-only path and no mispredict pricing, and nothing in
the compiler estimates how often `m` is true. See
docs/language/2026-10-15-kernels-evaluate-kernels.md §1.

Extraction prices `If` as `cost(m) + (cost(a) + cost(b)) / 2 + cost(select)`.
That cost chooses among equivalent forms; it never changes which batches run
which arm.

### Optimization placement

**An optimization belongs in the earliest representation that contains all the information necessary to justify it. A backend peephole is reserved for opportunities exposed by instruction selection and register allocation.**

Distinguish the category of every compiler decision before choosing where it lives:
- **Factorization** (e.g., Horner vs. Estrin evaluation, helper inlining): algebraic equivalence in the e-graph / IR.
- **Schedule** (e.g., LICM, arena insertion order, branching vs. blending, per-field `RecordKernel` splitting): evaluation order, sharing, and control flow.
- **Resource allocation policy** (e.g., carry register reserve, operand re-tying in `LinearScan`, spilling): target-constrained register/slot assignment.

### ExprArena

One term representation, two phases (docs/compiler/2026-12-14-one-term-two-phases.md). `ExprArena` is the **open** phase: a graph still being built or rewritten — e-graph extraction, the passes, codegen's lowering, rewrite rule templates. A kernel's layout (`Rooted<ExprData>` plus its declarations) is the **finished** phase. A reader of a term takes a `Term` — `k.term()` or `arena.term(id)` — and gets one answer from either phase. Nothing maps a `Kernel` to an arena: a kernel enters an open pass by `ExprArena::splice_term(k.term())`, at that pass's own boundary, and an arena becomes a kernel by `Kernel::from_parts`.

## Development Workflow

### CI is the gate

**Green CI is permission to submit.** Not one signal to weigh against your own
judgement — the gate itself. A change that passes goes in; do not hold it back
for a second opinion, and do not attach caveats about what the suite might not
have covered. An advisory reviewer is advisory *because* it does not block.

**If you can break it, CI should catch it**: in presubmit when that is cheap,
in postsubmit when it is not. Break postsubmit and the change gets reverted
([`docs/process/POSTSUBMIT.md`](docs/process/POSTSUBMIT.md)).

The corollary is where doubt goes instead. **A gap in CI is a check to write,
not a caveat to attach.** Noticing that no job can catch some class of bug is a
finding about CI's design, and the deliverable for that finding is a test, a
lint, or a job — something that fails next time, for everyone. Prose in a PR
description warns one reader, once, and then is never read again.

And the corollary to that: **when a bug ships green, the retrospective is about
the gate, not the author.** "Should have looked harder" is not a finding.
"This class of bug is invisible to every job we run" is one, and it has a fix.

The checks that hold a written principle (platform seams, cfg encapsulation,
signatures, module intent, emit boundary, the ISA matrix and the rest) report
through one job, `Charter checks`, which fails when any of them failed, was
cancelled, or was skipped on a CL that is not docs-only. That is the one name
branch protection needs for all of them; requiring it is a repository setting,
not something this file can do. A new job in `rust.yaml` is either added to
that job's `needs:` or listed in `scripts/check_charter_jobs.py` with the
reason it does not gate a merge, and the job fails until it is one or the
other. A baseline or allow-list beside a check only shrinks
(`scripts/baseline_ratchet.py`): a dead line fails and so does an added one.

A CL that touches only `docs/` and Markdown skips the build-and-test jobs
(`scripts/ci-change-scope.sh` classifies the diff; the four metadata jobs still
run). The skip is a job-level `if`, so the required checks report "skipped" and
merge; a workflow-level `paths-ignore` would leave them pending.

**That holds for a scalar job and not for a matrix one.** A job skipped by its
own `if` never expands its `strategy`, so it reports one check under the
unexpanded name, `Test on ${{ matrix.os }}`. The name branch protection
requires, `Test on ubuntu-latest`, is never reported, and that blocks as hard as
"pending". So the `test:` matrix job carries no job-level `if`, and the
docs-only guard sits on each of its steps. A new step there needs the guard, or
it runs on a docs-only CL whose checkout step was skipped.

Shift left where it is cheap, and *measure* the cheapness rather than assuming
it. A check that costs an hour presubmit belongs in postsubmit — but a fast
fraction of it usually belongs presubmit, and finding that fraction is the
work. `xtask isa-matrix --smoke` is the worked example: per ISA tier
(`PIXELFLOW_ISA=avx2|avx512`, one build for both), running only the crates
whose output *is* per-tier machine code costs about a minute against several
for the whole workspace, because the build those tests need happened once, for
the lint.

### Which tests to run

Use `bazel test //... --config=unit` by default while iterating. Run
`bazel test //...` once before pushing. CI runs every feature, OS and ISA tier, and
postsubmit runs what is too slow for either. Do not run the full suite
after each edit. A test has 30 seconds; one that needs more is made cheaper or
goes to the postsubmit tier. The tiers, and what each slow test is worth, are
in `docs/process/TESTING.md`.

Unit tests sit beside the code they exercise and integration tests in the
crate's `tests/`. Test public behavior; a public API change updates its tests.

### Commits and pull requests

One logical change per commit. CI requires a conventional subject,
`type(scope): description`, where the type is one of `fix`, `feat`, `chore`,
`test`, `revert`, `docs`, `perf`, `refactor` or `ci`, and the scope is optional.
The body says why. A pull request describes the behavioral change, names the
crates touched, links related issues and design docs, and shows a screenshot or
terminal output when the UI or runtime behavior changed.

### Build Commands

Use Bazel for building and testing. `.bazelrc` sets `--disk_cache` and
`--repo_contents_cache` under `/tmp/pixelflow-bazel-cache` by default, so
worktrees share action and repository caches automatically and macOS prunes
unused data from `/tmp` (see [BAZEL.md](BAZEL.md)).

```bash
bazel test //... --config=unit     # Default while iterating
bazel test //...                   # Once, before pushing
bazel build //:pixelflow_codegen
bazel test //:jit_cache_sharing
bazel build --config=clippy //...  # Clippy lints
bazel build --config=rustfmt //... # Formatting checks
bash scripts/setup-git-hooks.sh                   # Once per clone: activate .githooks/
bash scripts/check-pre-commit.sh                  # Fast checks on the index; --all for the whole tree
```

### Build Profiles

- **dev** - opt-level=0, panic=abort, except the compiler (`pixelflow-ir`, `pixelflow-search`, `pixelflow-codegen`) at opt-level=1: the tests spend their time in it (docs/process/TESTING.md).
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

Decided once per process, at the first compile, inside `pixelflow-codegen`'s
private `isa` module (`pixelflow/src/codegen/isa/`; no public ISA-checking API,
vector width, host slot, or `ImplTarget::host` is exposed): on x86-64 the widest of AVX-512 (needs `avx512f`,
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

[`docs/process/STYLE.md`](docs/process/STYLE.md) is the guide, with the reasons
and the examples. Change a style rule there; this is its table of contents.

- **Clarity over comments.** Rustdoc (`///`) says what a public API does, `//`
  says why the code is the way it is, and neither says how it used to be.
- **Guard clauses**, then `match` over `else if`.
- **Fold before you dispatch.** Collapse cases where they collapse; `match` only
  on the ones that cannot. Branchless is the limit.
- **Fewer than 4 arguments**, and no three adjacent ones of one type. Name the
  group; a tuple or an array does not (`scripts/check-signatures.sh`, whose
  baseline only shrinks).
- **No boolean arguments.** An enum, or two functions.
- **Named constants**, no magic numbers.
- **Name vs namespace.** A name stacking concepts wants a module, a method or a
  builder.
- **Trait first.** A second way of doing something is a second `impl`.
- **Platform `cfg` is encapsulation, not sprinkle.** It gates a whole file or
  module, or selects one in `mod.rs` (`scripts/check-cfg-encapsulation.sh`). Which
  files may hold one at all is "Platform boundary" above
  (`scripts/check-platform-seams.sh`).
- **`#[expect(lint, reason = "...")]`**, never `#[allow]`.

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

Formulas go in `kernel!`. Host Rust joins finished kernels with the `Kernel`
methods and the `pixelflow-graphics` types. Before writing a kernel for a
scene, a UI surface or an audio cue, read the kernel-author skill:
`.agents/skills/pixelflow-kernel-author/SKILL.md`.

```rust
let warped = k.at(&Kernel::x().mul(&Kernel::constant(2.0)), &y);
let selected = mask.select(&if_true, &if_false);
let radius = Kernel::x().mul(&x).add(&y.mul(&y)).sqrt();
// A scalar that is the same at every sample is an argument, not an axis.
let breathing = radius.mul(&clock.kernel());
```

### Scene conventions

Read [scene composition](pixelflow-graphics/README.md#compose-a-scene) and compare [Chrome Sphere](pixelflow-runtime/examples/chrome_sphere.rs) with [Foldlight](pixelflow-runtime/examples/foldlight/art.rs). Express geometry in local coordinates, materials as functions returning `scene3d::Rgba`, and occlusion with whole-color selects. Blend fractional coverage in channels before packing. Use a cheap conservative mask that includes antialiasing and glow when skipping material work. Preserve the same underlying scene at overlaps.

A literal lifts to a constant field through `From`. The compiler owns type-directed conversion and scalar lowering. The library owns its field representation, literal meaning and selection. Keep pixel order in `Pixel::packed_shifts` and packing in `render::packed`. Test both byte orders, coverage edges and mixed SIMD batches. For Foldlight changes compare guarded rendering with the full material and run the CPU/Metal parity test on a Mac.

### Actor Message Sending

```rust
handle.send(Message::Control(MyControlMsg))?;    // Highest priority
handle.send(Message::Management(MyMgmtMsg))?;    // Medium
handle.send(Message::Data(MyDataMsg))?;           // Lowest (backpressure)
```

## Platform Notes

### macOS
- Cocoa MUST run on main thread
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
- **Why did the e-graph pick that?**: Build with the `saturation-telemetry` feature and every production saturation run — macro-tier `kernel!` expansions and runtime-tier `Lattice::bake`/glyph bakes alike — appends a JSONL record (budget, stop reason, cost, wall clock) to `$PIXELFLOW_SATURATION_TELEMETRY` if set, else stderr; see `pixelflow/src/search/telemetry.rs`.
- **A kernel built differently on two machines?** By design it should not be, and a difference is worth investigating — but it is engineering intent, not a promise to callers: output is promised only within tolerance (`docs/process/2026-10-13-tests-check-the-as-if-contract.md`, item 4). Production saturation budgets are denominated in **rule applications** (`SaturationConfig::max_applications`: 20,000/80,000 blitz/rapid; classical 200,000, rising to 2,000,000 with the input's inserted classes past 625), plus the minted-id cap (`max_minted`: e-class ids ever minted, which only rises) and the iteration cap — all three deterministic functions of the input, with the tier read off the class count the input inserts to. Wall clock is **not** a budget dimension; it is `SaturationConfig::safety_ceiling` (30s/120s, classical 300s–3,000s), a fail-loud assertion that **panics the build** rather than silently truncating saturation and emitting a worse kernel. A panic there means the budget is wrong for that input or the host is pathologically slow — investigate it, don't raise it. `PIXELFLOW_SATURATION_CEILING_MS` (ms; `0`/`off` disables) overrides the ceiling *for diagnosis only*: it can change whether the build panics, never which kernel is emitted. See `docs/archive/plans/2026-09-01-production-budget-determinism.md`.
- **Need rule provenance (origins, union journal, derivation ancestry, the hindsight labeler)?**: build `pixelflow-search` with `--features provenance-journal` (default OFF; `pixelflow-pipeline` and `pixelflow-search`'s own tests enable it already) — without it, `Provenance::origins`/`applications`/`unions` and friends don't exist as types, they don't just return empty; `Saturation::application_count()` (the saturation budget's denominator) stays available either way. The journal is chosen when the graph is built: `Optimizer::egraph()` keeps one exactly when an observer is attached, and a graph built without one has no journal to query (`EGraph::provenance()` is `None`).

## Execution Notes

- **Hot paths:** the loop nest is inside the emitted code — one collapse call per stripe, not one per row or per SIMD batch
- **Glyph caching:** a glyph is computed once into a tile of the glyph atlas (`fonts/atlas.rs`), by the first cell-grid frame that draws it (`render/cell_grid/`)
- **Glyph coverage:** the exact area of the pixel under ink, `min(|Σ_p σ_p·A_p|, 1)` — one fold over a table of monotone quadratic arcs, each piece's area `A_p` written in closed form (`clamped_box_area` in `pixelflow-graphics/src/vector/loop_blinn/formula.rs`, which carries the derivation; `vector/monotone.rs`). Nothing integrates: the IR, the e-graph and `kernel!` have no integral: a closed form is a formula to write down, not a derivation to rediscover under a saturation budget. The closed form bakes the ±½ pixel in the kernel's frame, so a glyph kernel is correct under translation only — a scaling `at` covers a pixel of the wrong size
- **Antialiasing:** is the area — no ramp, no distance. `Kernel::dx()`/`dy()` remain the symbolic derivatives, resolved before emission, for a kernel that does ramp on a distance
- **One kernel per scene:** four channel kernels compile together, so shared geometry is emitted once

## Cost Model and the Guide (offline, supervised)

- The static latency prior (`CostModel::latency_prior()`) is the extraction cost model.
  `pixelflow`'s `measure_latency_prior` binary (`--features pipeline`) and `jit_bench` (`BenchSession`,
  median-of-samples, sentinel drift normalization) are how the table is re-derived.
- There is no corpus generator for the Guide's research bins. One needs an
  acceptance criterion that does not depend on a scalar interpreter.
- The saturation Guide trains on hindsight provenance labels from `pixelflow-search`'s
  `egraph::labeler` — no critic, no RL (docs/archive/plans/2026-08-31-guide-design-revision.md).

Two approaches were tried and dropped; read why before proposing either again:
self-play with a critic (docs/compiler/2026-07-07-guided-saturation-redesign.md), and a
learned model in place of the latency table
(docs/compiler/2026-09-01-schedule-cost-model-denotation.md).
