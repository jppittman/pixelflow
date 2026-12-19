---
name: pixelflow-kernel-author
description: >-
  Author, refactor, and review PixelFlow kernels — procedural graphics, SDFs,
  materials, lighting, interactive UI surfaces, audio synthesis fields, and
  numerical grids — using the `kernel!` macro and pure algebraic composition.
  Use whenever writing or improving PixelFlow shaders, audio cues, UI fields,
  or lattice computations in a PixelFlow application. Do NOT use for modifying
  PixelFlow's compiler, IR, e-graph, or codegen internals.
---

# PixelFlow Kernel Author

**Write algebra. Get beautifully vectorized code.**

In PixelFlow, you write pure mathematical functions of position `(X, Y)` — or
elapsed time `X` for audio. You never write a lane, a vector width, a pixel
loop, or a memory stride. The compiler owns everything operational: equality
saturation (algebraic simplification, FMA fusion, CSE), variance factorization
(hoisting uniform work once per call, row-invariant work once per row, and
fold-invariant work out of loops), guarded branch skipping on SIMD batches,
loop-vs-unroll decisions, tiling, register allocation, and native emission for
AVX2, AVX-512, NEON, WASI SIMD128, Metal, and WGSL.

## Scope & Hard Guardrails

This skill is strictly for **authoring kernels with PixelFlow**, not for
working on PixelFlow's engine internals.

1. **Write math in `kernel!`, NOT the Rust `Kernel::` fluent builder.**
   The fluent builder methods (`Kernel::x()`, `.add()`, `.mul()`, `.sub()`,
   `.div()`) are IR plumbing that predates `kernel!` parity — *"the builder
   isn't supposed to be a thing."* They obscure equations in borrow noise,
   bypass `kernel!`'s compile-time mask-vs-number type checking, lose generated
   `<Entry>Args` rebinding structs, and invite ad-hoc Rust workarounds.
   - **Rule:** Every mathematical formula — SDFs, waves, envelopes, falloffs,
     lighting terms, coordinate maps, masks, color packing, and bounded folds —
     belongs inside `kernel! { ... }`.
   - **Narrow boundary for host `Kernel` methods:** Only drop to host Rust
     combinators (`.at(...)`, `.select(...)`, `Rgba::mix`, `DiscreteManifold::kernel()`,
     `DiscreteParam`, `Space`, `sdf::Point::surface`) to wire **tables**,
     **runtime-variable structure** (e.g., folding a dynamic slice of glyph
     pieces or musical note spans into a balanced tree), or **library field
     composition** (`Rgba`, `ui::Surface`) around your `kernel!` entries.

2. **Never write imperative pixel/sample loops or hand-rolled SIMD.**
   Do not evaluate images or audio buffers in scalar Rust `for y .. for x ..`
   loops when a `kernel!` + `Lattice` / `Scene` / `AudioScene` can compute them.
   Never reach for SIMD intrinsics, lane counts, or platform `#[cfg]` splits.

3. **Do not reach for retired PixelFlow APIs.**
   Old notes and stale rules still mention `Field`, `Manifold::eval_raw`,
   `Fix`, `Jet2`/`Jet3`, `Z`/`W` coordinate axes, `BoundManifold`, and
   `materialize`. **All of those are deleted.** The live surface is:
   `kernel!` → `Kernel` / `RecordKernel` → `Lattice::compile` / `bake` →
   `collapse` → `DiscreteManifold` (or `SceneLattice::compile_scene` for
   packed frames, `AudioScene` for audio).

4. **Stay in the kernel-author lane (do not drift into engine internals).**
   Application code depends on `pixelflow-compiler`, `pixelflow-core`,
   `pixelflow-graphics`, and `pixelflow-runtime` — **never** `pixelflow-ir`,
   `pixelflow-search`, or `pixelflow-codegen`. If your task actually requires
   changing the compiler, IR, optimizer, or backends, stop using this skill and
   consult PixelFlow's engine docs (`docs/DENOTATION.md`,
   `.claude/skills/ontology/SKILL.md`, and
   `.claude/skills/denotational-design/SKILL.md`).

---

## Anti-Pattern vs. Idiomatic `kernel!`

**Wrong** — hand-assembled builder soup (noisy, untyped masks, no `Args`, hides the math):

```rust
let k = Kernel::constant;
let x = Kernel::x();
let y = Kernel::y();
let dx = x.sub(&k(cx));
let dy = y.sub(&k(cy));
let ring = dx.mul(&dx).add(&dy.mul(&dy)).sqrt().sub(&k(r)).abs().sub(&k(width));
let cov = k(0.5).sub(&ring).clamp(&k(0.0), &k(1.0));
```

**Right** — readable algebra in a `kernel!` items block (type-checked, named helpers, zero-alloc `RingCoverageArgs`):

```rust
use pixelflow_compiler::kernel;

kernel! {
    const PIXEL_HALF: f32 = 0.5;

    fn ring_sdf(x: f32, y: f32, r: f32, half_width: f32) -> f32 {
        (x.hypot(y) - r).abs() - half_width
    }

    pub fn ring_coverage(cx: f32, cy: f32, r: f32, half_width: f32) -> f32 {
        let d = ring_sdf(X - cx, Y - cy, r, half_width);
        (PIXEL_HALF - d).clamp(0.0, 1.0)
    }
}
```

---

## How to Think and Write in PixelFlow

### 1. Pull, don't push — every shape owns its local origin
Write every SDF, icon, texture pattern, UI widget, and sound envelope centered
at its own natural origin `(0, 0)` (or `X = 0` for audio onset). Place, mirror,
scale, rotate, and repeat it by **contramap** — transforming coordinates *before*
sampling:

- Inside `kernel!`, apply `.at(u, v)` to any field, record, or library field
  (`Rgba`, `Surface`), or pass transformed coordinates to a private helper
  `fn shape(x: f32, y: f32) -> f32`.
- Contramap is **contravariant**: `f.at(X - cx, Y - cy)` moves `f` *to*
  `(cx, cy)`; `f.at(2.0 * X, 2.0 * Y)` *shrinks* `f` by 2×; `f.at(X.abs(), Y)`
  mirrors across the Y axis.
- **Coordinate discipline:** `X` and `Y` are allowed only in `pub fn` entries.
  Private `fn` helpers must accept explicit `(x: f32, y: f32)` arguments so
  they can never accidentally read an unshifted screen coordinate.

### 2. Prefer item blocks (`kernel! { ... }`) over one-off closures
Use the closure form `kernel!(|| X * X + Y * Y)` only for tiny inline
expressions. For real kernels, write an items block:

- `const NAME: f32 = ...;` / `const N: usize = ...;` — compile-time constants
  and fixed fold limits (never repeat magic numbers).
- `pub struct Params { pub a: f32, pub b: f32 }` — group related parameters
  (emits a `#[repr(C)]` host struct) or return coupled fields as a product
  (`RecordKernel<R>`).
- Private `fn` helpers — inlined cleanly (β-reduction) to factor geometry,
  smoothsteps, and lighting without runtime call overhead.
- `pub fn` entries — compile to host constructors returning `Kernel`,
  `RecordKernel<R>`, `Bits` (for `-> u32`), or a library field (`Rgba`,
  `Surface`). Entries in the same block may call each other; only the outer
  entry declares host uniforms.

### 3. Let variance and binding times work for you
- **Parameters are uniforms, never baked constants.** Every `f32`, `struct` of
  `f32` fields, and `usize` count parameter of a `pub fn` entry is a uniform
  slot. Two calls with different arguments produce the **same compiled
  program** — compile once at an extent and rebind per frame via the generated
  `<Entry>Args::write_into(&mut block)` with zero allocation.
- **Automatic hoisting by variance:**
  - Expressions depending only on uniforms run **once per call**.
  - Expressions depending only on `Y` (and uniforms) hoist to **once per row**.
  - Expressions depending on `X` run vectorized across SIMD lanes.
  - Write clean math; do not manually hoist expressions or split rows in Rust.
- **Separate static scenery from animated uniforms:** For repeated scenes,
  `SceneLattice::compile_scene` automatically discovers static sub-expressions
  (like a procedural sky) and bakes them into a float atlas while keeping
  moving elements live.

### 4. Use `if` for coarse dispatch, algebra for smooth edges
In PixelFlow, `if cond { a } else { b }` compiles to guarded SIMD blocks:

```text
if any(cond)  { a's exclusive work }
if !all(cond) { b's exclusive work }
select(cond, a, b)
```

- **Guard expensive regions cheaply:** Wrap heavy materials or distant SDFs in
  a cheap bounding-box test (`if inside(bounds, X, Y) { ... } else { bg }`), or
  use `pixelflow_graphics::sdf::Point::surface` + `.select(bg)` so SIMD batches
  outside the shape skip the material completely.
- **Keep masks typed:** Comparisons (`<`, `<=`, `>`, `>=`, `==`, `!=`) yield
  `bool`. Combine masks with `&` and `|` (never `&&`, `||`, or `!`; invert a
  comparison directly instead).
- **Graphics rule (`Rgba`):** Blend fractional antialiasing edges in continuous
  channels (`front.mix(coverage, &back)`, `tint`, `hit.over`), and choose whole
  materials/layers with `if` / `Rgba::select` so packing emits a single guarded
  word-level conditional. Never apply bilinear filtering or arithmetic to packed
  `u32` pixels.

### 5. Express iteration as bounded folds, never manual unrolls
The language is **total** — no `while`, `loop`, `for`, `mut`, recursion, or
arrays. Use the six monoid folds over half-open ranges `(lo..hi)`:

- `(lo..hi).map(|i| e).sum()` / `.product()`
- `(lo..hi).map(|i| e).fold(f32::INFINITY, f32::min)` / `.fold(f32::NEG_INFINITY, f32::max)`
- `(lo..hi).any(|i| mask)` / `(lo..hi).all(|i| mask)`

Bounds must be `usize` constants or an entry's unchanged `n: usize` count
parameter (`≤ 2²⁴`), never dependent on `X`, `Y`, or an enclosing fold's index.
Convert the index via `i as f32`. Never hand-unroll a sum in Rust — the
optimizer decides whether a constant fold becomes a loop or unrolls.

### 6. Use symbolic derivatives and product records when geometry couples values
- **Derivatives (`DX`, `DY`, `DXX`, `DXY`, `DYY`):** Compute exact analytic
  gradients for screen-space antialiasing (`DX(d).hypot(DY(d))`) or surface
  normals. Derivatives remain symbolic across `.at(...)` warps so the **chain
  rule holds automatically**.
- **Product records (`pub fn foo() -> Contact`):** Return a `struct` of `f32`
  fields when one geometry drives multiple coupled outputs (e.g., distance +
  slider value, or UI `Reply { tag, id, value }`). Place once with `.at`, choose
  once with `if`/`.select`, then project only the needed field (`.project(Contact::VOLUME)`
  or `contact.volume`) — dead fields vanish before compilation.
- **Library fields (`Rgba`, `ui::Surface`):** Return or accept `Rgba` or
  `Surface` directly inside `kernel!` blocks. Hex literals lift through
  `From<u32>` (`0xRRGGBB` opaque, `0xRRGGBBAA` with alpha), and `.at` / `if` /
  `.select` move paint, masks, and input replies in lockstep.

---

## Authoring Workflow

1. **Denote the field mathematically first.** State the domain (`(X, Y)` local
   space, pixel centers `(i + 0.5, j + 0.5)`, or audio seconds `X`), the range
   (signed distance, `[0, 1]` coverage, `Rgba`, record, `[-1, 1]` mono audio),
   and which inputs are compile-time `const` vs. per-frame uniforms.
2. **Write the math cleanly inside `kernel! { ... }`.** Factor repeated algebra
   into private `fn` helpers taking explicit coordinates; group related uniforms
   into `struct` records; use named `const`s for domain constants.
3. **Wire host composition thinly.** Keep host Rust to compiling at the lattice
   extent, binding `Args` / `Uniform`s / `DiscreteParam`s, composing library
   fields (`Rgba`, `Surface`, `Point::surface`), or building balanced trees over
   dynamic host slices.
4. **Respect the hardware numeric contract.** Keep trig arguments within
   `|x| < 2²⁰` (use `periodic_x` for looping audio), counts within `0..=2²⁴`,
   never depend on NaN ordering in `min`/`max` or exact ties in `round`, and
   never assume bit-identical `div`/`recip`/`rsqrt` across ISA tiers.
5. **Verify against an external oracle.**
   - Run `cargo test` on non-power-of-two extents (e.g., `19×7` or `11×7`) so
     both full SIMD batches and tail remainders are exercised.
   - Check output values against an independent scalar `f64`/`f32` formula with
     appropriate tolerance (e.g., `1e-4` or `1/2048` for reciprocal-eligible
     divisions), and assert hard range invariants (`[0, 1]` coverage, finite
     values, exact tie winners) with no tolerance.
   - Verify rebinding: compile once, rebind with `<Entry>Args::write_into`, and
     confirm results match freshly baked calls.
   - For guarded scenes, verify guarded output agrees with unguarded output at
     bounding-box boundaries, and test CPU/Metal parity on macOS when targeting
     both backends.

---

## Reference Guides (Read on Demand)

- **Complete `kernel!` syntax, types, methods, folds, records, words, and refusals:**
  [references/language.md](./references/language.md)
- **Host composition, `Lattice`, `UniformBlock`, `DiscreteParam`, `Rgba`, `ui::Surface`, and `AudioScene`:**
  [references/composition-and-runtime.md](./references/composition-and-runtime.md)
- **Floating-point contract, domains, masks, ISA differences, and oracle testing:**
  [references/numeric-contract.md](./references/numeric-contract.md)
