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

In PixelFlow, you write pure mathematical functions of `(X, Y)` — or elapsed time
`X` for audio. Never write lanes, vector widths, pixel loops, or memory strides.
The compiler owns equality saturation (algebraic simplification, FMA, CSE),
variance hoisting (uniforms once per call, `Y`-only once per row, fold-invariant
code out of loops), guarded SIMD branch skipping, tiling, and native emission
for AVX2, AVX-512, NEON, WASI SIMD128, Metal, and WGSL.

## Scope & Hard Guardrails

1. **Write math in `kernel!`, NOT the Rust `Kernel::` fluent builder.**
   `Kernel::x().sub(...).mul(...)` is legacy IR plumbing: it hides equations in
   borrow noise, bypasses mask type checking, and loses `<Entry>Args` structs.
   Keep host Rust thin: wire tables (`DiscreteManifold`/`DiscreteParam`),
   dynamic trees, and library combinators (`Map`, `Unit`, `Outline`, `Rgba`,
   `ui::Surface`, `sdf::Point::surface`, `scene3d`).
2. **Never write imperative pixel/sample loops or hand-rolled SIMD.**
   Evaluate fields via `Lattice` / `SceneLattice` / `AudioScene`, never scalar
   `for y .. for x ..` loops or platform `#[cfg]` SIMD intrinsics.
3. **Never reach for retired APIs or invent a `Camera` struct.**
   `Field`, `Manifold::eval_raw`, `Fix`, `Jet2`/`Jet3`, `Z`/`W` axes,
   `BoundManifold`, and `materialize` are **deleted**. In 3-D, PixelFlow obeys
   the **Fixed Observer** invariant (observer at the origin; see `scene3d` below)
   — never invent a `Camera` struct.
4. **Stay in the kernel-author lane.**
   Depend on `pixelflow-compiler`, `pixelflow-core`, `pixelflow-graphics`, and
   `pixelflow-runtime` — **never** `pixelflow-ir`, `pixelflow-search`, or
   `pixelflow-codegen`. If a task requires changing compiler/IR/backends, stop
   using this skill and read `docs/DENOTATION.md` and the `ontology` skill.

---

## The Core Algebraic Laws

### 1. Canonical `(0, 0)` / `[0, 1]` primitives — place by `with`, `.at`, or `Map`
Define every shape, segment, icon, material, UI widget, and envelope in its
canonical local frame (e.g. a segment is `(0, 0) -> (1, 0)`). Never bake world
coords, stage centers, lengths, or squash into a primitive; place it by pullback:
- **Lexical `with (u, v) { ... }` / `with point_rec { ... }` in `kernel!`**
  (legal in `pub fn` entries & closures, **not** private `fn` helpers): rebinds
  ambient `(X, Y)` and any `pub fn` entry called inside **without warping outer
  `let` bindings**. `DX`/`DY` inside `with` still differentiate w.r.t. screen
  `(X, Y)` via the exact chain rule. Prefer `with` over threading manual `(lx, ly)`
  locals when mixing screen-space `let`s with local-frame entries; use dynamic
  `f.at(u, v)` when warping an already-constructed field value everywhere.
- **Host coordinate category `coord::Map`:** compose smooth 2-D maps with
  `Map::id`, `.then`, `.apply(&k)`, `.apply_record(&r)`, `.pull(&rgba)`, and
  `.jacobian_det()`. **One generator `Map::rotate(angle_or_field)`** handles
  rigid rotation, vortex swirls, storm eyes, and spirals; reach for
  `Map::{translate, scale, displace, mirror_x, mirror_y, fold_x, fold_y,
  fold_radial(n), polar, floor(focal), segment, tile, refract, curl}` instead of
  hand-rolling trig warps.
- **Coordinate discipline:** `X`/`Y` (and `with`) are legal only in `pub fn`
  entries & closures; private `fn` helpers take explicit `(x: f32, y: f32)`.

### 2. Symbolic derivatives (`DX`, `DY`, `DXX`, `DXY`, `DYY`) — never hand-differentiate
- **Never** hand-compute curve slopes, warped gradients, or finite-difference
  neighbor taps (`f(x, y - h) - f(x, y)`). Write `DX(e)` / `DY(e)` (or
  `k.dx()` / `k.dy()`) and let the chain rule carry through `.at`, `with`, and
  `Map` automatically.
- **`LowerDwrt` differentiates `SUM` `Reduce` folds natively** via linearity
  `d(Σ_i f) = Σ_i d(f)` — so `DX(fbm_noise)`, `-DY(density)` for cloud rim
  lighting, and `Map::curl(&fbm_noise, s)` work directly with zero finite
  differences. (Only discrete table lookups and non-sum folds remain opaque.)
- **Differentiate smooth unclamped `Real` fields before `.abs()` or `Unit`:**
  `DX(u.abs())` is `NaN` at `u == 0`, and clamping kills derivatives on
  plateaus. Differentiate signed residual `e = Y - f(X)` *before* `.abs()`, and
  differentiate before crossing `Real → Unit`.

### 3. Cross `Real → Unit` once — zero `.clamp(0.0, 1.0)` spam
`pixelflow_graphics::unit::Unit` denotes a `[0, 1]` scalar field (coverage,
opacity, mask, reflectance):
- **Cross from `Real → Unit` once** via `Unit::ramp(lo, hi, x)`,
  `Unit::smooth(lo, hi, x)`, `Unit::optical(tau)` (`1 - exp(-max(tau, 0))`),
  `Unit::from_signed(s)`, `Unit::clamp(x)`, or `Unit::{constant, zero, one}`.
- **Inside `Unit`, every op is closed with zero clamps:** `*`, `mul`, `invert`,
  `screen`, `mix`, `min`, `max`, `sqrt`, `pow`, `select`, `at(&map)`, `at_xy`.
  Exit via `lerp(lo, hi)` or pass directly into `colors::tint` (`Into<Kernel>`).

### 4. Use `pixelflow-graphics` before writing primitives (no ad-hoc curves or cameras)
Full catalog & recipes: [references/graphics-index.md](./references/graphics-index.md).

| Need | Use `pixelflow_graphics::...` |
|---|---|
| Closed `[0, 1]` masks, ramps, Beer–Lambert | `unit::Unit::{ramp, smooth, optical, from_signed, clamp, invert, screen, mix, pow}` |
| Composable 2-D maps, swirls, curl, tiling | `coord::Map::{id, then, rotate, fold_radial, polar, floor, segment, tile, refract, curl}` |
| Curved shapes, runes, crescents, ribbons | **`vector::Outline::builder()`** (`move_to`/`line_to`/`quad_to`/`cubic_to`/`close`/`build`) + **`outline.coverage().at(&map)`** (or `.coverage_with(rule, filter).at(&map)`) — exact Stokes Gauss–Legendre + Jacobian AA |
| Multi-layer vector art & `.svg` icons | `svg::Drawing` / `pixelflow_svg::include_svg!` |
| SDF AA, bloom, unit segments, guarded surfaces | `sdf::{paint, bloom, paint_bloom, aa, unit_segment, segment_frame, Point::surface, Shape}` |
| Procedural noise, fBm, domain warping | `noise::{cell_hash, value_noise, gradient_noise, fbm_noise, warped_noise, value_fbm2}` |
| Screen post-warps, luma, vignette, chromatic | `warp::{Warp, luma, vignette, chromatic}` |
| 2-D/3-D falloffs, glints, SH diffuse, shadows | `lighting::{DiffuseSh, CutoutLight, diffuse, lift, radial_falloff, floor_falloff, star8}` |
| Fixed-Observer 3-D optics (NO `Camera` struct!) | `scene3d::{Ray::{through_screen, reflected, refracted, pinhole, pinhole_to_screen}, Plane::{at_height, at_depth}, Sphere, fresnel, height_normal, Rgba}` |
| Rigid 2-D joint rigs, interactive UI, text | `space::Space`, `ui::Surface`, `fonts::text` |

### 5. Don't cargo-cult 1-op `kernel!` wrappers
Every `f32` param on a `pub fn` entry mints a uniform slot and blocks constant
folding. Compose transforms inside real `kernel!` entries via `with` / `.at` or
with `coord::Map` (constant `Map` generators mint zero uniforms).

---

## Anti-Patterns: Wrong vs. Right

### 1. Procedural `(lx, ly)` threading & dynamic `.at` traps vs. lexical `with`
```rust
// WRONG — threads (lx, ly) everywhere, or .at(...) accidentally warps outer `let`s
let screen_fade = (X / 960.0).clamp(0.0, 1.0);
let bad = (screen_fade * ring(r)).at(X - cx, Y - cy); // warps screen_fade too!
```
```rust
// RIGHT — lexical `with` rebinds `(X, Y)` & called entries; outer `let` stays unwarped
kernel! {
    pub struct Pt { pub u: f32, pub v: f32 }
    pub fn ring(r: f32) -> f32 { X.hypot(Y) - r }
    pub fn faded_ring(cx: f32, cy: f32, r: f32) -> f32 {
        let screen_fade = (X / 960.0).clamp(0.0, 1.0);
        with (X - cx, Y - cy) {              // or `with my_pt { ... }` for 2-f32 records
            let s = ring(r);                 // signed SDF at (X - cx, Y - cy)
            let g = DX(s).hypot(DY(s)).max(1e-6); // differentiate BEFORE .abs()!
            screen_fade * (0.5 - s.abs() / g).clamp(0.0, 1.0)
        }
    }
}
```

### 2. Defensive `.clamp(0.0, 1.0)` spam & finite differences vs. `Unit`, `Map`, and `DX`/`DY`
```rust
// WRONG — finite differences on fBm, hand-rolled swirl trig, repeated clamps
let rim = (fbm.at(&x, &y.sub(&k(0.01))).sub(&fbm)).mul(&k(100.0)).clamp(&k(0.0), &k(1.0));
let mask = rim.mul(&alpha).clamp(&k(0.0), &k(1.0));
```
```rust
// RIGHT — native SUM-fold DX/DY, Map::rotate/curl, single Real -> Unit crossing
let fbm = Map::scale(24.0, 24.0).apply(&noise::fbm_noise(17.0));
let flow = Map::curl(&fbm, 6.0);                 // divergence-free via exact DX/DY
let rim = Unit::smooth(-0.05, 0.25, fbm.dy().neg()); // differentiate BEFORE Unit!
let cloud = Unit::optical(density).mul(&rim);    // closed on [0, 1], zero clamps
```

### 3. Stacked-ellipse icons vs. Stokes `Outline::builder().coverage().at(&map)`
```rust
// WRONG — approximating a crescent/rune with hacked ellipses or hand SDFs
let crescent = (x.hypot(&y).sub(&k(r))).max(&x.sub(&k(4.0)).hypot(&y).sub(&k(r)).neg());
```
```rust
// RIGHT — exact Stokes Gauss–Legendre coverage + symbolic Jacobian AA under any Map
let moon = Outline::builder()
    .move_to([0.0, -1.0]).quad_to([1.35, 0.0], [0.0, 1.0])
    .quad_to([0.35, 0.0], [0.0, -1.0]).close().build();
let place = Map::translate(cx, cy).then(Map::rotate(tilt)).then(Map::scale(r, r));
let cov: Unit = moon.coverage().at(&place);      // or .coverage_with(EvenOdd, Smooth)
```

### 4. Inventing a `Camera` struct vs. Fixed-Observer `scene3d` optics
```rust
// RIGHT — observer stays at the origin; Ray, Plane, height_normal, fresnel compose
let ray = Ray::through_screen(w, h);
let floor = Plane::at_height((-1.0).into()).hit(&ray);
let n = scene3d::height_normal(&ripples, &floor);
let refl_uv = ray.reflected(&n).pinhole_to_screen(w, h); // Map back to screen coords
let refl_k: Unit = scene3d::fresnel(0.02, &ray, &n);     // Schlick Fresnel in [0, 1]
```

---

## Language & Execution Essentials

- **Prefer `kernel! { ... }` item blocks** over closures: `const`, `pub struct`,
  private `fn` helpers, and `pub fn` entries. Compile once per extent and rebind
  uniforms per frame via `<Entry>Args::write_into(&mut block)` with zero alloc.
- **Automatic variance hoisting:** uniforms hoist per call; `Y`-only per row;
  `SceneLattice::compile_scene` bakes static scenery into float atlases.
- **`if` for coarse SIMD skip, continuous algebra for smooth edges:**
  combine `bool` masks with `&` / `|` (never `&&`, `||`, `!`). For `Rgba`, blend
  AA edges continuously (`mix`, `tint`, `hit.over`) and use `if` / `Rgba::select`
  / `sdf::Point::surface` for whole-material guards. Never manipulate packed `u32`.
- **Bounded folds are the only iteration** (no `for`/`while`/`loop`/`mut`/arrays):
  `(lo..hi).map(|i| e).sum()` / `.product()` / `.fold(±INF, f32::min|max)` and
  `.any`/`.all`. Bounds: `usize` const or unchanged `n: usize` param (`≤ 2²⁴`).
- **Product records & library fields:** return `struct` of `f32`s (`RecordKernel<R>`;
  dead fields vanish on `.project(R::FIELD)`), or `Rgba` / `ui::Surface` directly.

---

## Authoring & Verification Workflow

1. **Denote the field mathematically** (domain, range, `Real` vs. `Unit`, `const` vs. uniform).
2. **Check [references/graphics-index.md](./references/graphics-index.md)** first,
   then compose canonical primitives with `with`, `Map`, `Unit`, `Outline`, and `scene3d`.
3. **Keep host wiring thin** (compile once per extent, rebind `Args`).
4. **Respect the numeric contract** (`|x| < 2²⁰` for trig — use `time % period` for
   looping audio; counts `≤ 2²⁴`; no NaN-order or `.5`-round-tie assumptions).
5. **Verify against an external scalar oracle:** non-power-of-two extents (`19×7`),
   `[0, 1]` & finiteness invariants, `Args::write_into`, guard continuity, CPU/Metal parity.

---

## Reference Guides (Read on Demand)

- **`pixelflow-graphics` capability catalog & recipes:** [references/graphics-index.md](./references/graphics-index.md)
- **Complete `kernel!` syntax, `with`, folds, records, words, and refusals:** [references/language.md](./references/language.md)
- **Host composition, `Lattice`, `UniformBlock`, `DiscreteParam`, `Rgba`, `ui::Surface`, `AudioScene`:** [references/composition-and-runtime.md](./references/composition-and-runtime.md)
- **Floating-point contract, domains, masks, ISA differences, and oracle testing:** [references/numeric-contract.md](./references/numeric-contract.md)
