# `pixelflow-graphics` Capability Index

Check this catalog **before** writing any SDF primitive, curve, unit clamp, coordinate map, noise, post-process warp, lighting falloff, rigid rig, 3-D ray intersection, UI control, or text renderer from scratch. Every module here produces pure `Kernel` / `Unit` / `Map` / `Rgba` / `Surface` expressions that fuse cleanly with your own `kernel!` entries (check rustdoc or `pixelflow-graphics/src/<module>.rs` for exact parameter order).

---

## Problem → Library Primitive Lookup

| Problem / Need | Reach For |
|---|---|
| Closed `[0, 1]` coverage, opacity, ramps, smoothstep, Beer–Lambert fog | `unit::Unit::{ramp, smooth, optical, from_signed, clamp, invert, screen, mix, pow}` |
| Composable 2-D coordinate maps (translate, scale, fold, polar, tile, segment) | `coord::Map::{id, then, translate, scale, fold_radial, polar, floor, segment, tile}` |
| Rigid rotation, vortex swirls, storm eyes, Archimedean spirals | `coord::Map::rotate(angle_or_field)` (one generator for constants, uniforms, and fields) |
| Divergence-free curl flow / advection from noise or potential | `coord::Map::curl(&potential, strength)` (works directly on `noise::fbm_noise` via native `SUM`-fold `DX`/`DY`) |
| Heightfield refraction / ripples | `coord::Map::refract(&height, strength)` |
| Cloud / smoke rim lighting without finite differences | `-DY(fbm)` / `fbm.dy().neg()` → `Unit::smooth(lo, hi, ...)` (`LowerDwrt` differentiates `SUM` folds natively) |
| Arbitrary curves, runes, crescents, ribbons, icons under warps | `vector::Outline::builder()...build().coverage().at(&map)` (or `.coverage_with(rule, filter).at(&map)`) |
| Multi-layer vector art, gradients, icons from `.svg` | `svg::Drawing` / `pixelflow_svg::include_svg!` |
| Wet floor / water reflections, refraction, Fresnel glazing (Fixed Observer; there is no `Camera`) | `scene3d::{Ray::{through_screen, reflected, refracted, pinhole_to_screen}, Plane::{at_height, at_depth}, height_normal, fresnel}` |
| SDF AA, bloom, unit segments, guarded surfaces | `sdf::{aa, bloom, paint_bloom, unit_segment, segment_frame, Point::surface, Shape}` |
| Tileable hashes, value/gradient noise, fBm, domain warp | `noise::{cell_hash, value_noise, gradient_noise, fbm_noise, warped_noise, value_fbm2}` |
| Screen-space shake/swirl post-warps, luma, vignette, chromatic aberration | `warp::{Warp, luma, vignette, Chromatic}` |
| 2-D/3-D falloffs, glints, SH diffuse, SDF cast shadows | `lighting::{DiffuseSh, CutoutLight, diffuse, lift, radial_falloff, floor_falloff, star8}` |
| Rigid 2-D frames & hierarchical joint rigs | `space::{Space, rotate}` |
| Continuous RGBA trees, blending, grading, textures, packing | `colors::{Rgba, tint, Texture, color_cube_for}` |
| Interactive menus/HUDs with unified paint + hit-testing | `ui::Surface` |
| Analytical TTF text & a baked glyph atlas (translation only) | `fonts::{Font, text, Glyph, GlyphAtlas}` |

---

## 1. `unit` — Closed `[0, 1]` Scalar Algebra (`Unit`)

**What it denotes:** A scalar field guaranteed to lie in `[0, 1]` everywhere (coverage, opacity, mask, reflectance). Cross from `Real → Unit` **once** at an explicit constructor; every operation inside `Unit` is algebraically closed on `[0, 1]` with **zero** clamps.

**Calculus discipline:** Always differentiate smooth unclamped `Real` fields (`DX`/`DY`, `.dx()`/`.dy()`) *before* crossing into `Unit` — clamping kills derivatives on saturated plateaus.

| Category | Item | Semantics |
|---|---|---|
| Constants | `Unit::constant(v: f32)`, `Unit::zero()`, `Unit::one()` | Finite constant in `[0, 1]` (panics outside `[0, 1]`) |
| `Real → Unit` | `Unit::clamp(x)` | `x.clamp(0, 1)` |
| `Real → Unit` | `Unit::ramp(lo, hi, x)` | `((x - lo) / (hi - lo)).clamp(0, 1)`; handles `lo > hi` and `lo == hi` (step at `x >= lo`) |
| `Real → Unit` | `Unit::smooth(lo, hi, x)` | $C^1$ cubic smoothstep `t²(3 - 2t)` over `ramp(lo, hi, x)` |
| `Real → Unit` | `Unit::optical(tau)` | Beer–Lambert `1 - exp(-max(tau, 0))`, `[0, ∞) → [0, 1)` |
| `Real → Unit` | `Unit::from_signed(s)` | `(0.5 + 0.5 * s).clamp(0, 1)` from `[-1, 1]` |
| Closed ops | `*`, `mul(&other)`, `invert()`, `screen(&other)` | `a * b` (also `Unit * f32`), `1 - a`, `a + b - a·b` |
| Closed ops | `mix(&t, &other)`, `min(&other)`, `max(&other)` | `other + (self - other) * t` (`t = 1` picks `self`), lattice meet/join |
| Closed ops | `sqrt()`, `pow(exp: f32)`, `select(&mask, &other)` | `√a`, `a^exp` (`exp >= 0`, exact `0^exp = 0`), masked choice |
| Pullback | `at(&map)`, `at_xy(u, v)` | Contravariant pullback along `coord::Map` or `(u, v)` |
| Escape | `lerp(lo, hi) -> Kernel`, `kernel()`, `into_kernel()` | Interpolate arbitrary reals; `Into<Kernel>` (owned & `&Unit`) plugs directly into `colors::tint` |

```rust
use pixelflow_graphics::{colors::tint, noise, unit::Unit};

// Differentiate smooth Real fBm BEFORE crossing into Unit:
let fbm = noise::fbm_noise(17.0);
let rim = Unit::smooth(-0.05, 0.25, fbm.dy().neg());
let fog = Unit::optical(density).screen(&rim); // closed on [0, 1], zero clamps
let lit = tint(0xfff4e0, &fog, &sky);
```

---

## 2. `coord` — Smooth 2-D Coordinate Map Category (`Map`)

**What it denotes:** Smooth 2-D coordinate maps `(X, Y) ↦ (u, v)` forming a category under `Map::id` and `Map::then`, acting contravariantly on `Kernel`, `Unit`, `RecordKernel`, and `Rgba`. Constant generators mint **zero** uniform slots.

| Category | Item | Semantics |
|---|---|---|
| Category | `Map::id()`, `Map::new(u, v)`, `u()`, `v()`, `pair() -> [&Kernel; 2]` | Identity `(X, Y)`, explicit pair, coordinate accessors |
| Composition | `a.then(b)` | Diagram order: `(a.then(b))(p) = b(a(p))`; satisfies `a.then(b).apply(f) == a.apply(&b.apply(f))` |
| Pullback | `apply(&k)`, `apply_record(&r)`, `pull(&rgba)` | Pull `Kernel`, `RecordKernel<R>`, or `Rgba` back along `(u, v)` |
| Calculus | `jacobian_det() -> Kernel` | Symbolic signed Jacobian `∂u/∂X·∂v/∂Y − ∂u/∂Y·∂v/∂X` |
| Affine | `Map::translate(dx, dy)`, `Map::displace(du, dv)`, `Map::scale(sx, sy)` | Place `(0, 0) → (dx, dy)`, sample at `p + Δ`, safe scale `(X/sx, Y/sy)` |
| Rotation / Swirl | `Map::rotate(angle)` | Versine pullback `(X cos θ + Y sin θ, Y cos θ − X sin θ)` (bit-exact at `0`); works for constants, uniforms, and fields (swirls, storm eyes, spirals) |
| Symmetry | `Map::mirror_x()`, `Map::mirror_y()`, `Map::fold_x()`, `Map::fold_y()`, `Map::fold_radial(n)` | Axis reflections, bilateral `|X|`/`|Y|` folds, dihedral `n`-fold half-sector `[0, π/n]` |
| Projections | `Map::polar()`, `Map::floor(focal)` | `(hypot(X, Y), atan2(Y, X) / TAU)`, pinhole ground plane `(X/max(Y,1), focal/max(Y,1))` |
| Frames & Tiling | `Map::segment([&ax, &ay], [&bx, &by]) -> (Map, Kernel)` | Canonical `[0, 1] × ℝ` segment frame (`a → (0,0), b → (1,0)`) + Euclidean length |
| Frames & Tiling | `Map::tile(w, h) -> (Map, [Kernel; 2])` | Centered periodic `[-w/2, w/2) × [-h/2, h/2)` + integer cell `[cx, cy]` |
| Differential | `Map::refract(&height, strength)`, `Map::curl(&potential, strength)` | Gradient refraction `p + s·∇h` and divergence-free curl `p + s·(∂ψ/∂Y, −∂ψ/∂X)` via symbolic `dx`/`dy` |

```rust
use pixelflow_graphics::{coord::Map, noise};

// Swirl + tile + divergence-free fBm curl flow:
let r = pixelflow_core::Kernel::x().hypot(&pixelflow_core::Kernel::y());
let swirl = Map::translate(cx, cy).then(Map::rotate(r.mul(&0.04.into())));
let fbm = Map::scale(24.0, 24.0).apply(&noise::fbm_noise(17.0));
let flow = Map::curl(&fbm, 6.0);
let warped_scene = swirl.then(flow).pull(&scene);
```

---

## 3. `vector` — Exact Stokes Vector Coverage (`Outline`)

**What it denotes:** Exact pixel-area coverage of oriented, closed quadratic Bézier paths (`Outline` of closed `Contour`s) under any smooth, locally invertible coordinate map via symbolic Jacobian pullback and Stokes Gauss–Legendre quadrature.

**When to reach for it:** Any curved silhouette, rune, crescent, ribbon, organic icon, emblem, or polygon. **Never** approximate curved outlines with stacked ellipses or hand-rolled SDF hacks when `Outline::builder()` + `outline.coverage().at(&map)` gives exact Jacobian anti-aliasing.

| Category | Item | Semantics |
|---|---|---|
| Builder | `Outline::builder() -> OutlineBuilder` | Ergonomic path builder (auto-closes on `move_to`/`build`) |
| Path commands | `move_to(p)`, `line_to(to)`, `quad_to(control, to)`, `cubic_to(c1, c2, to)`, `close()`, `build() -> Outline` | Exact quadratic segments; `cubic_to` subdivides via `push_cubic_as_quads` within `0.02` units |
| Coverage (`Unit`) | `outline.coverage() -> Unit` | Local-frame Stokes coverage (`FillRule::NonZero`, `Filter::Box`); compose with `.at(&map)` or `.at_xy(u, v)` — symbolic `DX`/`DY` carries exact pixel footprints through any `Map` |
| Coverage (`Unit`) | `outline.coverage_with(rule, filter) -> Unit` | Explicit `FillRule` and separable pixel `Filter` |
| Rules & Filters | `FillRule::{NonZero, EvenOdd}`, `Filter::{Box, Smooth}` | `Box`: exact 2-pt GL on `[-½, ½]²`; `Smooth`: $C^1$ cubic smoothstep 4-pt GL on `[-1, 1]²` |
| Low-level / Geometry | `coverage_at(&outline, [&u, &v])`, `coverage_with(&outline, [&u, &v], rule, filter)`, `push_cubic_as_quads`, `Contour::new`, `Segment::{Line, Quad}`, `Affine` | Direct `Kernel` evaluation, cubic-to-quad subdivision, host affine transforms (`outline.transformed`, `translated`, `append`, `bounds`) |

```rust
use pixelflow_graphics::{coord::Map, unit::Unit, vector::{FillRule, Filter, Outline}};

let rune = Outline::builder()
    .move_to([0.0, -1.0])
    .cubic_to([1.2, -0.8], [1.2, 0.8], [0.0, 1.0])
    .quad_to([0.35, 0.0], [0.0, -1.0])
    .close()
    .build();

let place = Map::translate(cx, cy).then(Map::rotate(angle)).then(Map::scale(r, r));
let cov: Unit = rune.coverage().at(&place);
let soft: Unit = rune.coverage_with(FillRule::EvenOdd, Filter::Smooth).at(&place);
```

---

## 4. `scene3d` — Fixed-Observer Analytic 3-D Optics & Materials

**What it denotes:** Closed-form analytic ray intersections and optics under the **Fixed Observer invariant** (observer is always fixed at the origin; there is no `Camera` struct). Symbolic derivatives provide exact surface footprints (`Hit::footprint`) and physical heightfield normals (`height_normal`).

| Category | Item | Semantics |
|---|---|---|
| Rays | `Ray::through_screen(w, h)`, `Ray::towards([dx, dy, dz])`, `Ray::direction()` | Unit rays from origin (`[-aspect, aspect] × [-1, 1]`, y up) |
| Optics | `ray.reflected(&normal)`, `ray.refracted(&normal, eta)` | Householder reflection; Snell refraction (`eta = n₁/n₂`) with automatic TIR fallback to reflection |
| Pinhole `Map` | `ray.pinhole() -> Map`, `ray.pinhole_to_screen(w, h) -> Map` | Project onto `z = 1` `(dx/dz, dy/dz)` or invert `through_screen` back to pixel `(sx, sy)` |
| Geometry | `Sphere::{new(center, radius), hit(&ray), shadow(&ray, spread, footprint)}` | Analytic sphere intersection and soft angular-disk shadow |
| Geometry | `Plane::{at_height(y), at_depth(z), hit(&ray)}` | Horizontal `y = height` (normal `(0,1,0)`) or front-facing `z = depth` (normal `(0,0,-1)`) |
| Hits | `Hit::{mask(), point(), normal(), footprint(), select(&mat, &bg)}` | Exact symbolic pixel footprint; whole-color `select` skips unused material branches |
| Surface Optics | `fresnel(f0, &ray, &normal) -> Unit` | Schlick Fresnel `f0 + (1−f0)(1−max(−D·N, 0))⁵` as closed `Unit` |
| Surface Optics | `height_normal(&height, &hit) -> [Kernel; 3]` | Exact physical perturbed unit normal via 2×2 inverse screen-to-floor Jacobian |
| Built-ins | `sky(&ray)`, `checker(&x, &z, &footprint)`, `Rgba` | Elevation sky gradient and footprint-filtered perspective checkerboard |

```rust
use pixelflow_graphics::scene3d::{self, Plane, Ray, Sphere, checker, sky};

let ray = Ray::through_screen(w as f32, h as f32);
let floor = Plane::at_height((-1.0).into()).hit(&ray);
let n = scene3d::height_normal(&ripples, &floor);
let refl_map = ray.reflected(&n).pinhole_to_screen(w as f32, h as f32);
let refl_k = scene3d::fresnel(0.02, &ray, &n);
let wet_floor = refl_map.pull(&backdrop).mix(&refl_k, &checker(&floor.point()[0], &floor.point()[2], &floor.footprint()));
let scene = floor.select(&wet_floor, &sky(&ray));
```

---

## 5. `sdf` — Signed Distance Fields, AA, Bloom & Guarded Surfaces

**What it denotes:** Local signed distances (`d < 0` inside, `d > 0` outside) with conservative axis-aligned support bounds, screen-space antialiasing, radial bloom, and SIMD-skipping bounding guards.

**Key items:**
- **Canonical unit segment & frames:** `unit_segment` (`(0, 0) -> (1, 0)`), `segment_frame` (or `coord::Map::segment`).
- **Coverage, AA & bloom:** `crisp`, `aa` (gradient-normalized AA via `DX`/`DY`), `bloom`, `paint_bloom`, `paint(material, &distance, &back)`.
- **Bounded `Shape` combinators:** `circle`, `ellipse`, `diamond`, `capsule`, `rectangle`, `petal`, plus `.at`, `.mirrored`, `.union`, `.excluding`, `.expand`, `.metric`, `.indexed`, `.stroke`, `.above`, `.below`, `.left_of`, `.flutter`.
- **Guarded evaluation:** `Point::new(&x, &y, scale).surface(|p| ...)`, `Samples::{hit, glow}`, `Hit::{weighted, over}`, `Surface::select(&background)` — skips all shaded material outside the combined AA + glow bounding box.

**Read before choosing a shape:**
- `paint(material, &d, &back)` and `crisp(&d)` are `(0.5 - d).clamp(0, 1)`: a one-pixel edge **only** when `d` is a pixel-space Euclidean distance. `aa(&d)` divides by the gradient length first; use it for any scaled, squashed or warped distance.
- `circle`, `capsule` are true distances. `ellipse(radius, y_scale)` is a circle with `Y` scaled (`hypot(x, y·y_scale) − radius`): its edge ramp and its `glow` radius are stretched by `1/y_scale` along `Y`. `rectangle` is a max-norm field: gradient length 1 along its edges, not Euclidean outside the corners. `diamond` is an L1 field (`|x| + |y|·y_scale − r`): its gradient length is at least √2 everywhere, so `paint` gives an edge narrower than a pixel; use `aa`.
- There is no rounded rectangle. `rectangle(..).expand(r)` grows the box and leaves the corners square. Write the closed form in `kernel!` ([recipes.md](./recipes.md) recipe 3) or union a `rectangle` with two `capsule`s.
- `Point::surface` bounds come only from `Shape`s. A `kernel!` distance or an `Outline` coverage cannot be passed to `p.hit` and does not widen the box.
- `union` is `min` of distances: a glow around a union shows a crease where the two shapes meet.

```rust
use pixelflow_graphics::sdf::{Point, circle};

let disk = circle(12.0);
let moon = Point::new(&x, &y, scale).surface(|p| {
    let halo = p.glow(&disk, 6.0).weighted(0.3).over(0xffba68, &sky);
    p.hit(&disk).over(0xfff4cf, &halo)
});
let color = moon.select(&sky);
```

---

## 6. `svg` — Multi-Layer Vector Drawings & Build-Time AOT SVGs

**What it denotes:** An SVG document resolved to painter's-order exact-area `Layer`s with solid, linear, and radial gradient brushes, premultiplied over a background. Refuses unsupported features explicitly instead of silently dropping them.

**Key items:**
- **Runtime parsing (`feature = "svg"`):** `Drawing::parse(bytes, scale)`, `Drawing::read(bytes, View { scale, group, library })`, `Drawing::{frame, tiled, extent, layers, paint, channels, producers}`, `Frame { extent, origin, scale }`.
- **Build-time AOT (`pixelflow_svg::include_svg!`):** Compiles and links per-tile producers into the binary as a static `svg::Svg`; place via `svg.at(u, v)` (pixel frame) or `svg.place(x, y)` (user space).

---

## 7. `noise` — Procedural Hashes, Value/Gradient Noise, fBm & Domain Warping

**What it denotes:** Pure, deterministic, periodic procedural scalar noise fields in `(X, Y)` that stay safely inside the floating-point trig/lattice domain and compose via `.at(...)` or `coord::Map`. Because `LowerDwrt` differentiates `SUM` folds natively, `fbm_noise` supports exact `.dx()`/`.dy()`, `DX`/`DY`, and `Map::curl` / `Map::refract` with zero finite differences.

**Key items:**
- `PERIOD` — canonical tile period constant.
- `cell_hash` — deterministic per-integer-cell hash.
- `value_noise`, `gradient_noise` — single-octave smooth lattice noise.
- `fbm_noise`, `value_fbm2` — multi-octave fractional Brownian motion (natively differentiable).
- `warped_noise` — domain-warped noise field.

---

## 8. `warp` — Screen-Space Post-Warps & Color Post-Transforms

**What it denotes:** Additive screen-space displacement warps (`Warp`, `Offset`) and full-color grading/optical post-processing operators over `Rgba`. (For general composable coordinate maps, prefer `coord::Map`.)

**Key items:**
- `Warp::{shake, punch, shockwave, swirl, then, pull}`, `Offset`.
- `luma(&r, &g, &b)`, `vignette(..)`.
- `Chromatic { center, amount, half_w, scale }.disperse([&x, &y], &world)`: radial RGB dispersion about `center`. It is a struct with one method; there is no `chromatic` function.

---

## 9. `lighting` — Falloffs, Glints, SH Diffuse & Cutout Visibility

**What it denotes:** Physically grounded 2-D and 3-D lighting terms: smooth radial/floor falloffs, optical star glints, order-2 spherical harmonic diffuse environments, and analytic SDF shadow/contact occlusion.

**Key items:**
- **2-D unit light primitives & glints:** `lift`, `radial_falloff` (unit radius 1 at `(0, 0)`), `floor_falloff(elevation)`, `unit_ray`, `cross4`, `star8`.
- **Normals & environment diffuse:** `Normal::{dome, from_direction, lambert, visibility}`, `DiffuseSh::{ambient, directional, evaluate}`, `diffuse(albedo, gain)`.
- **SDF cutout shadows:** `CutoutLight { ray, spread, reach, footprint }.through(&shape, [x, y, z]) -> Visibility`, `Visibility::occlusion(ambient, direct)`, `contact_visibility(&shape, [&x, &y, &z], reach)`.

---

## 10. `space` — Rigid 2-D Frames & Joint Hierarchies

**What it denotes:** Forward-kinematic 2-D rigid transforms from a rest drawing to the sampling plane, paired with their inverse contramaps. Uniform joint angles hoist out of pixel loops automatically.

**Key items:**
- `rotate(&x, &y, angle)` — pull a sample back by `angle` radians around `(0, 0)`.
- `Space::root([&x, &y], origin, pivot, angle)`, `Space::{joint, point, inverse, sample, local, angle}`.

---

## 11. `colors` — Continuous RGBA Color Trees, Blending, Grading & Textures

**What it denotes:** Four continuous `[0, 1]` channel fields or a whole-color `Choice` tree (`Rgba`). Preserves whole-color choices to packing so SIMD batches skip unused material branches.

**Key items:**
- `Rgba::{new, rgb, from_rgba_bytes, clear, opaque, opaque_gray, at, mix, select, over, straight_over, premultiplied_over, grade, map_channels, fold, packed_for}`.
- `tint(material, coverage, &back)` — accepts `Kernel`, `Unit`, or `&Unit` (`Into<Kernel>`).
- `Texture::{from_rgba8, from_rgb8, at, rgba, sprite}` — bilinear sampled image/sprite atlas.
- `ColorCube`, `color_cube_for::<P>()` — format-aware RGBA packing (`Rgba8`, `Bgra8`, `PlatformPixel`).

---

## 12. `ui` — Interactive Menus, HUDs & Unified Paint/Reply Surfaces

**What it denotes:** `Surface` pairs a premultiplied `Rgba` picture with a `RecordKernel<Reply>` hit-test field so visual placement and pointer/drag interaction can never drift apart.

**Key items:**
- `Surface::{decoration, clear, shield, choice, button, slider, shortcut, color, reply, at, center, select, disabled, over, modal, ink}` (valid as a library field directly inside `kernel!`).
- Layout & widgets: `Id`, `Size`, `row`, `column`, `chamfer`, `label`, `meter`, `Button`, `Style`, `Catalog`.
- Input/picking: `fields::Reply`, `Picker`, `State`, `Input`, `Action`.

---

## 13. `fonts` — Analytical TrueType Text & the Glyph Atlas

**What it denotes:** Exact-area quadratic Bézier coverage for TrueType fonts (`Font::parse`), either evaluated analytically (`text`) or baked once per glyph into a float atlas of square tiles (`GlyphAtlas`).

**Placement is translation only.** A glyph's coverage is the area of the frame's unit pixel under ink, written in closed form in the frame the glyph was built in. Choose the size on the host (`text(&font, s, size_px)`, `GlyphAtlas::new(size_pt, ..)`) and move the result with a translation. A scaling, rotating or warping `.at` / `Map` covers a pixel of the wrong size, silently. For an outline that must scale or warp, use `vector::Outline::coverage().at(&map)` (section 3).

**Key items:**
- Loading & parsing: `Font::parse(bytes)`; `LoadedFont::new(source)` over a `FontSource` (in-memory bytes or `MmapSource::open(path)`); `FALLBACK_MONO` (embedded monospaced face).
- Analytical text: `text(&font, "Hello", size_px) -> Glyph` (`.kernel()`, `.paint(ink, paper)`).
- Baked glyphs: `GlyphAtlas::new(size_pt, density, capacity)`, `atlas.warm(&font, chars)`, `atlas.uv(&font, ch)`, `atlas.blank_uv()`. To cache one run yourself: `lattice.bake_pixels(&glyph.kernel())`.
- There is no `GlyphCache`, `CachedGlyph` or `CachedText`; those types were deleted, and `GlyphAtlas` is the cache.
