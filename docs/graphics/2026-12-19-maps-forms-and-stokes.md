# Maps, forms, and Stokes

**Status:** Proposed

**Created:** 2026-12-19

**Verified against:** `54e3a8cc4` (`main`)

**A picture is a function on a manifold. Every spatial effect is a map
between manifolds, every local geometry operator is an exterior
derivative, and every filled region is Stokes' theorem.**

This page follows [`2026-12-15-every-material-has-an-origin.md`](2026-12-15-every-material-has-an-origin.md)
to closure. Once every material and shape owns its own origin `(0, 0)`
(and every 1-D primitive owns `[0, 1]`), the remaining complexity in
graphics and VFX code comes from three missing concepts: first-class
coordinate maps, differential forms (`∇`, `∇⊥`, pullback), and Stokes'
theorem over boundaries.

---

## 1. The problem in plain English (Abbott)

A 2-D visual scene assigns a colour to every point of the screen. The
scene is built from simpler fields — distances to canonical shapes,
heightfields such as water or clouds, procedural noise, painted plates,
and closed regions bounded by curves such as TrueType glyphs, SVG
layers, or spell silhouettes.

Each building block is described in its own natural coordinates, never
knowing where on screen it will land, how big it is, whether it is
turned, squashed onto a perspective floor, mirrored in a puddle, tiled
across the sky, folded into six-fold symmetry, or bent by wind. A
caller places, warps, repeats, or reflects any block by mapping the
caller's coordinates into the block's coordinates before sampling it.
Maps compose: applying one map after another yields a single map.

Warping coordinates distorts lengths and areas. To draw a sharp
antialiased edge or compute a physical slope, we need how fast a field
or a map changes across a pixel. A scalar heightfield's slope determines
surface normals for lighting, refraction offsets for water or heat haze,
and — turned ninety degrees — divergence-free swirling flow. An
implicit curve's value divided by the magnitude of its slope gives
screen-space distance to the curve, regardless of what warps preceded it.

A filled region is bounded by oriented curves (lines, quadratic or cubic
Béziers). Its coverage at a pixel is the fraction of that pixel's filter
weight falling inside the region. Integrating the pixel filter over the
interior of the region equals integrating the filter's horizontal
antiderivative around the region's boundary. Pulling the region through
a smooth coordinate map pulls the boundary integral back along the same
map.

### Glossary

| Category | Nouns |
|---|---|
| Values on the plane | **Field** (`Real`), **Unit** (`[0, 1]` coverage/opacity/density), **Paint** (`Color`), **Boundary** (oriented closed curves), **Filter** (separable pixel kernel) |
| Geometry of space | **Map** (point-to-point coordinate transform), **1-Form** (covector field: slope/circulation), **2-Form** (signed area density), **Ray / Plane / Normal** (analytic 3-D optics in `scene3d`) |
| Verbs | **pull** (`at`), **compose** (`then`), **differentiate** (`d`), **transfer** (`Real → Unit`: `ramp`, `smooth`, `optical`), **normalize** (implicit distance), **reflect / refract / fresnel** (3-D ray optics), **curl** (heightfield → divergence-free flow), **integrate** (Stokes boundary → `Unit` coverage) |
| Invariants | Pullback respects identity and composition; `d` commutes with pullback; `d(d(f)) = 0`; `d` is linear over sums; `Unit` is closed under `*`, `invert`, `screen`, `mix`, `sqrt`, `pow`, `min`, `max`; boundary integral equals interior filtered area; zero displacement is the exact identity |

---

## 2. The denotation (Elliott)

Each type denotes a mathematical object over the plane $\mathbb{R}^2$
(extending [`docs/DENOTATION.md`](../DENOTATION.md)):

| Type | Meaning $\mu$ | Representation |
|---|---|---|
| `Field` | $0$-form: $\mathbb{R}^2 \to \mathbb{R}$ (unbounded: distances, heights, angles, optical depth $\tau$) | `Kernel` |
| `Unit` | Closed unit field: $\mathbb{R}^2 \to [0, 1]$ (coverage, opacity, mask, Fresnel reflectance) | `Unit(Kernel)` |
| `Map` | Smooth map $g : \mathbb{R}^2 \to \mathbb{R}^2$ | `RecordKernel<Point2>` (`(u, v)`) |
| `Form1` | $1$-form: $\omega = \omega_x\,dx + \omega_y\,dy$ | `RecordKernel<Form1>` (`(dx, dy)`) |
| `Form2` | $2$-form: $\alpha\,dx \wedge dy$ | `Kernel` |
| `Boundary` | Oriented $1$-chain $\partial\Omega$ of polynomial arcs (lines, quadratics, cubics) | `vector::Outline` |
| `Filter` | Separable unit-mass pixel kernel $W(u, v) = \phi(u)\,\psi(v)$ with CDF $\Phi(u) = \int_{-\infty}^u \phi(s)\,ds$ | `const` filter spec (box, smoothstep, quadratic B-spline) |
| `Paint` | $\mathbb{R}^2 \to \text{Color}$ | `Rgba` |

### Laws

#### 2.1 Category of Maps and Contravariant Pullback
`Map` forms a category under identity and composition:

```
id(x, y)       = (x, y)
(f.then(g))(p) = g(f(p))              // f applied first to coordinates, then g
```

Every field, form, paint, UI surface, and boundary is a **contravariant functor**
on `Map` (pullback $g^*$, spelled `.at(g)`):

```
id*(x)          = x
(f.then(g))*(x) = f*(g*(x))
```

On each sort, pullback is forced by the chain rule:

```
g*(f)           = f ∘ g                                                   (0-form)
g*(ω_x dx + ω_y dy)
                = ( (ω_x∘g)·∂_x u + (ω_y∘g)·∂_x v ) dx
                + ( (ω_x∘g)·∂_y u + (ω_y∘g)·∂_y v ) dy                    (1-form)
g*(α dx ∧ dy)   = (α ∘ g) · (∂_x u · ∂_y v − ∂_y u · ∂_x v) dx ∧ dy       (2-form)
```

Displacement maps $g(p) = p + \Delta(p)$ additionally form an additive
monoid with identity $\Delta = (0, 0)$ so independent warps (camera
shake, shockwave, swirl, refraction) superpose without order bias.

#### 2.2 Exterior Derivative and Naturality
`d` is defined by `Dwrt` (`DX`, `DY`):

```
d(f)            = (∂_x f) dx + (∂_y f) dy                                 (0-form → 1-form)
d(ω_x dx + ω_y dy)
                = (∂_x ω_y − ∂_y ω_x) dx ∧ dy                             (1-form → 2-form)
d(d(f))         = 0                                                       (closedness)
d(g* x)         = g*(d x)                                                 (naturality: Dwrt survives .at)
d(Σ_i f_i)      = Σ_i d(f_i)                                              (linearity over Monoid::Add)
```

> **Engine obligation:** `d(Σ_i f_i) = Σ_i d(f_i)` is already a law in
> `docs/DENOTATION.md` §3, but `LowerDwrt` in `pixelflow-ir/src/passes.rs`
> currently declines `ExprData::Reduce`. Implementing `Monoid::Add`
> linearity in `LowerDwrt` is what makes `d` work on `fbm`, `warped_noise`,
> and summed Stokes forms.

#### 2.3 Canonical Map Generators (No Special Cases)
Every spatial transform in 2-D graphics is an instance of `Map`:

- **Rigid & affine:**
  - `translate(dx, dy)` = `(X - dx, Y - dy)` — works for constants, uniforms, *or* fields (`dx = axis(Y, t)` bends a funnel or smoke spine; `(dx, dy) = wobble(t)` is camera shake; `dy = amp · sin(freq · X)` is a waving ribbon).
  - `scale(sx, sy)` = `(X / sx, Y / sy)` — zoom, punch-zoom (`1 / (1 + a)`), perspective squash.
  - `rotate(θ)` = `(X cos θ + Y sin θ, Y cos θ - X sin θ)` — where `θ` is **any** `Field`:
    - constant/uniform `θ` → rigid rotation (`space::rotate`)
    - `θ = twist · window(r / R)` → vortex swirl
    - `θ = twist · R²/(R² + r²) - spin · t` → storm eye
    - `θ = k · r` → Archimedean spiral
  - `mirror_y()` = `(X, -Y)` — planar reflection about `Y = 0` (`translate(0, line).then(scale(1, 1/squash)).then(mirror_y()).then(translate(0, -line))`).
  - `segment(a, b)` — affine map sending `a → (0, 0)` and `b → (1, 0)` (unit `[0, 1]` frame).
- **Symmetry, repetition, projection:**
  - `fold_x()` = `(|X|, Y)` — bilateral symmetry.
  - `fold_radial(n)` — dihedral fold into `[0, π/n]` (stars, bursts, snowflakes, flowers).
  - `polar()` = `(hypot(X, Y), atan2(Y, X) / τ)`.
  - `tile(w, h)` — maps `ℝ²` to `(local_x, local_y)` in `[-w/2, w/2) × [-h/2, h/2)` plus integer cell `(cx, cy)`.
  - `floor(focal)` = `(X / max(Y, 1), focal / max(Y, 1))` — pinhole ground plane with vanishing point at `(0, 0)`.
- **Heightfield-induced maps (via `d`):**
  - `refract(h, k)` = `displace(k · ∂_x h, k · ∂_y h)` — water ripples, wind chop, heat haze, glass lensing.
  - `curl(ψ, k)` = `displace(k · ∂_y ψ, -k · ∂_x ψ)` — divergence-free flow (since `∂_x(∂_y ψ) + ∂_y(-∂_x ψ) = 0`).

#### 2.4 Codomain Duality: `Unit` (`[0, 1]`) and `Real → Unit` Transfers
Just as every geometry owns the canonical unit domain `(0, 0)` / `[0, 1]`
and `Map` bridges world space into it, every coverage, opacity, mask, and
reflectance owns the closed unit codomain `Unit = [0, 1]`:

```
Closure laws (Unit × Unit → Unit, zero clamps needed downstream):
  a * b                 modulate / attenuate
  1 − a                 invert
  a + b − a·b           screen (probabilistic union)
  mix(a, t, b)          convex blend
  min(a, b), max(a, b)  lattice meet / join
  sqrt(a), pow(a, p)    monotone shape curves (p ≥ 0)
```

`clamp` belongs **only** at the explicit boundary crossing `Real → Unit`:
- `Unit::ramp(lo, hi, x)` — 1-D contramap of `clamp(u, 0, 1)` onto `[lo, hi]`.
- `Unit::smooth(lo, hi, x)` — $C^1$ cubic smoothstep over `[lo, hi]`.
- `Unit::optical(tau)` = $1 - e^{-\max(\tau, 0)}$ — Beer–Lambert law mapping
  unbounded optical depth $\tau \ge 0$ smoothly into $[0, 1)$ with no hard knee.
- `Unit::from_signed(s)` = $\frac{1}{2}(1 + s)$ — bijection $[-1, 1] \to [0, 1]$
  (for noise and trig; zero clamp needed).
- `sdf::aa(d)`, `sdf::bloom(d, r)`, `vector::coverage(...)`, `scene3d::fresnel(...)`
  all produce `Unit` directly; `tint` and `Rgba::mix` consume `Unit`.

**Calculus discipline:** Always differentiate smooth, unclamped `Real`
fields (`DY(noise)`, `DX(height)`, `DX(signed_residual)`) *before* crossing
into `Unit` — clamping first kills derivatives on saturated plateaus.

#### 2.5 Metric Normalization (Implicit Curves & Warped SDFs)
For any smooth scalar field $f$ (an implicit curve $f(p) = 0$ or a
warped signed distance), first-order screen-space distance is:

```
implicit_distance(f) = |f| / max(|df|, ε)         (differentiate signed f BEFORE |·|)
aa(d)                = Unit::ramp(0.5, −0.5, d / max(|dd|, ε))
```

Differentiating signed $f$ before taking $|f|$ avoids the $0 / |0|$
singularity of `DX(u.abs())` right on the curve centreline $f = 0$.

#### 2.6 Analytic 3-D Optics (`scene3d`) — Fixed Observer, Mirrors, Refraction & 2.5-D Stages
A painted 2.5-D stage (a backdrop wall meeting a perspective floor, with
standing figures, wet puddles, ripples, floor cracks, and point lights)
is **not** a collection of ad-hoc 2-D squash/fold/Fresnel hacks — it is
already `scene3d` under the **Fixed Observer** invariant (observer fixed
at `(0, 0, 0)` looking along `+Z`; moving the view moves the world by
contramap, never a `Camera` object):

- **`Ray::through_screen(w, h)`** and its inverse **`Ray::pinhole(&self)`**
  `(dx / dz, dy / dz)` map between screen pixels and unit rays $D \in S^2$
  with no `Camera` struct: any bounced or refracted ray projects straight
  back onto the canonical `z = 1` image plane via `ray.pinhole()`.
- **`Plane::at_height(y)`** and **`Plane::at_depth(z)`** intersect rays
  analytically in closed form, yielding `Hit { mask, point, normal }`
  plus exact symbolic **`hit.footprint()`** (automatic LOD for distant
  ripples, puddles, and floor textures).
- **Heightfield normal:** any scalar surface height $h(x, z)$ on a plane
  induces a physical unit normal $N = \text{normalize}(-\partial_x h,\, 1,\, -\partial_z h)$
  via `Dwrt`.
- **Reflection, refraction, and Fresnel** live once in `scene3d`:
  - `ray.reflected(&n)` — Householder reflection $R = D - 2(D \cdot N)N$
    (planar mirror at $N = \hat{y}$; rippled/chopped reflection for any
    perturbed $N$).
  - `ray.refracted(&n, eta)` — Snell's law $T$ (ice shells, crystal orbs,
    water submersion, shockwave lenses).
  - `fresnel(f0, &ray, &n) -> Unit` — Schlick reflectance
    $F_0 + (1 - F_0)(1 - \max(-D \cdot N, 0))^5$.
- **Point light on a 2.5-D stage:** one 3-D distance $|P - L|$ over the
  wall-and-floor `Hit::point` replaces separate upright and squashed
  floor-pool formulas.

#### 2.7 Stokes' Theorem (Exact Filtered Area of Any Boundary)
Let $W(u, v) = \phi(u)\,\psi(v)$ be a separable unit-mass pixel filter
with horizontal CDF $\Phi(u) = \int_{-\infty}^u \phi(s)\,ds$. Define the
$1$-form $\omega_{X,Y} = \Phi(x - X)\,\psi(y - Y)\,dy$. Because
$d\omega_{X,Y} = W(x - X, y - Y)\,dx \wedge dy$, Stokes' theorem gives:

```
coverage(Ω, W)(X, Y) = clamp( | ∮_{∂Ω} Φ(x(t) − X) · ψ(y(t) − Y) · y'(t) dt |, 0, 1 )
```

Under any smooth, locally invertible `Map` $g$, naturality of pullback
gives:

```
coverage(g(Ω), W) = clamp( | ∮_{∂Ω} g* ω_{X,Y} |, 0, 1 )
```

In pixel coordinates via the local Jacobian $J = Dg(X, Y)$, pulling the
boundary's control points through $J^{-1}$ puts the sample at `(0, 0)`
and the pixel footprint in the fixed unit square `[-½, ½]²`.

**Exact quadrature over `Reduce(Monoid::Add)`:**
On any smooth interval $[t_0, t_1]$ of a degree-$d$ polynomial arc $p(t)$:
- For the **box filter** ($\phi = \psi = \mathbf{1}_{[-1/2, 1/2]}$), the
  integrand $x(t)\,y'(t)$ has degree $2d - 1$. Fixed $N$-point
  Gauss–Legendre quadrature is **mathematically exact** whenever
  $2N - 1 \ge 2d - 1$, i.e. $N = d$:
  - $N = 1$ (midpoint) for lines ($d = 1$),
  - $N = 2$ for quadratic Béziers ($d = 2$, exact on degree 3 — replaces
    the hand-derived `trapezoid + bow` polynomial in `loop_blinn`),
  - $N = 3$ for **cubic** Béziers ($d = 3$, exact on degree 5 — no
    cubic-to-quadratic subdivision needed).
- For a **smooth polynomial filter** (e.g. smoothstep $\Phi(u) = 3s^2 - 2s^3$
  on $[-\frac{1}{2}, \frac{1}{2}]$ or quadratic B-spline), $\Phi$ has no
  corners at the pixel's left and right edges, so horizontal clipping
  (`t_left`, `t_right`) disappears and a single row-clipped Gauss–Legendre
  sum handles lines, quadratics, cubics, and smooth warps uniformly.

### What is NOT a concept

Each item left out of the denotation is one the code may not reintroduce:

1. **Uber-effect parameter structs** (`Plume`, `Mist`, `Storm`, `Floor`,
   `Funnel`, `Arcs`, `Emitter`, `Lamp`, `Glint`) that bundle unrelated
   kinematics, shapes, tiling, squash, and world positions behind 10–25
   fields.
2. **World coordinates, lengths, or perspective squash inside primitives.**
   Every shape lives at `(0, 0)` or `[0, 1]`; `Map` supplies placement,
   length, and squash.
3. **Separate swirl / storm-eye / spiral / rigid-rotation implementations.**
   All four are `Map::rotate(angle_field)`.
4. **Separate font, SVG, warped-vector, and hand-hacked curved-VFX
   rasterizers.** All closed curved silhouettes are `Boundary` evaluated
   by Stokes (with $J = I$ as the screen-aligned fast path for pre-split
   text runs).
5. **Hand-derived slopes, refraction polynomials, finite-difference
   relief taps, or hand-expanded `trapezoid + bow` area polynomials.**
   `d` (`Dwrt`) and exact Gauss–Legendre Stokes replace all of them.
6. **1-op `kernel!` plumbing wrappers** (`shift_coord`, `scale_coord`)
   that mint uniform slots for constants.
7. **Scattered defensive `.clamp(0.0, 1.0)` calls.** Clamping happens
   once at a `Real → Unit` transfer (`ramp`, `smooth`, `optical`, `aa`,
   `bloom`, `coverage`); `Unit` algebra is closed.
8. **A `Camera` object, or 2-D perspective/mirror/refraction/two-plane-light
   hacks.** The observer stays fixed at the origin (`Ray::through_screen`
   and `Ray::pinhole`); shifting the horizon or aiming the view shifts the
   world by contramap. Floors, mirrors, ripples, Fresnel, refraction, and
   stage point lights are analytic `scene3d` (`Plane`, `Ray::reflected`/
   `refracted`, heightfield `Normal`).

---

## 3. The code (Pike)

The algebra stays invisible. Callers never see `Functor`, `Monoid`, or
`ExteriorDerivative` traits — just plain types and methods:

```rust
// pixelflow_graphics::coord
pub struct Map { u: Kernel, v: Kernel }   // ℝ² → ℝ²

impl Map {
    pub fn id() -> Self;
    pub fn translate(dx: impl Into<Kernel>, dy: impl Into<Kernel>) -> Self;
    pub fn scale(sx: impl Into<Kernel>, sy: impl Into<Kernel>) -> Self;
    pub fn rotate(angle: impl Into<Kernel>) -> Self; // rigid, swirl, storm eye, or spiral
    pub fn mirror_y() -> Self;
    pub fn fold_x() -> Self;
    pub fn fold_radial(n: f32) -> Self;
    pub fn polar() -> Self;
    pub fn floor(focal: f32) -> Self;
    pub fn segment(a: [&Kernel; 2], b: [&Kernel; 2]) -> (Self, Kernel); // unit [0, 1] frame + len
    pub fn refract(height: &Kernel, strength: impl Into<Kernel>) -> Self; // +k · ∇h
    pub fn curl(potential: &Kernel, strength: impl Into<Kernel>) -> Self; // +k · ∇⊥ψ
    pub fn then(self, next: Self) -> Self;                                // next ∘ self
    pub fn add(self, other: Self) -> Self;                                // superpose displacements
    pub fn apply(&self, f: &Kernel) -> Kernel;                            // f.at(&self.u, &self.v)
    pub fn pull(&self, color: &Rgba) -> Rgba;                             // color.at(&self.u, &self.v)
}

// pixelflow_graphics::sdf (only where distance outside ink matters: bloom, stroke, CSG)
// 5 canonical unit generators at (0, 0) / [0, 1]:
//   unit_disk, unit_segment, unit_box, unit_diamond, unit_half_plane
//   (+ implicit_distance(e), aa(d), bloom(d, r), paint, paint_bloom)

// pixelflow_graphics::vector (shared by fonts, svg, and curved VFX)
//   Outline (Line, Quad, Cubic), coverage(&outline, &map, Filter::Box | Filter::Smooth)
```

### Verification laws (each equation in §2 becomes one test)
1. `map_identity_and_associativity`: `f.at(id) == f` and `f.at(a.then(b)) == f.at(b).at(a)`.
2. `dwrt_sum_linearity`: `DX(fbm_noise(s))` and `DY(fbm_noise(s))` match high-precision `f64` finite differences across non-power-of-two extents.
3. `curl_is_divergence_free`: `DX(curl_u) + DY(curl_v) == 0` to `f32` precision on `fbm_noise`.
4. `stokes_quadrature_matches_closed_form`: 2-point Gauss–Legendre Stokes matches `loop_blinn`'s exact area on quadratics and 3-point matches `f64` exact area on cubics without subdivision.
5. `stokes_commutes_with_contramap`: rotated/squashed/warped `Outline` via `coverage(&outline, &map)` matches high-resolution supersampled area oracle.
6. `zero_displacement_is_exact_identity`: `refract(h, 0)`, `curl(ψ, 0)`, `rotate(0)`, `translate(0, 0)` leave every pixel bit-for-bit identical.
