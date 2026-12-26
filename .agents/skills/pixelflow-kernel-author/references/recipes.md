# Worked Recipes: From a `kernel!` Block to Pixels

Each recipe here was compiled and rendered. Start from the one nearest your
task and change it. Timings are one thread on an Apple M2 Max and are there so
you can tell whether your own number is good.

## What goes where

| You are writing | Write it in | It has type |
|---|---|---|
| Shape geometry: distances, angles, local frames, repetition | `kernel!` | `f32` (a signed distance, negative inside), a record of them, or a `bool` mask |
| A `[0, 1]` coverage or opacity | host, from the kernel's `f32` | `Unit` (`Unit::ramp`, `Unit::smooth`). `sdf::aa`, `crisp` and `bloom` return a `Kernel` already in `[0, 1]`; pass it to `tint` as it is, without `Unit::clamp` |
| Colour: paint a distance, blend layers | host | `Rgba` (`sdf::paint`, `colors::tint`, `Rgba::mix`, `over`) |
| Choosing whole colours by region; the bounding guard | `kernel!` entry returning `Rgba`, or host `Rgba::select` | `Rgba` |
| Placement of a finished value | host `Map`, or `.at` / `with` in `kernel!` | same as its input |

Inside `kernel!` an `Rgba` can only be chosen (`if` / `.select`), placed
(`.at`), and written as a literal. There is no `Unit`, `mix`, `tint` or
`Rgba::new` inside the block, so a kernel returns reals and the host turns
them into coverage and colour. Host code that wires library values together
(`Map::translate(..).pull(&rgba)`, `paint(..)`, `uniform.kernel()`) is the
intended form, and so is one scaling of a uniform on its way into a library
call (`Map::rotate(clock.kernel().mul(&0.5.into()))`). What does not belong on the host is shape arithmetic spelled
with `Kernel::x().sub(..).mul(..)`.

## 1. A scene that animates: uniforms into `compile_scene`

A value that changes per frame is a `Uniform`. Mint it on the host, pass its
kernel into the entries that read it, name it when compiling, and bind a
number per frame. The program is compiled once.

```rust
use pixelflow_compiler::kernel;
use pixelflow_core::{Lattice, Uniform};
use pixelflow_graphics::render::scene::{SceneLattice, SceneProgram};
use pixelflow_graphics::scene3d::Rgba;
use pixelflow_graphics::sdf::paint;
use pixelflow_graphics::{Frame, PlatformPixel};

const W: u32 = 320;
const H: u32 = 240;

kernel! {
    const TAU: f32 = 6.2831855;
    const REACH: f32 = 1.0; // the antialiasing ramp reaches half a pixel past the edge

    /// Signed distance to a ring about (0, 0) whose radius breathes with `t`.
    /// An entry returning `f32` takes a host kernel as `impl Fn(f32, f32) -> f32`.
    pub fn ring(t: impl Fn(f32, f32) -> f32) -> f32 {
        let radius = 60.0 + 8.0 * (t(X, Y) * TAU).sin();
        (X.hypot(Y) - radius).abs() - 3.0
    }

    /// Everywhere the ring can be. An entry may return a mask.
    pub fn near_ring() -> bool {
        X.hypot(Y) < 60.0 + 8.0 + 3.0 + REACH
    }

    /// An entry returning `Rgba` is a field function: its `f32` parameters
    /// are fields, so a uniform's kernel is passed straight in.
    pub fn placed(cx: f32, cy: f32, picture: Rgba, back: Rgba) -> Rgba {
        (if near_ring() { picture } else { back }).at(X - cx, Y - cy)
    }
}

fn main() {
    let clock = Uniform::new(0.0);
    let cx = Uniform::new(160.0);

    let back = Rgba::rgb(0x101018);
    let lit = paint(0x66ddff, &ring(clock.kernel()), &back);
    let scene = placed(cx.kernel(), 120.0, lit, back.clone());

    // `Lattice::frame` takes `usize`; `Frame::new` takes `u32`.
    let lattice = Lattice::frame(W as usize, H as usize);
    let mut program = lattice.compile_scene(&scene, [clock, cx]).expect("compiles");

    let mut frame = Frame::<PlatformPixel>::new(W, H);
    for i in 0..60 {
        // Values in the order the uniforms were named above.
        program.bind([i as f32 / 60.0, 100.0 + i as f32]).render(&mut frame, 1);
    }
}
```

Measured: 14 ms to compile, 0.045 ms per frame (0.6 ns per pixel).

Things this recipe decides for you:

- **The uniform route for a colour scene is `Uniform` + `compile_scene` +
  `bind`.** `<Entry>Args::write_into` belongs to the scalar path
  (`Lattice::compile` and its `block()`); `compile_scene` has no block. An
  entry `f32` parameter that is a uniform (any entry returning `f32` or a
  record) and is not named in `compile_scene`'s list keeps its default on every
  frame, with no error. If your picture does not move, this is the first thing
  to check. The opposite mistake is loud: naming a uniform the scene never
  reads is refused with `unknown scene input`.
- **Which parameter spelling takes a host kernel.** In an entry returning
  `f32`, a record or `bool`: `t: impl Fn(f32, f32) -> f32`, read as `t(X, Y)`.
  In an entry returning `Rgba` (or another library field): plain `t: f32`;
  there `impl Fn` is refused. A uniform can also stay out of `kernel!`
  entirely: `Map::translate(cx.kernel(), cy.kernel()).pull(&picture)`.
- **`with` does not move a parameter.** `with (u, v) { .. }` rebinds `X`, `Y`
  and entries called inside it. An `Rgba` or kernel parameter named inside is
  unchanged. To place a parameter, use `.at(u, v)` as `placed` does.
- **A scene samples pixel centres.** Pixel `(i, j)` is evaluated at
  `(i + 0.5, j + 0.5)`. A shape centred on `(128, 128)` in a 256-wide frame is
  centred between pixels 127 and 128, which is what you want.
- **Saving a frame.** There is no image writer. A binary PPM is a header and
  three bytes per pixel:
  ```rust
  use std::io::Write;
  let mut out = std::io::BufWriter::new(std::fs::File::create(path)?);
  writeln!(out, "P6\n{W} {H}\n255")?;
  for p in &frame.data {
      out.write_all(&[p.r(), p.g(), p.b()])?;
  }
  ```

## 2. The bounding guard, and how to keep it

A whole-colour choice lets a SIMD batch that lies wholly outside the mask skip
the material's arithmetic. It is the largest single speed lever an author
holds: removing the guard made the trial scenes 1.4 to 2.3 times slower.
Nothing reports a missing guard.

- **Guard last.** The guard must be the outermost operation on the colour.
  Any `mix`, `tint`, `paint` or `over` applied to a guarded colour blends its
  channels and the choice is gone; the scene then costs exactly what the
  unguarded one costs. To fade or grade a guarded layer, do it inside the
  guard, on the material.
- **Stack guards by select, not by blend.** Finish each figure over the
  background inside its own guard, then choose between finished colours in
  painter order (`front.select(&front_mask, &behind)`).
- **Where the mask comes from.** For `sdf` library shapes, use
  `sdf::Point::new(&x, &y, scale).surface(|p| ..).select(&back)`; it derives
  the box. For a distance you wrote in `kernel!`, or an `Outline` coverage,
  `Point::surface` cannot see it: write a `-> bool` entry (as `near_ring`
  above) or an `-> Rgba` entry with `if inside { material } else { back }`,
  and include the antialiasing and glow reach in the box. Anything drawn
  outside the box is clipped with no error.

## 3. One distance, a fill and a stroke

Fill and stroke are two readings of one signed distance, so their edges cannot
drift apart. `sdf::paint` ramps over one pixel and is correct when the distance
is in pixels and has gradient length 1 (a true Euclidean distance, not scaled
or squashed).

```rust
kernel! {
    const HALF_WIDTH: f32 = 80.0;
    const HALF_HEIGHT: f32 = 48.0;
    const CORNER: f32 = 24.0;
    const HALF_STROKE: f32 = 2.0;

    pub struct Badge { pub fill: f32, pub stroke: f32 }

    /// Exact distance to a rounded box centred on (0, 0).
    fn rounded_box(x: f32, y: f32) -> f32 {
        let qx = x.abs() - (HALF_WIDTH - CORNER);
        let qy = y.abs() - (HALF_HEIGHT - CORNER);
        qx.max(0.0).hypot(qy.max(0.0)) + qx.max(qy).min(0.0) - CORNER
    }

    pub fn badge() -> Badge {
        let d = rounded_box(X, Y);
        Badge { fill: d, stroke: d.abs() - HALF_STROKE }
    }
}

// Host: paint in painter order, place, then guard (recipe 2).
let shape = badge();
let filled = paint(0x2f6fde, &shape.project(Badge::FILL), &back);
let stroked = paint(0xffc857, &shape.project(Badge::STROKE), &filled);
let placed = Map::translate(128.0, 128.0).pull(&stroked);
```

Measured with a guard: 16 ms to compile, 0.045 ms per 256×256 frame.

When the distance is not unit-gradient (an ellipse made by scaling one axis, a
field under a non-rigid `Map`, a height `Y - f(X)`), divide by the gradient
length before ramping: `sdf::aa(&d)` on the host, or in `kernel!`
`(0.5 - d / DX(d).hypot(DY(d)).max(1e-6)).clamp(0.0, 1.0)`. Without it the
edge ramp is wider or narrower than a pixel by the scale factor.

## 4. Repetition with a fold

```rust
kernel! {
    const TAU: f32 = 6.2831855;
    const PETALS: usize = 12;

    /// The nearest of PETALS petals: one `max` fold of coverages, each petal
    /// in its own rotated frame.
    pub fn petals() -> f32 {
        (0..PETALS).map(|i| {
            let a = (i as f32) * TAU / (PETALS as f32);
            with (X * a.cos() + Y * a.sin(), Y * a.cos() - X * a.sin()) {
                0.5 - ((X - 40.0).hypot(Y) - 12.0)
            }
        }).fold(f32::NEG_INFINITY, f32::max)
    }
}
```

- **Make the bound a `const` unless the count really changes at run time.**
  With a literal bound, `compile_scene` computes terms that depend only on the
  index (the `cos`/`sin` above) once, in a table. With a run-time bound
  (`n: usize`) they are recomputed for every pixel: the same 24-petal picture
  measured 2.05 ms per 320×240 frame with a literal bound and 4.15 ms with
  `n: usize` (27 and 54 ns per pixel; all fold figures here are that frame).
- **A run-time count in a colour scene** has one route today: an entry
  `pub fn scales(n: usize) -> f32`, compiled with
  `render::scene::compile_platform_packed(&color, [w, h])`, rebound with
  `ScalesArgs { n }.write_into(&mut block)` on `program.block()`, drawn as
  `Scene::Packed(program.frame_with(&block))`. It skips the scene planner, so
  use it only for this.
- **A fold costs its body once per index per pixel.** When each copy covers a
  small part of the frame, guard the body: `if near { copy } else { identity }`
  (identity is `f32::NEG_INFINITY` for `max`, `0.0` for a sum). Make `near` a
  cheap test that does not need the copy's own `sin`/`cos`, for example the
  angle of `(X, Y)` against the copy's sector, or a radius band. An `if` arm
  is skipped for a SIMD batch that lies wholly outside its condition, a whole
  fold included. This took a 24-copy ring from 3.6 ms to 1.5 ms. For many identical copies that do not overlap, fold the plane
  instead of the shape: `Map::fold_radial(n)` draws one copy in one sector and
  costs the same for any `n`. It pays off only when `n` is large: 24 copies
  measured 1.0 ms against 2.05 ms for the literal-bound fold, while for 5
  copies the fold was the faster of the two.
- **The monoids are sum, product, min, max, any, all.** There is no "over"
  fold. `max` of coverages gives a union with exact outer edges; where copies
  of different brightness overlap, the brighter wins and the inner edge is
  not antialiased. For painter order, fold the *index*: a `max` fold of
  `if covered_i { i as f32 } else { -1.0 }` finds the topmost copy, and the
  shape is then evaluated once more at that index (a helper taking the index
  as `f32`); a second fold for the next copy down gives the antialiased inner
  edge.

## 5. What a frame should cost

One thread, nanoseconds per pixel of the whole frame (frame time ÷ (width × height)), not per covered pixel:

| Scene | ns per pixel |
|---|---|
| Flat or `Y`-only gradient | 0.15 |
| One guarded SDF shape with a stroke | 0.7 |
| A table read plus a tint | 1.0 |
| Layered figure with a glow, guarded | 3 |
| The ray-traced chrome sphere reference (`bench_scene_chrome`) | 3.3 |
| Twelve full-frame blended layers, four channels | 12 |

If yours is several times its row, look for, in this order: a missing or
dissolved guard (recipe 2), a run-time fold bound (recipe 4), a static layer
recomputed every frame (below), full-frame blend layers that a region select
could replace.

**Static layers.** `compile_scene` may bake work that no uniform touches into
a table, but it is a priced decision, not a promise, and it does not report
what it chose. A scene compiled with an empty parameter list is priced as if
drawn once and bakes nothing. For a static layer that is expensive, bake it
yourself once and read the table in the scene:

```rust
let table = lattice.bake_pixels(&starfield); // DiscreteManifold, sampled at pixel centres
let stars = table.kernel();                  // reads the cell under the sample
```

This took a starfield layer from 0.30 ms to 0.08 ms per frame.

**Compiles you did not ask for.** `Lattice::compile` followed by the first
`collapse`, and the first `render` of a `compile_platform_packed` program,
each compile once more (the frame is drawn in bands, a different shape).
Draw one warm-up frame before timing, and never time a first frame.
`compile_scene` does this work up front.

**`Outline` coverage is exact and expensive to compile.** A two-curve outline
added 190 ms of compile and its per-frame cost is not removed by a guard. Use
it for shapes that need it (curved silhouettes, icons); use `sdf` circles,
capsules and boxes, or a closed-form distance, for the rest.
