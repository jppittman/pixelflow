# Worked Recipes: From a `kernel!` Block to Pixels

Recipes 1, 3 and 4, including both workarounds in recipe 4, were compiled and
rendered as complete programs, and their timings come from those runs. Where a
block shows only the `kernel!` half or only the host half, the text says where
the other half is. Recipe 2 and recipe 5 are advice with one-line fragments.
Start from the recipe nearest your task and change it. Timings are one thread
on an Apple M2 Max and are there so you can tell whether your own number is
good.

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
call (`Map::rotate(clock.kernel().mul(&0.5.into()))`). A formula with a shape of its own reads better as a
`kernel!` entry than as a chain of `Kernel::x().sub(..).mul(..)`; a step or
two of `Kernel` methods joining existing kernels is ordinary host glue, as in
`pixelflow-runtime/examples/foldlight/art.rs`.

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
holds: removing the guard made the trial scenes 1.4 to 2.3 times slower, and
recipe 4's fold 3.4 times slower. Nothing reports a missing guard.

- **Guard last (a current engine limitation, not a rule of the language).**
  `select` on an `Rgba` keeps one choice for the whole colour. A `mix`, `tint`,
  `paint` or `over` applied to that colour reads its four channels, and each
  channel becomes its own select on the same mask. The picture is identical
  and the arms are still guarded, but the scene measured slower: recipe 3 with
  a fade applied after its guard took 0.087 ms a frame against 0.051 ms
  guarded and 0.108 ms unguarded, and the same fade applied to both arms
  inside the guard took 0.048 ms. Until the engine keeps the whole-colour
  choice through a blend, blend inside and select last.
- **Stack guards by select, not by blend.** Finish each figure over the
  background inside its own guard, then choose between finished colours in
  painter order: `front.select(&front_mask, &behind)`.
- **Where the mask comes from.** For `sdf` library shapes, use
  `sdf::Point::new(&x, &y, scale).surface(|p| ..).select(&back)`; it derives
  the box. For a distance you wrote in `kernel!`, or an `Outline` coverage,
  `Point::surface` cannot see it: write a `-> bool` entry (`near_ring` in
  recipe 1, `near_badge` in recipe 3) and include the stroke, antialiasing and
  glow reach in the box. Anything drawn outside the box is clipped with no
  error.
- **A mask is only for choosing.** The kernel a `-> bool` entry gives the
  host is a bit pattern, not `0.0`/`1.0`. Pass it to `select` and nothing
  else: multiplying or adding it is not refused today and gives garbage.

The one-line snippets in this section are fragments; recipes 1, 3 and 4 show
them in complete programs.

## 3. One distance, a fill and a stroke

Fill and stroke are two readings of one signed distance, so their edges cannot
drift apart. `sdf::paint` ramps over one pixel and is correct when the distance
is in pixels and has gradient length 1 (a true Euclidean distance, not scaled
or squashed).

```rust
use pixelflow_compiler::kernel;
use pixelflow_graphics::coord::Map;
use pixelflow_graphics::scene3d::Rgba;
use pixelflow_graphics::sdf::paint;

kernel! {
    const HALF_WIDTH: f32 = 80.0;
    const HALF_HEIGHT: f32 = 48.0;
    const CORNER: f32 = 24.0;
    const HALF_STROKE: f32 = 2.0;
    const REACH: f32 = 1.0;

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

    /// The badge's box, stroke and antialiasing included.
    pub fn near_badge() -> bool {
        (X.abs() < HALF_WIDTH + HALF_STROKE + REACH)
            & (Y.abs() < HALF_HEIGHT + HALF_STROKE + REACH)
    }
}

fn scene() -> Rgba {
    let back = Rgba::rgb(0x12141c);
    let shape = badge();
    // Painter order: fill, then stroke over it.
    let filled = paint(0x2f6fde, &shape.project(Badge::FILL), &back);
    let stroked = paint(0xffc857, &shape.project(Badge::STROKE), &filled);
    // Guard in the badge's own frame, then place the finished colour.
    let guarded = stroked.select(&near_badge(), &back);
    Map::translate(160.0, 120.0).pull(&guarded)
}
```

Compile and draw `scene()` with the host code of recipe 1 and an empty
parameter list. Measured at 320×240: 14 ms to compile, 0.051 ms per frame;
0.108 ms without the guard, with the same pixels.

When the distance is not unit-gradient (an ellipse made by scaling one axis, a
field under a non-rigid `Map`, a height `Y - f(X)`), divide by the gradient
length before ramping: `sdf::aa(&d)` on the host, or in `kernel!`
`(0.5 - d / DX(d).hypot(DY(d)).max(1e-6)).clamp(0.0, 1.0)`. Without it the
edge ramp is wider or narrower than a pixel by the scale factor.

## 4. Repetition with a fold

```rust
use pixelflow_compiler::kernel;
use pixelflow_graphics::colors::tint;
use pixelflow_graphics::coord::Map;
use pixelflow_graphics::scene3d::Rgba;

kernel! {
    const TAU: f32 = 6.2831855;
    const PETALS: usize = 12;
    const ORBIT: f32 = 60.0;
    const RADIUS: f32 = 14.0;
    const REACH: f32 = 1.0;

    /// Coverage of one disc petal whose centre is `ORBIT` along +X.
    fn petal(x: f32, y: f32) -> f32 {
        (0.5 - ((x - ORBIT).hypot(y) - RADIUS)).clamp(0.0, 1.0)
    }

    /// Coverage of the nearest of PETALS petals, each in its own frame.
    pub fn petals() -> f32 {
        (0..PETALS).map(|i| {
            let a = (i as f32) * TAU / (PETALS as f32);
            petal(X * a.cos() + Y * a.sin(), Y * a.cos() - X * a.sin())
        }).fold(f32::NEG_INFINITY, f32::max)
    }

    /// Everywhere a petal can be: the whole-colour guard's mask.
    pub fn near_petals() -> bool {
        let r = X.hypot(Y);
        (r > ORBIT - RADIUS - REACH) & (r < ORBIT + RADIUS + REACH)
    }
}

fn scene() -> Rgba {
    let back = Rgba::rgb(0x12141c);
    let lit = tint(0x74e39a, petals(), &back);
    let guarded = lit.select(&near_petals(), &back);
    Map::translate(160.0, 120.0).pull(&guarded)
}
```

Measured at 320×240: 13 ms to compile, 0.09 ms per frame; 0.31 ms without the
colour guard.

- **Make the bound a `const`.** With a literal bound, `compile_scene` computes
  terms that depend only on the index (the `cos`/`sin` above) once, in a
  table. With a run-time bound (`n: usize`) they are recomputed for every
  pixel: a 24-copy ring measured 2.05 ms per 320×240 frame with a literal
  bound and 4.15 ms with `n: usize`.
- **Guard the colour first; guard the fold body only if you measure a gain.**
  The body runs once per index per pixel, so when each copy covers a small
  part of the frame an `if near { copy } else { NO_COVER }` in the body can
  skip it. Two cautions. The value in the `else` arm must be a number or a
  `const` of your own (here `const NO_COVER: f32 = 0.0;`, right for a `max` of
  clamped coverages): `f32::NEG_INFINITY` is accepted only as the argument of
  `.fold(..)`, not in a body. And the test has to be cheaper than the copy.
  For the recipe above, an angular test per index made the frame slower
  (0.109 ms against 0.091 ms), because the body is already cheap and under the
  colour guard. In the fold re-trial, where the body was a heavier teardrop
  with a run-time bound, the same kind of test gave 2.4 times.
- **Many identical, mirror-symmetric copies that do not overlap:** fold the
  plane instead of the shape. `Map::fold_radial(n)` folds the plane into a
  half-sector, so it draws one copy mirrored about its own axis and costs the
  same for any `n`; a motif that is not mirror-symmetric comes out mirrored.
  It pays off only when `n` is large: 24 copies measured 1.0 ms against
  2.05 ms for the literal-bound fold, and for 5 copies the fold was faster.
- **The monoids are sum, product, min, max, any, all.** There is no "over"
  fold. `max` of coverages gives a union with exact outer edges; where copies
  of different brightness overlap, the brighter wins and the inner edge is
  not antialiased.

**Workaround: painter order without an "over" fold.** Fold the *index*
instead of the colour: one `max` fold finds the topmost copy under the sample,
a second finds the next one down, and the shape is evaluated again at those
two indices outside the folds.

```rust
kernel! {
    const TAU: f32 = 6.2831855;
    const PETALS: usize = 12;
    const ORBIT: f32 = 60.0;
    const RADIUS: f32 = 22.0; // wide enough to overlap the neighbours

    /// Brightness of copy `i`.
    fn shade(i: f32) -> f32 { 0.35 + 0.65 * i / (PETALS as f32) }

    /// Coverage of copy `i`.
    fn copy(i: f32, x: f32, y: f32) -> f32 {
        let a = i * TAU / (PETALS as f32);
        let u = x * a.cos() + y * a.sin();
        let v = y * a.cos() - x * a.sin();
        (0.5 - ((u - ORBIT).hypot(v) - RADIUS)).clamp(0.0, 1.0)
    }

    pub struct Layered { pub shade: f32, pub cover: f32 }

    /// The two topmost copies under the sample, higher index on top.
    pub fn layered() -> Layered {
        let top = (0..PETALS).map(|i| {
            if copy(i as f32, X, Y) > 0.0 { i as f32 } else { -1.0 }
        }).fold(f32::NEG_INFINITY, f32::max);
        let below = (0..PETALS).map(|i| {
            if (copy(i as f32, X, Y) > 0.0) & ((i as f32) < top) { i as f32 } else { -1.0 }
        }).fold(f32::NEG_INFINITY, f32::max);
        let c_top = if top >= 0.0 { copy(top, X, Y) } else { 0.0 };
        let c_below = if below >= 0.0 { copy(below, X, Y) } else { 0.0 };
        let under = shade(below) * c_below;
        Layered {
            shade: under + (shade(top) - under) * c_top,
            cover: c_top.max(c_below),
        }
    }
}

// Host: shade picks the ink, cover lays it over the background.
let l = layered();
let ink = Rgba::rgb(0x74e39a).mix(l.project(Layered::SHADE), &Rgba::rgb(0x0b2a1a));
let painted = ink.mix(l.project(Layered::COVER), &back);
```

It is exact where at most two copies meet at a sample and an approximation
where three do. It is not cheap: 2.1 ms per 320×240 frame as written, with no
guard. Guard it as above.

**Workaround: a count chosen at setup.** A fold bound may be an entry's
`n: usize`. That count is a setting of the compiled program, chosen at setup
(how many scales this creature has); the engine does not promise that it may
change every frame. `compile_scene` cannot bind it, so today the route is the
packed compile:

```rust
use pixelflow_graphics::render::scene::{Scene, compile_platform_packed};

// kernel!: pub fn petals_n(n: usize) -> f32 { (0..n).map(|i| ..).fold(..) }
let color = Map::translate(160.0, 120.0).pull(&tint(0x74e39a, petals_n(12), &back));
let program = compile_platform_packed(&color, [W, H]);
let mut block = program.block();
PetalsNArgs { n: 24 }.write_into(&mut block).expect("the block is this program's own");
let scene = Scene::Packed(program.frame_with(&block));
scene.render(&mut frame, 1);
```

Limits of this route, all measured or read from the engine:

- It works only while the count is the program's **only** uniform.
  `write_into` refuses a block whose program declares any other uniform
  (`WrongArguments::Arity`), so it fails as soon as the colour also reads a
  clock.
- It skips the scene planner: no index tables (so the per-copy trig is paid at
  every pixel; 24 copies cost 3.2 ms here), no baked static layers, and the
  first `render` compiles once more.
- If the count never changes after setup, make it a `const` and use
  `compile_scene`.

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
blended-over guard (recipe 2), a run-time fold bound (recipe 4), a static layer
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

This took recipe 4's fold, used as an unguarded full-frame layer, from 0.32 ms
to 0.10 ms per frame.

**Compiles you did not ask for.** `Lattice::compile` followed by the first
`collapse`, and the first `render` of a `compile_platform_packed` program,
each compile once more (the frame is drawn in bands, a different shape).
Draw one warm-up frame before timing, and never time a first frame.
`compile_scene` does this work up front.

**`Outline` coverage is exact and expensive to compile.** A two-curve outline
added 190 ms of compile and its per-frame cost is not removed by a guard. Use
it for shapes that need it (curved silhouettes, icons); use `sdf` circles,
capsules and boxes, or a closed-form distance, for the rest.
