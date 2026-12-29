# Host Composition, Lattices, Graphics, UI & Audio

Once your equations live cleanly in `kernel!`, host Rust only composes domains,
compiles once at an extent, binds per-frame arguments, and collapses.

## 1. Scalar & Record Evaluation (`pixelflow-core`)

Three objects and one verb:

```text
Kernel ──Lattice::compile / Manifold::compile──▶ Manifold ──Lattice::collapse──▶ DiscreteManifold
```

### Quick Reference

| Call | Sampling Coordinates | Returns |
|---|---|---|
| `Lattice::frame(w, h).bake(&k)` | Integer indices `(0..w, 0..h)` | `DiscreteManifold` |
| `Lattice::frame(w, h).bake_pixels(&k)` | Pixel centers `(i + 0.5, j + 0.5)` | `DiscreteManifold` |
| `Lattice::index(n).bake(&k)` | Single row `(0..n, Y = 0)` | `DiscreteManifold` |
| `Lattice::scanline(&k, w, y)` | Single row at integer `y` | `DiscreteManifold` |
| `Lattice::eval_at(&k, x, y)` | Single point at arbitrary real `(x, y)` | `f32` |
| `lattice.compile_scene(&rgba, [..])` + `bind` + `render` (and the packed compiles) | Pixel centers `(i + 0.5, j + 0.5)` | pixels in a `Frame` |

`Lattice::frame(w, h)` takes `usize`; `Lattice::new([w, h])` and `Frame::new(w, h)` take `u32`.

### Compile Once, Rebind Every Frame (Zero Allocations)

```rust
use pixelflow_core::Lattice;

let grid = Lattice::frame(64, 64);
let program = grid.compile(&band(0.0));
let mut block = program.block();

for center in [10.0, 24.0, 48.0] {
    BandArgs { center }.write_into(&mut block)?;
    let frame = grid.collapse(&program.with_uniforms(&block));
    // ...
}
```

- `UniformBlock` is tied to its compiled program; passing a foreign block panics.
- Recompile only when the lattice **extent** changes (extent is part of the
  compile key; uniform values are never in the key).
- The first `collapse` after `Lattice::compile` compiles once more (the frame
  is drawn in bands, which are another shape), as does the first `render` of a
  `compile_platform_packed` program. It is paid once; draw a warm-up frame and
  do not time the first one.
- This block route is the **scalar** path. A colour scene binds by `Uniform`
  handle (`compile_scene(&scene, [u])`, `bind([v])`, below), and
  `<Entry>Args` does not reach it.
- For a host uniform with no sensible default, mint `Uniform::open(&PARAMETER)`
  with a `static` naming it and its `range`, if it has one: a program refuses to run until it is bound.
- For ad-hoc host uniforms outside an `Args` entry, mint `let u = Uniform::new(default);`,
  embed `u.kernel()`, and update with `block.set(u, val)?`.

### Discrete Kernels (Tabulated Data & Changing Tables)

There are no arrays or raw memory reads in the language — a table is a
**discrete kernel** (`L -> Real`):

- **Immutable table:**
  - From baking: `let table: DiscreteManifold = grid.bake(&field);`
  - From host data: `let table = DiscreteManifold::new(vec_f32, w, h);`
  - Sample nearest-neighbor: `table.kernel().at(u, v)`
  - Sample bilinear (4-tap continuous): `table.bilinear().kernel().at(u, v)`
- **Changing table per frame (`DiscreteParam`):**
  ```rust
  use std::sync::Arc;
  use pixelflow_core::{DiscreteParam, Lattice};

  let grid = Lattice::index(n);
  let input = DiscreteParam::new(grid.extent);
  let field = my_entry().at(input.nearest(), 0.0); // or input.bilinear()
  let program = grid.compile(&field);

  let snap = input.snapshot(Arc::new(values));
  let result = grid.collapse(&program.with_inputs(&[snap]));
  ```
  - Never apply bilinear interpolation to packed `u32` words, masks, or IDs.

### Product Records (`RecordKernel<R>`)

```rust
let track = slider().at(u, v);

// Project before compile: dead fields (and their inputs) vanish.
let volumes = grid.bake(&track.project(Contact::VOLUME));

// Or compile & collapse the whole record with one snapshot (CPU).
let program = grid.compile(&track);
let table = grid.collapse(&program);
let dists = table.project(Contact::DISTANCE); // zero-copy shared plane
let vols  = table.project(Contact::VOLUME);
let reused = table.kernel();                  // reapply whole record as discrete kernel
```

---

## 2. 2-D / 3-D Graphics & Scene Composition (`pixelflow-graphics`)

### The Two Color Operations — Never Confuse Them

1. **Fractional antialiasing / coverage edges → `mix` / `tint` / `hit.over`:**
   - `front.mix(t, &back)` linearly interpolates all four continuous channels
     `back * (1 - t) + front * t`.
   - `tint(color, cov, &back)` clamps `cov` to `[0, 1]` and mixes.
   - `sdf::paint(color, &distance, &back)` computes `(0.5 - distance).clamp(0, 1)`
     for 1-pixel AA and tints.
   - `front.over(&back)` composites premultiplied alpha.
   - Blending in continuous channels prevents leaf explosion when stacking
     independent layers.
2. **Whole-material / coarse spatial dispatch → `Rgba::select` / `if`:**
   - `front.select(&mask, &back)` (or `if mask { front } else { back }` in
     `kernel!`) keeps a single choice tree through packing (`ColorCube`).
   - Packing emits **one** word-level conditional so CPU SIMD batches skip the
     entire shaded material outside the mask.
   - The whole-colour choice survives only while it is the outermost
     operation. A `mix`, `tint`, `paint` or `over` applied to a selected
     colour reads its channels, and each becomes its own select on the same
     mask. The arms stay guarded and the pixels are the same, but it measured
     up to 1.7× slower (recipe 2). This is a current engine limitation;
     until it is lifted, blend inside and select last.

### Conservative Bounding Guards with `sdf::Point::surface`

```rust
use pixelflow_graphics::{scene3d::Rgba, sdf::{Point, circle}};

fn moon(x: &Kernel, y: &Kernel, scale: f32, sky: &Rgba) -> Rgba {
    let disk = circle(12.0);
    let moon = Point::new(x, y, scale).surface(|p| {
        let halo = p.glow(&disk, 6.0).weighted(0.3).over(0xffba68, sky);
        p.hit(&disk).over(0xfff4cf, &halo)
    });
    moon.select(sky) // skips halo + disk math outside the combined AA + glow box
}
```

- Always paint over the **same** `sky`/`background` inside the surface box so
  pixels match seamlessly across the guard boundary.
- The box comes only from the `sdf` shapes passed to `p.hit` / `p.glow`. An
  `Outline` coverage or a `kernel!` distance painted inside the closure adds
  nothing to it and is clipped at the box edge without an error. Guard those
  with your own mask ([recipes.md](./recipes.md) recipe 2).
- When stacking multiple shapes, blend over the layers below inside the local
  surface, then `.select` finished colors in painter order.

### Compiling & Rendering Repeated Scenes

```rust
use pixelflow_core::{Lattice, Uniform};
use pixelflow_graphics::{
    Frame, PlatformPixel,
    render::scene::{SceneLattice, SceneProgram},
    scene3d::Rgba,
};

let gain = Uniform::new(0.0);
let scene = Rgba::new(gain.kernel(), 0.2, 0.5, 1.0);
let lattice = Lattice::frame(w, h);
let mut program = lattice.compile_scene(&scene, [gain])?;

let mut frame = Frame::<PlatformPixel>::new(w as u32, h as u32);
program.bind([0.75]).render(&mut frame, num_threads);
```

- `lattice` here is `Lattice::frame(w, h)` with `w, h: usize`; `Frame::new`
  takes `u32`.
- **Every per-frame value is a `Uniform` named in that list**, in bind order.
  To use one inside `kernel!`, pass `gain.kernel()` to an entry parameter
  ([recipes.md](./recipes.md) recipe 1). A uniform in the scene that is not
  listed keeps its default forever, with no error.
- **Use `compile_scene` for anything drawn more than once.** It plans static
  layers and index tables and compiles the band shapes up front.
  The packed compiles skip that planning: `render::scene::compile_platform_packed`
  packs for the platform's pixel format, and `compile_packed_for::<P>` for
  another one (`Rgba8` for an image file, say). Reach for them only for a
  non-platform format, or as the workaround for a fold count set at setup
  (recipe 4).
- `compile_scene` **may** bake uniform-independent work (skies, static
  scenery) into a float atlas. It is a priced decision: cheap layers are left
  live, a scene with an empty parameter list is priced as drawn once and bakes
  nothing, and nothing public reports the choice. Bake an expensive static
  layer yourself: `lattice.bake_pixels(&layer).kernel()`.
- Byte order lives strictly in `Pixel::packed_shifts` (`Rgba8`, `Bgra8`,
  `PlatformPixel`); never hardcode channel bit shifts in scene code.
- **Backends:**
  - Default `Lattice::frame(w, h)` → CPU JIT (`Scene::Packed`).
  - macOS with `metal` feature: `lattice.on(pixelflow_core::Metal).compile_scene(...)`
    → `Scene::Metal` (submit through `pixelflow-runtime` to an IOSurface; do not
    call CPU `Scene::render` on `Scene::Metal`).
  - Web: same scene compiles via `Lattice<Cpu>` (WASI SIMD128) or
    `Lattice<WebGpu>` (WGSL) through `pixelflow-runtime`.

### Rigid 2-D Frames (`pixelflow_graphics::space::Space`) & `KernelFn`

- Use `Space::root` / `Space::joint` for hierarchical character/sprite rigs:
  forward joint positions stay uniform (hoisted once per frame), and only
  `Space::inverse()` depends on pixel coordinates.
- Use `KernelFn<N, F>` when composing host-side N-ary coordinate warps or
  multi-channel mappings before binding to `[Kernel::x(), Kernel::y()]`.

---

## 3. Interactive UI Surfaces (`pixelflow_graphics::ui::Surface`)

A `Surface` pairs a premultiplied `Rgba` picture with a `RecordKernel<Reply>`.
Compose it directly in `kernel!` so paint and hit-testing can **never** drift
apart:

```rust
use pixelflow_compiler::kernel;
use pixelflow_graphics::ui::Surface;

kernel! {
    pub fn dial(track: Surface) -> Surface {
        track.at(40.0 * X.atan2(-Y), X.hypot(Y) - 40.0)
    }

    pub fn panel(track: Surface, bg: Surface) -> Surface {
        let control = dial(track).at(X - 80.0, Y - 80.0);
        if X < 160.0 { control } else { bg }
    }
}
```

- Compile `screen.color()` for the visible frame (drops reply work).
- Compile `screen.pointers(n)` for pointer picking (CPU collapse at contact
  positions; drops all color work!).
- For active drags, sample `screen.captured(id, n)` so dragging past a slider's
  visual clip still tracks local coordinates cleanly.
- Use `ui::row`, `ui::column`, `ui::chamfer`, `ui::fit`, `ui::Button` (uniform
  hover/focus/press feedback without rebuilding the menu), and `ui::Catalog`.

---

## 4. Audio Synthesis (`pixelflow_runtime::audio::AudioScene`)

Audio uses the **exact same `kernel!` language**. Write a sound with `X` = seconds
since it began and `Y = 0.0` (or `Y` = local normalized phase/noise passed via `.at`):

```rust
use pixelflow_compiler::kernel;

kernel! {
    pub fn takeoff(seconds: f32) -> f32 {
        let u = X / seconds;
        let attack = (u * 32.0).min(1.0);
        let tail = 1.0 - u;
        let lift = (u * (185.0 + u * (460.0 - 155.0 * u))).sin();
        attack * tail * tail * 0.32 * lift
    }
}
```

- **Time** comes from a `Start`, set by the application with `play()` and
  `stop()`. `Start::whole()` is for sounds that end, `Start::in_phase()` for
  loops. X counts samples within one pull, so never read it directly.
- **Finite cues:** `let t = hop.time().seconds();` then
  `hop.time().started().and(&t.lt(&0.16.into())).select(field.at(&t, 0.), 0.)`.
- **Looping music:** `music.time().started().select(tune.at(music.time() % 16., 0.), 0.)`.
  `%` reduces exact whole seconds first, so phase stays precise forever and
  `sin`/`cos` stay inside `TRIG_DOMAIN`.
- **Mixing and ducking** are arithmetic: `theme.mul(&gain).add(&jump)`. Then
  `AudioScene::new(mix, [&music, &hop])` names every start the kernel reads.
- **Note sequences:** Build balanced binary trees of `X < seam` selections
  rather than linear `else if` chains so every sample traverses `O(log N)`
  guards instead of `O(N)`.
- **Offline testing:** `AudioScene::prepare(rate)` + `AudioTarget::render(heard, &mut buf)`
  works headless without opening an audio device or enabling the `audio` feature.
