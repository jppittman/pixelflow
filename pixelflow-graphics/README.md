# PixelFlow Graphics

Build a scene from functions of position, then compile it for a frame. The
same [`Rgba`](src/scene3d.rs) type describes a glyph, a signed distance field
(SDF), and a reflective sphere. The renderer packs the final color into the
pixel format of the destination.

## Try it

Run these commands from the workspace root. The first writes a PNG. The
second renders [Chrome Sphere](../pixelflow-runtime/examples/chrome_sphere.rs)
on the CPU and prints the paths to its PPM images. The third opens
[Foldlight](../pixelflow-runtime/examples/foldlight.rs), a playable scene.

```sh
cargo run --release -p pixelflow-graphics --example font_demo -- out.png
cargo run --release -p pixelflow-runtime --example chrome_sphere
cargo run --release -p pixelflow-runtime --example foldlight
```

On macOS, run Foldlight on Metal with
`cargo run --release -p pixelflow-runtime --features metal --example foldlight`.
The CPU JIT targets x86-64 and AArch64.

## Compose a scene

Here is a complete CPU render. The moon's center is the origin of its
local coordinates. One local unit spans one device pixel.

```rust
use pixelflow_core::Kernel;
use pixelflow_graphics::{scene3d::Rgba, sdf::{Point, circle}};

fn moon(x: &Kernel, y: &Kernel, scale: f32, sky: &Rgba) -> Rgba {
    let disk = circle(12.);
    let moon = Point::new(x, y, scale).surface(|p| {
        let halo = p.glow(&disk, 6.).weighted(0.3).over(0xffba68, sky);
        p.hit(&disk).over(0xfff4cf, &halo)
    });
    moon.select(sky)
}

fn main() {
    use pixelflow_graphics::{Frame, Rgba8, render::scene::{Scene, compile_packed_for}};

    let x = Kernel::x().sub(&Kernel::constant(32.));
    let y = Kernel::y().sub(&Kernel::constant(24.));
    let color = moon(&x, &y, 1., &Rgba::rgb(0x251553));
    let program = compile_packed_for::<Rgba8>(&color, [64, 48]);
    let mut frame = Frame::<Rgba8>::new(64, 48);
    Scene::Packed(program.frame()).render(&mut frame, 2);
    assert_ne!(frame.as_slice()[0], frame.as_slice()[24 * 64 + 32]);
}
```

A material returns an `Rgba`. A leaf holds four normalized scalar fields.
A choice holds a mask and two colors. Use the two operations for different
parts of the scene.

- **Blend a fractional edge** with `front.mix(t, &back)`. It computes
  `back * (1 - t) + front * t` for each channel, including alpha. The caller
  supplies coverage in `[0, 1]`. An [SDF hit](src/sdf.rs) supplies that
  coverage to `over`. Material alpha does not control the blend.
- **Choose a whole color** with `front.select(&mask, &back)`. The
  [packer](src/render/packed.rs) applies `ColorCube` to each leaf and
  emits one word-valued conditional per choice. A CPU SIMD batch can skip
  an arm when no lane needs its work.

`Point::surface` collects the bounds of all its distance queries, including
the glow and the half-pixel antialiasing fringe. `moon.select(sky)` uses
that box to skip the material outside it. Paint over the same sky inside
the box so the result agrees at its edges. In a stack of layers, blend
over the layers below, then select the finished colors in painter priority
order. A blend reads each input as four continuous channels. This keeps
independent choices from multiplying their leaf counts. A choice passed
directly to the packer still selects between complete words.

### Lighting a moving silhouette

[Foldlight](../pixelflow-runtime/examples/foldlight/art.rs) paints the cat
and computes visibility from the same shapes. It groups the fur, paws,
head, ears, tail, collar and moving scarf into a union. The following
smaller example shines a light through a ring onto a receiver two units
in front of it.

```rust
use pixelflow_core::{Kernel, Lattice};
use pixelflow_graphics::{lighting::CutoutLight, scene3d::Ray, sdf::circle};

let k = Kernel::constant;
let ring = circle(3.).stroke(1.);
let ray = Ray::towards([k(0.), k(0.), k(-1.)]);
let light = CutoutLight { ray: &ray, spread: 0.1, reach: 4., footprint: 0.25 };
let visibility = light.through(&ring, [Kernel::x(), Kernel::y(), k(2.)]);
assert_eq!(Lattice::eval_at(&visibility.direct, 0., 0.), 1.);
assert_eq!(Lattice::eval_at(&visibility.direct, 3., 0.), 0.);
```

Express the ray and receiver in the shape's local coordinates. The shape
occupies the XY plane at Z = 0. [`CutoutLight::through`](src/lighting.rs)
samples the contour at the ray intersection for direct light. The edge
softens with the light's angular spread and distance to the receiver.
It estimates ambient visibility from distance to the sheet. This is a
contact approximation for thin shapes. `Visibility::occlusion` combines
the two terms into a weight for a tint.

For rounded materials, `Normal::dome` supplies a normal field. Foldlight
adds a directional Lambertian term from the moon to the diffuse environment
evaluated by `DiffuseSh` with nine spherical harmonic coefficients per
channel. Press **L** to toggle lighting and **O** to toggle ambient occlusion.

### Ray tracing

[Chrome Sphere](../pixelflow-runtime/examples/chrome_sphere.rs) starts with
`Ray::through_screen`. `Sphere::hit` and `Plane::hit` solve for the
intersection analytically. Each hit supplies a point, a normal and a mask.
`Hit::select` chooses a whole material or the background. The sphere chooses
between the world seen along a reflected ray and the world along the
original ray. The checker filters its edges with `Hit::footprint`, which
uses symbolic derivatives of the hit position.

### Literals are constant fields

```rust
use pixelflow_compiler::kernel;
use pixelflow_graphics::scene3d::Rgba as Color;

kernel! {
    fn sky() -> Color { 0x251553 }
    pub fn world() -> Color {
        if X < 0.0 { 0xff0000 } else { sky() }
    }
}
```

Here `Color` is a local name for `Rgba`. The terminal's semantic
`render::color::Color` has a different job. Rust's `From<u32>` receives a
numeric value. Values through `0xffffff` mean opaque RGB. Larger values mean
RRGGBBAA, so `0xff000000` is red with zero alpha and `0xff0000ff` is opaque
red. Leading zeroes disappear in Rust integers. Use `Rgba::from_rgba_bytes(0x0000ffff)`
for explicitly opaque blue, or `Rgba::rgb(0x0000ff)`. These logical colors
have the same meaning on every platform.

## Compile once and bind each frame

Use [`SceneLattice`](src/render/scene.rs) for a repeated scene. Compile for
the drawable extent. Keep the uniform handles and bind a new array of
values in the same order each frame. Recompile when the extent changes.

```rust
use pixelflow_core::{Lattice, Uniform};
use pixelflow_graphics::{
    Frame, PlatformPixel,
    render::scene::{SceneLattice, SceneProgram},
    scene3d::Rgba,
};

let gain = Uniform::new(0.);
let color = Rgba::new(gain.kernel(), 0.2, 0.5, 1.);
let lattice = Lattice::frame(64, 48);
let mut program = lattice.compile_scene(&color, [gain]).expect("compile scene");
let mut frame = Frame::<PlatformPixel>::new(64, 48);
for value in [0.25, 0.75] {
    program.bind([value]).render(&mut frame, 2);
}
```

The CPU program produces `Scene::Packed`. For a macOS runtime window with
the `metal` feature, select `lattice.on(pixelflow_core::Metal)` before
`compile_scene`. Submit the resulting `Scene::Metal` through the runtime
so its [surface target](../pixelflow-runtime/src/platform/macos/surface.rs)
can dispatch to a BGRA IOSurface. Calling `Scene::render` on an ordinary
CPU frame with a Metal scene panics.

Both backends use `compile_scene` to find reusable static expressions.
For Foldlight the compiler selects the three [sky](../pixelflow-runtime/examples/foldlight/sky.rs)
channels and bakes them together in a float atlas at pixel centers.
Fractional blends with moving shapes retain channel precision. The level
label stays live. The lower-level CPU `compile_packed_for` path in the
moon example bypasses this static-expression planner.

### Pixel storage

- `Color` and `NamedColor` describe ANSI, indexed and RGB inputs.
  `Color::to_f32_rgba` converts them into channel values.
- `Rgba8` and `Bgra8` specify the byte layout. `Pixel::packed_shifts`
  supplies the permutation for `ColorCube`. Each channel is multiplied
  by 255, clamped to the byte range and truncated before packing.
- `Frame<P>` owns a row-major pixel buffer. `Frame::from_memory` accepts
  an explicit row pitch in pixels. CPU workers write directly to the
  frame and leave row padding untouched.

## Bake a color once and sample it as a kernel

For an explicit cache of finished pixels, bake at the drawable extent.
Keep that table until the sky or extent changes. Its
[`kernel()`](../pixelflow-core/src/lattice/mod.rs) is a nearest-neighbor
sample that carries its own backing data. Use ordinary `select` to choose
one complete pixel at each point.

```rust
use pixelflow_core::{Kernel, Lattice};
use pixelflow_graphics::{
    render::{Pixel, color::PlatformPixel, packed::packed_kernel},
    scene3d::Rgba,
};

let lattice = Lattice::frame(17, 3);
let shifts = PlatformPixel::packed_shifts().expect("packed platform pixels");
let pack = |color: &Rgba| packed_kernel(color, shifts);
let k = Kernel::constant;
let x = Kernel::x();
let sky = Rgba::new(x.mul(&k(0.0625)), Kernel::y().mul(&k(0.5)), k(1.), k(1.));
let baked = lattice.bake(&pack(&sky));

// Reuse this sample in a new expression.
let background = baked.kernel();
let foreground = Rgba::new(k(1.), k(0.), k(0.), k(1.));
let inside = x.lt(&k(5.));
let scene = inside.select(&pack(&foreground), &background);
let pixels = lattice.bake(&scene);
assert_eq!(pixels.width(), 17);
```

[**`packed_kernel`**](src/render/packed.rs) applies `ColorCube` to each
leaf of the color expression. It handles the word operations internally.
The caller gets a `Kernel` and uses the same pixel format for both arms.
Both bakes in this example use integer indices. Use `bake_pixels` to
sample at pixel centers instead.

Packing quantizes each normalized channel to eight bits. A packed sample
denotes one finished pixel. A mask can choose it unchanged, even when
different pixels in a SIMD batch take different arms. For fractional
coverage, lighting or filtered sampling, do the arithmetic on channels
before packing. Applying a scalar bilinear filter to packed words would
mix their storage patterns. When both colors are still expressions, use
[`Rgba::select`](src/scene3d.rs) to keep a single whole-color choice
through packing.

## Menus and HUDs

A [`ui::Surface`](src/ui/mod.rs) gives a premultiplied picture and an
answer at each point. The same local `X` paints the slider's progress and
supplies the argument of `Action::Set`. Bend it into a dial by changing
the caller's coordinates. A mask chooses the entire control and leaves
the background in its own space.

```rust
use pixelflow_compiler::kernel;
use pixelflow_graphics::ui::{Hit, Id, Size, Style, Surface};

kernel! {
    pub fn dial(track: Surface) -> Surface {
        track.at(40. * X.atan2(-Y), X.hypot(Y) - 40.)
    }
    pub fn panel(track: Surface, background: Surface) -> Surface {
        let control = dial(track).at(X - 80., Y - 80.);
        (X < 160.).select(control, background)
    }
}

let volume = Id::new(1);
let track = Style::default().slider(volume, Size::new(188., 16.), 0.4);
let screen = panel(track, Surface::clear());
let picker = screen.pointers(2);
let answers = picker.sample(&[[80., 40.], [200., 40.]]);
assert_eq!(answers, [Hit::Slider(volume, 0.5), Hit::Pass]);
```

The [example](examples/menu.rs) builds three keyboard choices, a HUD and
a volume control. It supplies a key and a pointer, binds the resulting
focus and volume, and writes a frame. Run it from the workspace root.

```sh
cargo run --release -p pixelflow-graphics --example menu -- menu.png
```

For a live window, run the [settings example](../pixelflow-runtime/examples/settings.rs)
with `cargo run --release -p pixelflow-runtime --example settings`.

### Compose in local coordinates

- `row` and `column` place children in equal centered cells. Each seam
  belongs to the following cell. `Surface::choice` fills its cell, including
  any transparent padding. `Surface::button` supplies a smaller explicit
  extent. `fit` centers a logical canvas in a top-left-origin viewport.
- `over` blends premultiplied ink. The first reply other than `Pass` wins.
  Use `decoration` or `meter` for passive HUDs, `shield` for a blocker and
  `disabled` to block a control and retire its key bindings. `modal` keeps
  the picture below the scrim and gives the foreground the entire input scope.
- Use a distinct stable nonzero `Id` per control. Layout folds immediately.
  A flat list keeps shortcuts, focus order and the value fields of sliders.
  Both branches of a spatial choice stay in keyboard order. Use a separate
  scope for a different screen. Reset `State` with `Input::Blur` on a scope change.
- Cache the coverage from `label`. Bind `Button::uniform` to `Button::value`
  for focus, hover and press feedback. A slider's current value and a
  meter's count can also be uniform kernels.

### Browse a shop

A catalog is an ordered slice, the current cursor and a page size. Its
visible listings supply the shortcut order and the materials for the shelf.
This example maps item colors to buttons and keeps the application index
as each button's answer.

```rust
use pixelflow_graphics::{
    colors::Rgba,
    ui::{Browse, Catalog, Choices, Hit, Size, column},
};

let goods = [0x91354b, 0x204836, 0x292c76];
let catalog = Catalog::new(&goods, 0, 5);
let mut choices = Choices::default();
let shelf = column(Size::new(220., 60.), catalog.visible().map(|row| {
    let ink = Rgba::rgb(*row.item);
    choices.choice(row.index, ink).clip(Size::new(216., 54.))
})).center(150., 120.);
let hit = shelf.pointers(1).sample(&[[150., 120.]])[0];
let Hit::Button(id) = hit else { panic!("expected a row") };
assert_eq!(*choices.get(id), catalog.browse(Browse::Next));
```

The application stores that cursor. `Catalog::current` supplies the item to
preview. An explicit confirmation can then apply the game's purchase rules.
Keep the choices with the corresponding picker. Rebuild both if a new page
changes the mapping. A change in price or balance alone can reuse them.
Use `chamfer` for a cut-corner border and select on its distance to share
the same silhouette with the pointer reply.

### Drive an input stream

1. Compile `screen.color()` for the drawable. Cache `screen.pointers(n)`
   for each nonempty batch size. This CPU program collapses the reply at
   the supplied positions in order. It does no color work. Use drawable
   coordinates for both consumers. If a device reports integer pixel indices,
   add `0.5` to each axis to target pixel centers.
2. Supply each `Hit` to `State::step` as `Input::Pointer(pointer, phase, hit)`.
   Buttons activate on release over the original button. A slider sends
   `Action::Set(id, u)` immediately. Apply that value in the application model.
3. When `state.capture(pointer)` returns an ID, sample `screen.captured(id, n)`
   for subsequent moves and release. Group captured contacts by ID and reuse
   the programs. Dragging past a straight track clamps to an endpoint.
   Send `Input::Cancel(pointer)` when the device cancels a contact.
4. For animated placement, update each picker's own `block()` and `bind` it
   from the same model snapshot used for the visible frame. A static pose
   needs no rebinding. For a live texture mask, pass the same table
   snapshots to `frame_with_inputs` and `sample_with_inputs`. Use the
   picker's `requires` to supply just the tables its projection reads.
5. Map keys or a gamepad to `Key::Focus`, `Submit`,
   `Adjust`, `Shortcut` and `Cancel`. The application chooses the nudge size.

## Render the Vesper wardrobe

The [wardrobe example](examples/vesper_wardrobe.rs) composes the starter
and plate outfits from 30 shared or interchangeable vector layers.
[Drawing](examples/vesper_wardrobe/drawing.rs) turns quadratic contours
and gradient stops into coverage and color fields. A motif samples both
through the inverse placement. The head uses a separate 1254-unit drawing
placed at (109, 13) in a 60-unit square. The same [coverage implementation](src/vector/mod.rs)
serves font outlines and the wardrobe.

Run from the workspace root. Choose `starter` or `plate` and hand pose
0 through 3. The result is 560 × 640 pixels in RGBA8 order.

```sh
cargo run --release -p pixelflow-graphics --example vesper_wardrobe -- starter 0 /tmp/elf.rgba
magick -size 560x640 -depth 8 rgba:/tmp/elf.rgba /tmp/elf.png
```

The example renders the bind pose. The [outfit skill](../.agents/skills/vesper-outfits/SKILL.md)
covers painter order and fit checks. Editable concept art and SVGs stay
outside this checkout.

## Text and changing grids

[TrueType outlines](src/vector/loop_blinn.rs) become kernels that compute
signed pixel areas from line and quadratic segments. The host places
the outlines at the requested size before building the field.
`fonts::text` lays out a run with character advances. It sums signed
areas across the run before converting the result to coverage. The
renderer blends ink and paper inside the glyph's support and selects
paper outside. Both can be RGB literals or procedural `Rgba` fields.

```rust
use pixelflow_graphics::{Font, fonts::text};

let bytes = std::fs::read("pixelflow-graphics/assets/DejaVuSansMono-Fallback.ttf")
    .expect("run from the workspace root");
let font = Font::parse(&bytes).expect("parse TrueType font");
let _color = text(&font, "PixelFlow", 32.).paint(0xfff4cf, 0x251553);
```

See [`font_demo`](examples/font_demo.rs) for the full path to a PNG.
Supported fonts use TrueType quadratic outlines, cmap formats 4 or 12,
and horizontal `kern` format 0. Complex script shaping is outside this API.

For repeated glyphs, `lattice.bake_pixels(&glyph.kernel())` samples at pixel
centers. Keep coverage independent of ink and paper to reuse it across
palette changes. [`GlyphAtlas`](src/fonts/atlas.rs) assigns each glyph a tile
of one floating-point coverage table on first use, with a one-texel apron per
tile for bilinear sampling. The first frame that draws a tile computes it. Call
`warm` to compute tiles before the first frame. Build a separate atlas per
font, size, and display density.

### Cell grids

A `CellGridView` specializes on frame, grid and atlas extents. Resolve new
glyphs before submitting the shape since allocation can grow the atlas.
Scale, cell size, density and tile size specialize the view too. The field
derives reciprocals and texel offsets from literals. For animated metrics,
`CellGridPackedManifold::params` keeps those inputs as uniforms. Use `GridCell::write_row` for changed rows
and bind the cell snapshot and `GlyphAtlas::table` for each submitted frame.
The caller tracks dirty content. `matches` covers geometry, metrics and
border only.

On CPU, the pixel lattice can infer tile sizes from floor expressions
over pixel centers. For example, a grid with 10×16 pixel cells can load the cell attributes
once per cell and still sample glyph coverage per pixel. The compiler checks
every center along each factored axis and requires complete tiles and a lower
estimated cost. The renderer asks the compiled program how many rows to claim.
Applications bind the same inputs each frame regardless of the chosen schedule.
Partial bands and arbitrary sampling coordinates use the ordinary row kernel.

Metal packed planes and BGRA surfaces use the same partition proofs.
For eligible Y partitions the compiler can assign four pixels in a column
to one Metal thread. The backend derives tile indices from the thread's
position. No additional uniforms or application scheduling are needed.
Integer-indexed scalar planes retain their original dispatch.

The [`static_fields` pipeline example](../pixelflow-pipeline/examples/static_fields.rs) probes the materialization planner
separately. It prices distinct expression nodes, so several invocations of
one fold body can look cheaper than their combined execution. It cannot
infer glyph identity or atlas reuse across different text runs.

## Validation

[Rendering tests](tests/rendering_contract.rs) cover scene output.
[Color tests](tests/field_literals.rs) exercise both byte orders.
[Glyph tests](tests/glyph_exact_area.rs) compare coverage against an
independent area calculation.

```sh
cargo test -p pixelflow-graphics
cargo test --release -p pixelflow-runtime --example foldlight
cargo bench -p pixelflow-graphics --bench font_rendering
cargo bench -p pixelflow-graphics --bench frame_bake
```

On a Mac with a Metal device, compare the rendered surfaces and measure
both backends with the [Foldlight benchmark](../pixelflow-runtime/examples/foldlight/bench.rs).

```sh
cargo test --release -p pixelflow-runtime --features metal --example foldlight metal_surface_matches_cpu
cargo test --release -p pixelflow-runtime --features metal --example foldlight foldlight_backend_bench -- --ignored --nocapture
```

## License

[Apache License 2.0](../LICENSE.md)
