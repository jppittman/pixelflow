# PixelFlow Graphics

`pixelflow-graphics` turns PixelFlow programs into pixels. It contains color and pixel types,
TTF outline compilation, glyph and text caching, the packed frame program, and analytic 3-D
scene constructors.

Everything here is one representation: `Kernel` values, compiled at a frame's shape and
collapsed one call per stripe. **Colour is four channel kernels and a byte order** — red,
green, blue, alpha in `[0, 1]`, and the pack that turns them into a `u32` pixel is *inside*
the compiled kernel (`×255`, clamp, truncate, shift, or, all of it IR). The byte order comes
from the frame's own pixel format (`Pixel::packed_shifts`), so the format a kernel packs for
is the format the frame stores, by construction.

Consumers should not manipulate `ExprArena` directly.

## Text and changing grids

Use `text(&font, message, size).paint(ink, paper)` for a continuous scene.
Both materials can be literal RGB colours or procedural `Rgba` fields.
The run integrates signed area, blends fractional coverage inside its support
and selects paper outside. Pack once at the frame boundary. See
[`font_demo`](examples/font_demo.rs).

For repeated glyphs, `lattice.bake_pixels(&glyph.kernel())` samples at pixel
centres. Keep coverage independent of ink and paper so the same tile works
across palette changes. Plain `bake` samples integer indices.

A `CellGridView` specializes on frame, grid and atlas extents. Resolve new
glyphs before submitting the shape since allocation can grow the atlas.
Scale, cell size, density and tile size specialize the view too. The field
derives reciprocals and texel offsets from literals. For animated metrics,
`CellGridPackedManifold::params` keeps those inputs as uniforms. Use `GridCell::write_row` for changed rows
and bind the cell and atlas snapshots for each submitted frame.
The caller tracks dirty content. `matches` covers geometry, metrics and
border only.

The `static_fields` pipeline example probes the materialization planner
separately. It prices distinct expression nodes, so several invocations of
one fold body can look cheaper than their combined execution. It cannot
infer glyph identity or atlas reuse across different text runs.


## Compose a scene

A material is a function returning [`scene3d::Rgba`](src/scene3d.rs).
A leaf holds four normalized scalar fields. A choice holds a mask and two
colors. The same tree represents a ray-traced world and an SDF sprite.

- `front.select(&mask, &back)` picks one whole color. The renderer applies
  `ColorCube` to each leaf and emits one word-valued `If` per choice.
- `front.mix(t, &back)` interpolates all four channels by
  `back * (1 - t) + front * t`. Use coverage in [0, 1]. Material alpha is
  another interpolated channel. This operation does not implement Porter-Duff
  source-over. Existing choices survive the interpolation.
- A [ray hit](src/scene3d.rs) supplies a point, a normal and a hit mask.
  The checker uses the differentiated footprint to filter its own edges.
  An [SDF hit](src/sdf.rs) supplies distance and fractional coverage in a
  local space with a known number of pixels per distance unit.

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
```

The surface groups queries in one local space. Its mask encloses their
combined support, including glow and the half-pixel fringe. Inside the box
the material still computes coverage. Outside the box the fallback must
give the same result. A group can skip expensive lighting across an entire
SIMD batch when no lane needs it.

[Foldlight](../pixelflow-runtime/examples/foldlight/art.rs) builds terrain over
the sky, a flight guide over the terrain, then the cat. Each material uses
the previous surface's continuous color for partial coverage. Write
`cat.select(&guide.select(&terrain.select(&sky)))` in painter priority order.
The CPU compiler detects shading shared across that outer split and derives a
single guard from the union of the three masks. A batch of sky pixels can
skip the shared terrain work. The HUD mixes over the resulting
tree once in the source. Keep choices at useful boundaries since mixing two
independent choice trees can multiply their leaf counts.

The [sunset](../pixelflow-runtime/examples/foldlight/sky.rs) follows the
[psychedelic shader](src/render/psychedelic.rs). A scalar function supplies
each channel with shared coordinates and different palette values. Foldlight
supplies ordinary fields. The scene compiler automatically selects the static
RGB expressions and bakes them into one float atlas per compiled scene.
The scene samples pixel centers, so the bake evaluates each channel at
`(X + 0.5, Y + 0.5)` on the integer lattice. This preserves fractional
blending with moving geometry. The level label stays live.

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

## Bake a color once and sample it as a kernel

For a static sky and a changing foreground, bake the sky at the drawable
extent. Keep that table until the sky or extent changes. Its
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
There is no channel atlas, manual byte permutation, or unpacking step.
The last bake above evaluates the example offscreen.

Packing quantizes each normalized channel to eight bits. A packed sample
denotes one finished pixel. A mask can choose it unchanged, even when
different pixels in a SIMD batch take different arms. For fractional
coverage, lighting or filtered sampling, do the arithmetic on channels
before packing. Applying a scalar bilinear filter to packed words would
mix their storage patterns. When both colors are still expressions, use
[`Rgba::select`](src/scene3d.rs) to keep a single whole-color choice
through packing.

## Pipeline

```text
   four channel kernels in [0, 1]        Frame<P>
            │                               ▲
            │  compile_packed_for::<P>      │
            ▼                               │
     PackedManifold  ──bind(buffers)──▶  PackedFrame
                                            │
                             Scene::render: one collapse call per stripe
```

The principal modules are:

| Module | Role |
|---|---|
| `fonts` | TTF parsing, glyph coverage kernels, text layout, and baked glyph caches |
| `render` | Semantic colors, pixel formats, frames, the packed program, and the render actor |
| `scene3d` | Ray/surface/material constructors: a 3-D scene as four channel kernels |

## Fonts: TTF outlines as kernels

`Font::parse` reads the supported TrueType tables. A glyph is compiled directly into one
coverage `Kernel`: line and quadratic-curve crossing terms are combined under the non-zero
winding rule, bounded, scaled, and translated in the arena.

```rust
use pixelflow_graphics::Font;

let font = Font::parse(font_bytes).expect("invalid or unsupported TTF");
let glyph = font
    .glyph_kernel_scaled('A', 32.0)
    .expect("font has no glyph for A");
```

Coverage antialiasing is intrinsic to these kernels. Curve leaves construct a
gradient-normalized ramp using `DX`/`DY`; those become `Dwrt` expressions and are resolved
when the kernel compiles. Coordinate warps therefore carry the ramp width into screen space
without a separate antialiasing wrapper or jet-valued JIT ABI.

### Glyph cache

Analytically evaluating every outline at every sample is unnecessary after a glyph is stable.
`GlyphCache` quantizes the size and display-density keys, bakes the fused kernel once, and
stores `f32` coverage. Read-back is bilinear so fractional placement interpolates cached
coverage.

```rust
use pixelflow_graphics::{Font, GlyphCache};

let font = Font::parse(font_bytes).expect("invalid or unsupported TTF");
let mut cache = GlyphCache::new();
cache.warm_ascii(&font, 16.0, 2.0);

let glyph = cache
    .get(&font, 'A', 16.0, 2.0)
    .expect("font has no glyph for A");
```

`fonts::text` lays a string out as one analytical `Kernel`. `CachedText` instead composes
cached glyph samplers with advances and kerning. Both represent coverage in `[0, 1]`; mapping
coverage to foreground/background color is a separate operation.

Supported outline coverage currently targets TrueType quadratic glyphs, cmap formats 4 and
12, and horizontal `kern` format 0. This is not a general shaping engine.

## Colors and frames

The render module separates semantic color from platform pixel layout:

- `Color` and `NamedColor` represent ANSI, indexed, and RGB choices. They are **data**, not
  manifolds; `Color::to_f32_rgba` is the bridge into the four channels.
- `Rgba8` and `Bgra8` define framebuffer byte layout, and `Pixel::packed_shifts` is the
  single statement of it.
- `Frame<P>` owns a row-major pixel buffer.

A scene is four channel kernels compiled at the frame's shape with the pack inside, rendered
one collapse call per stripe with work stealing:

```rust
use pixelflow_graphics::render::scene::{compile_packed_for, Scene};
use pixelflow_graphics::render::{Frame, Rgba8};

let mut frame = Frame::<Rgba8>::new(800, 600);
let scene = Scene::Packed(compile_packed_for::<Rgba8>(&color, [800, 600]).bind(&[]));
scene.render(&mut frame, 4);
```

The exact SIMD width and platform pixel alias are backend details. Consumers should use the
pixel types rather than assume a byte order or lane count.

## Ray tracing: a scene is four channel kernels

`scene3d` builds a 3-D scene as `Kernel` values of the screen coordinate, in
three stages:

1. `Ray::through_screen` turns the pixel coordinate into a unit direction. The
   observer is fixed at the origin, so a ray *is* a direction and a reflected
   ray is another direction from the same origin.
2. `Sphere::hit` / `Plane::hit` solve for `t` in closed form — a quadratic and
   a division; there is no march — and return the hit point, the outward
   normal, and the mask saying whether the ray met the surface at all.
3. A material (`checker`, `sky`, `Rgba::opaque_gray`) is four channel kernels
   in `[0, 1]`; `Hit::select` chooses material or background per channel, and
   nesting those selects is occlusion.

Antialiasing is `Kernel::dx()`/`dy()`: `Hit::footprint` is the screen-space
size of a pixel on the surface, differentiated symbolically through the screen
mapping, the intersection and the reflection. There is no jet domain and no
curvature heuristic.

The four channels are compiled together (`render::scene::compile_packed_for`),
so the geometry they share is emitted once — the "mullet" saving the jet tier
got from carrying colour as an opaque `Discrete` is now the compiler's, and is
pinned by `render::packed::tests::four_channels_share_one_geometry`.

## Materialization boundaries

PixelFlow distinguishes composition from storage:

- Compose analytical font work as `Kernel` values, then bake at a glyph or text-cache boundary.
- Read cached glyphs and images back into the language as gathers over their bound buffers.
- Compile the four channel kernels at the frame's shape and collapse them into a `Frame<P>`
  at the application boundary.

Intermediate storage is allowed when it is the requested representation—a glyph cache or a
framebuffer—not hidden as an accidental compiler fallback.

## Status and validation

Font kernel goldens compare JIT execution with the interpreter on the same arena. Additional
tests cover antialiasing behavior, curve parsing, cache coordinates, color conversion, and
rendering. Performance claims are intentionally omitted from this README; run the benchmark
targets on the hardware and revision being evaluated.

```bash
cargo test -p pixelflow-graphics
cargo bench -p pixelflow-graphics
cargo bench -p pixelflow-graphics --bench font_rendering
cargo bench -p pixelflow-graphics --bench frame_bake
```

The retirement of the per-batch tier this crate used to render through is recorded in
[`2026-09-06-kernel-with-a-lattice.md`](../docs/archive/plans/2026-09-06-kernel-with-a-lattice.md);
the earlier language unification is
[`2026-07-20-kernel-unification.md`](../docs/language/2026-07-20-kernel-unification.md).

## License

[Apache License 2.0](../LICENSE.md)
