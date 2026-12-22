# pixelflow-svg

**Is.** `include_svg!`: an SVG document as a PixelFlow kernel whose compile
was done at build time. The expansion is a `pixelflow_graphics::svg::Svg`, the
document's premultiplied painting with one named kernel per channel, placed
in a scene like any field. The build adds only the compile: each channel's
plane producer, emitted for every ISA tier at every tile shape a scene cache
fills, linked into the binary's text. On first use that code becomes the
compile of those kernels in the one JIT compile cache (`aot::link`). There is
one way to turn a kernel into bytes, and the bytes are read only by the CPU.

## Owns
- The macro: reading the document (relative to `CARGO_MANIFEST_DIR`, tracked
  by `include_bytes!`), parsing it with `Drawing::parse`, compiling each
  producer with `pixelflow_codegen::aot::compile`, and emitting the frozen
  layers and linked producers as `static` data, every number bit for bit.

## Never
- No raster. Nothing is sampled at build time; the output is a program.
- No second way to run a kernel: no manifold type, table directory or
  collapse path of its own. Linked code enters the compile cache under its
  kernel's key and is run by whatever compiles that kernel.
- No tier chosen at build time: every tier is emitted, the target's seam
  (`__static_tiers!`) links the ones its architecture runs, and
  `isa::detect` picks at startup.

## Contract
`include_svg!("path", scale = f32, fit = u32, group = "id", library = "path")` expands
to an expression of type `Svg`, usable as a `static` initializer; every
argument after the path is optional. `Svg::place(x, y)` reads it in user
units (the root `viewBox`'s), `Svg::at(u, v)` in its pixels. An unsupported
SVG feature, a missing group, or a `<use>` of a document other than the
library is a compile error naming it. On WebAssembly no tier is linked
(`aot::LinkedTier` is uninhabited there) and the producers compile at load.

## Enforced by
- `tests/include_svg.rs`: linked code is byte-for-byte this process's
  compile of the same producer, with the same key digest; the frozen layers
  are the parsed document; a placed square through the scene cache is the
  exact render; a moving badge stays close to exact.
- `aot::link` panics when the linked digest is not the kernel's, or when the
  binary carries no code for the running tier.

## Behind
- A consumer must build proc macros optimized (`build-override`
  `opt-level = 3`); nothing detects one that does not, and its builds are
  merely slow.
- Only the producers are linked. The scene's own frame program and the
  planner's decision are still compiled at startup (~0.3 s for a 137×114
  drawing).
- Linux `.text` placement and the x86 tiers are untested on CI hardware
  beyond what the workspace jobs run.

## Decided in
`docs/language/2026-09-09-composition-is-linking.md` (O1: a reference is an
optimization unit), `docs/codegen/2026-09-22-the-isa-is-decided-at-startup.md`.
