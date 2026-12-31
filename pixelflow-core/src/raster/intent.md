# pixelflow-core/src/raster

**Is.** [Core’s](../../intent.md) division of a pitched plane into bands, and the
drawing of a manifold over the plane or over any one band.

## Owns
- [Bands](mod.rs) divides a plane's words into ranges that share none and cover
  every sample. Bands of whole rows keep padding out of the sample domain. A
  long single row, or a shallow dense plane, divides into spans instead.
- [Raster](mod.rs) pairs a program with its plane. It recovers absolute indices
  at partial rows and wraps periodic demands at the seam. Each region write is
  inside a [FastMathGuard](../fastmath.rs) of its own.
- `PRODUCT_RATES` prices tabulation for the target, [native](native.rs) or
  [WASI](wasi.rs).

## Never
- Do not start a thread or wait for one. A bake or a collapse computes on the
  thread that calls it. The [renderer](../../../pixelflow-graphics/src/render/renderer/intent.md)
  gives different bands to different workers.
- Do not choose a colour format or compile a shader here. The
  [graphics scene](../../../pixelflow-graphics/src/render/scene.rs) checks packing.
  The [lattice program](../lattice/intent.md) owns each region’s compiled loop.

## Contract
- `Raster::bands` is how this program would divide its plane. `Bands::of_rows`
  is for a plane that something other than a `Manifold` draws.
- `Raster::pixels` takes a mutable slice, so two bands drawn at once need two
  disjoint slices. It samples packed `u32` output at pixel centres and writes
  logical columns only. Dense `f32` output from the
  [CPU adapter](../lattice/backend/cpu.rs) uses indices.

## Enforced by
[Tests](tests.rs) cover exactly-once rows, padding, partial spans, periodic
wrap, and threads that draw different bands of one plane while its producers
are being published.

## Behind
As of December 2026 the choice of dense spans uses a fixed multiple of
`Manifold::SPAN_WORDS`.

## Decided in
[Evaluation](../../../docs/DENOTATION.md#5-the-lattice-and-evaluation) ·
[One run queue](../../../docs/runtime/2026-12-24-one-run-queue.md) ·
[Module map](../../../docs/MODULES.md)
