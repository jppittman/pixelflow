# pixelflow-core

**Is.** The evaluation boundary where a finite domain demands a field and the result
can itself be read as a field.

## Owns
- The [lattice](../pixelflow/src/lattice/intent.md), shape-specialized manifolds, arguments,
  immutable tables and the meaning of a sample at an index.
- [Target placement](../pixelflow/src/lattice/backend/intent.md) at the point of demand.
  The same kernel can be prepared for different targets and extents.
- The [raster team](../pixelflow/src/raster/intent.md) that partitions CPU output and joins
  all writers before a caller can read it.
- Library combinators for [explicit finite quadrature](src/quadrature.rs) and
  [spherical harmonics](src/harmonics.rs). A caller supplies the integration rule.

## Never
- A new language operation belongs in [IR](../pixelflow/intent.md).
  [Codegen](../pixelflow/src/codegen/intent.md) owns instruction selection,
  vector width, register allocation, shader generation and device programs.
- Pixel formats and composition belong to [graphics](../pixelflow-graphics/intent.md).
  Device clocks, windows and presentation belong to [runtime](../pixelflow-runtime/intent.md).
- Do not add a second interpreter or per-vector evaluation API. A point uses
  a compiled one-point demand. A coordinate change is a kernel application.

## Contract
[Crate exports](src/lib.rs) and [lattice exports](../pixelflow/src/lattice/native_exports.rs)
connect four steps.

- Build a `Kernel` with `Uniform`, `Bits`, `Int`, `Cost`, `BitMatrix` and `Monoid` re-exported from IR.
  `__macro` supports generated code. Applications use the public vocabulary.
- `Lattice::frame`, `index` or `index2` set the shape. `on` chooses a backend.
- `compile` prepares a program. CPU `Manifold` accepts `UniformBlock` and
  `DiscreteArgument` bindings. `RecordManifold` binds multiple named projections.
- `collapse` fills a table or borrowed region. `bake` uses default bindings.
  `DiscreteManifold::kernel` and `BilinearSampler` expose read-back operations.

## Enforced by
- [Lattice laws](../pixelflow/src/lattice/tests.rs) check `index(collapse(f)) = f`, shape,
  default bindings, rebinding and rejection of absent inputs.
- Reference composition and bake
  compare kernel results. [Allocation tests](tests/bind_allocates_nothing.rs)
  measure the hot binding and collapse paths separately from compilation.

## Behind
- As of 2026-12-22 [cell grids](../pixelflow/src/lattice/cell_grid.rs) still carry geometry
  and background colour in core. [Language decision D13](../docs/language/2026-09-25-the-language-is-kernel.md)
  assigns that vocabulary to a consumer.
- The crate declares `no_std`, while [manifold storage](../pixelflow/src/lattice/manifold.rs)
  and [raster synchronization](../pixelflow/src/raster/mod.rs) explicitly use `std`.
  The public extent remains two `u32` values.

## Decided in
[Evaluation](../docs/DENOTATION.md#5-the-lattice-and-evaluation) ·
[Discrete kernels](../docs/DENOTATION.md#6-discrete-kernels) ·
[What gets reused](../docs/MASTER_PLAN.md#what-gets-reused) ·
[Module map](../docs/MODULES.md)
