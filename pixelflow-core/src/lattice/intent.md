# pixelflow-core/src/lattice

**Is.** [Core’s](../../intent.md) finite domain, compiled demand and resulting function
on that domain, with `index(collapse(f)) = f` at each valid index.

## Owns
- [`Lattice<B>`](mod.rs) carries counts `[X, Y]` and a [backend](backend/intent.md).
  A unit extent fixes an axis. X runs fastest. [`IndexRange`](union.rs) restricts
  the absolute indices. Changing a coordinate frame belongs in `Kernel::at`.
- [`Manifold`](manifold.rs) holds a compiled program and the shapes it can run.
  `compile_regions` prepares known shapes. A new band may compile on first use.
  [Uniforms](uniform.rs) and table declarations identify inputs across rebinding.
- [Materialization](materialize.rs) selects producer grids and guarded reuse.
  `Plan::with_search` and `Plan::repeated_with_search` carry the same
  [model](../../../pixelflow-search/src/egraph/decision.rs) into estimates and the resident index.
  [PlaneCache](manifold/cache.rs) supplies producers as discrete inputs.
  [Product schedules](quotient.rs) run ordered mixed-radix stages over one
  immutable input snapshot. [Indexed actions](quotient/action.rs) use the
  period and monoid supplied by the caller. [Backend prices](../../../pixelflow-search/src/egraph/quotient/pricing.rs)
  govern discovery and compare the resulting direct, partition and periodic options.
- [Records](record.rs) project scalar kernels. [RecordManifold](manifold/record.rs)
  shares comparison units across projections and binds one snapshot to each.
  `requires` reports the tables still needed after compilation.
- [Word tables](words.rs) are inputs whose samples are words. `WordParam` reads them as `Bits`
  through `at` and `lookup`. `capture` fixes the table. `WordValues` rebinds it per call
  without a recompile. The [byte table example](../../examples/byte_tables.rs) shows both.

- [Shared planes](manifold/cache/resident.rs) are weakly indexed. A digest narrows the candidates.
  [Prices](../../../pixelflow-search/src/runtime/tiles/cache_cost.rs) can decline a comparison. A hit still
  needs the same source, grid, compiled shape, argument bits and captured data. Each binding keeps its own slot.

## Never
- No implicit pixel shift on an ordinary bake. `PlaneRegion` keeps its origin
  private. Index regions check representability, `rows` samples pixel centres,
  and `eval_at` supplies a point. A pitched output must fit the entire region.
- Materialization never resamples a body that crosses between words and reals, nor a call
  whose result is read as a word. Interpolation would produce a word neither sample held.
- No choice of SIMD width or instruction form. [Raster](../raster/intent.md)
  partitions the output. [Codegen](../../../pixelflow-codegen/src/intent.md)
  compiles the traversal inside a region.

## Contract
- [Domain and table](mod.rs) expose `frame`, `index`, `index2`, `on`, `coord`,
  `DiscreteManifold::kernel` and `bilinear`. The table shares immutable samples.
- [CPU demands](backend/cpu.rs) include `scanline`, `from_buffer`, `collapse`
  and `collapse_periodic`. `collapse_rows` writes floats and `collapse_int_rows`
  preserves packed bits at the supplied stride.
- [Encoded pixel images](manifold/image.rs) carry extracted rows, producer
  recipes and an optional tile. The first `Drawing::bind` emits machine code
  for the stored extent. Later binds reuse it. Both live scenes and images
  use `Manifold::pixel_bands` to choose the row shapes to prepare.
- [One-dimensional sampling](manifold.rs) can bake a certified whole-sample cycle.
  `export_x` extracts the continuous field. `compile_x` checks a supplied image
  and links it at the device rate, skipping search for those regions. Without
  one it extracts the line once for every region, as `compile_resampled` does.

## Enforced by
[Law and binding tests](tests.rs) cover nonzero origins, tails and uniform identity.
[Record tests](../../tests/record_shared_mask.rs) retain the shared mask’s owner.
[Word tests](../../tests/words.rs) compare table lookups, bit counts, costs, bit matrices and word folds with scalar Rust.
  [Rebinding a word table](../../tests/word_rebind.rs) leaves the optimizer and code cache counters unchanged.
[Raster tests](../raster/tests.rs) carry open arguments through an image.
[Product tests](../../tests/quotient.rs) compare a scalar oracle, partial groups,
different monoids and changing snapshots. Floating reductions can regroup.

## Behind
As of 2026-12-22 nearest and bilinear reads still lift coordinates in core,
and [cell geometry](cell_grid.rs) includes a background colour. See
[language decisions D10 and D13](../../../docs/language/2026-09-25-the-language-is-kernel.md).

## Decided in
[Finite evaluation](../../../docs/DENOTATION.md#5-the-lattice-and-evaluation) ·
[Repeated scenes](../../../docs/MASTER_PLAN.md#automatic-materialization-in-repeated-scenes) ·
[Product types](../../../docs/language/2026-12-15-product-types.md) ·
[Module map](../../../docs/MODULES.md)
