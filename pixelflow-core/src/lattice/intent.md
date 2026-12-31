# pixelflow-core/src/lattice

**Is.** [Core’s](../../intent.md) finite domain, compiled demand and resulting function on that domain, with `index(collapse(f)) = f` at each valid index.

## Owns
- The [CPU schedule](manifold/schedule.rs) belongs to a compiled manifold.
  A nonempty bake compiles and collapses it. Index and pixel-center requests
  share one plan and keep separate samples per uniform binding.
- [Closed program layouts](manifold/cache/layout/archive.rs) keep captures,
  shared planes, [demand windows](materialize/window/archive.rs), [index slots](materialize/indices/archive.rs)
  and exact row shapes together. [The manifest](manifold/archive.rs)
  interns equal text and immutable table bytes across [prepared extents](../../../docs/compiler/2026-12-24-linked-cpu-scenes.md) after selection. Preserve slot order and the
  distinction between equal code and equal samples. Missing code in a
  linked program is a broken plan and must fail before any compilation.
- [`Lattice<B>`](mod.rs) carries counts `[X, Y]` and a [backend](backend/intent.md). A unit extent fixes an axis. X runs fastest. [`IndexRange`](union.rs) restricts the absolute indices. Changing a coordinate frame belongs in `Kernel::at`.
- [`PlaneRegion::compile`](manifold.rs) binds the extent and first sample to
  [a native grid entry](../../../pixelflow-codegen/src/jit_cache.rs). Only a caller
  keeping that [same grid](../../../docs/language/2026-12-22-the-program-states-its-requirement.md#9-a-fixed-sampling-grid-can-remove-coordinate-conversions)
  may reuse its code. The unrestricted image cache accepts arbitrary origins.
- [Linked span programs](manifold/spans.rs) execute the selected residual
  and its [spatial](manifold/cache.rs) and [index](materialize/indices.rs)
  producers. Resize binds page coordinates, reuses matching projections
  and adjusts the difference between two tail costs. Submitted frames keep
  their immutable pages and never re-enter the scheduler.
- [`Manifold`](manifold.rs) holds a compiled program and the shapes it can run. `compile_regions` prepares known shapes. A new band may compile on first use. [Uniforms](uniform.rs) and table declarations identify inputs across rebinding.
- [Materialization](materialize.rs) selects producer grids and guarded reuse. `Plan::frame` supplies both projected and authorized filtered recipes to one [storage extraction](../../../pixelflow-search/src/egraph/extract/storage.rs).
  A selected lookup may live beneath a named call. Inspect the expanded ABI. The quotation and repeated-call interfaces carry the same [model](../../../pixelflow-search/src/egraph/decision.rs) into estimates and the resident index.
  [PlaneCache](manifold/cache.rs) supplies producers as discrete inputs. [Index tables](materialize/indices.rs) attach the selected ordinal and mixed-axis
  projections to that same directory. The [cofactor pullback](../../../pixelflow-search/src/runtime/tiles/cofactor.rs) restricts demand only where every reader permits it. Keep an immutable
  snapshot per queued frame and keep frame arguments out of the static cache. Under an explicit frame policy, keep named applications visible through `Manifold::compile_pixel_bands_with_search`. Pass the same policy to
  tile selection, full and tail row entries and later shape requests. `Decisions::prepare_shared_with_search` and `Tables::compile_with_search` compile spatial and index producers with the model captured by the frame.
  Indexed producers already have an extracted expression. Preserve it through emission. Both policies use [priced image reuse](../../../pixelflow-codegen/src/jit_cache/images.rs). Loaded code can be rebound to new inputs. Reusing computed plane data additionally requires matching captures. Explicit policies share resident planes only inside the same plan, including a guarded variant.
  For comparisons inspect all resident entries, attached plane entries and index entries along with the scene guard and [physical layout](manifold/cache/layout.rs). `Tables::layout` uses ABI positions, gate tests and exact captures. Newly
  allocated parameter IDs and the current fill state do not identify a plan. [Product schedules](quotient.rs) run ordered mixed-radix stages over one immutable input snapshot. [Indexed actions](quotient/action.rs) use the
  period and monoid supplied by the caller. [Backend prices](../../../pixelflow-search/src/egraph/quotient/pricing.rs) govern discovery and compare the resulting direct, partition and periodic options.
- [Records](record.rs) project scalar kernels. [RecordManifold](manifold/record.rs) shares comparison units across projections and binds one snapshot to each. `requires` reports the tables still needed after compilation.
- [Word tables](words.rs) are inputs whose samples are words. `WordParam` reads them as `Bits` through `at` and `lookup`. `capture` fixes the table. `WordValues` rebinds it per call
  without a recompile. The [byte table example](../../examples/byte_tables.rs) shows both.

- [Tiles](manifold/cache/tiles.rs) are the one protocol by which workers fill
  shared storage. A tile is cold, started or ready, and nobody waits for one.
  Cached planes and [TileTable](manifold/cache/table.rs) both use it. The table
  holds one kernel per slot, takes new ones while others read it, and computes a slot when a reader calls `fill`.
  `Manifold::with_tiles` binds it. `cell_grid::fill_tiles` names the slots a band of a grid reads.

- [Shared planes](manifold/cache/resident.rs) are weakly indexed. A digest narrows the candidates. [Prices](../../../pixelflow-search/src/runtime/tiles/cache_cost.rs) can decline a comparison. A hit still
  needs the same source, grid, compiled shape, argument bits and captured data. Each binding keeps its own slot.

## Never
- No implicit pixel shift on an ordinary bake. `PlaneRegion` keeps its origin private. Index regions check representability, `rows` samples pixel centres, and `eval_at` supplies a point. A pitched output must fit the entire region.
- Materialization never resamples a body that crosses between words and reals, nor a call whose result is read as a word. Interpolation would produce a word neither sample held.
- No choice of SIMD width or instruction form. [Raster](../raster/intent.md) partitions the output. [Codegen](../../../pixelflow-codegen/src/intent.md) compiles the traversal inside a region.

## Contract
- [Domain and table](mod.rs) expose `frame`, `index`, `index2`, `on`, `coord`, `DiscreteManifold::kernel` and `bilinear`. The table shares immutable samples.
- [CPU demands](backend/cpu.rs) include `scanline`, `from_buffer`, `collapse` and `collapse_row`. `collapse_rows` writes floats and `collapse_int_rows` preserves packed bits at the supplied stride.
- [Encoded pixel images](manifold/image.rs) carry extracted rows, producer recipes and an optional tile. The first `Drawing::bind` emits machine code for the stored extent. Later binds reuse it. Both live scenes and images
  use `Manifold::pixel_bands` to choose the row shapes to prepare.
- [Rows](manifold.rs) are pulled in blocks of any length on the calling thread.
  `export_row` extracts a field once and `compile_row` links it, or extracts it
  itself. Every region shares that extraction, so a sample does not depend on
  its block.

## Enforced by
[Law and binding tests](tests.rs) cover nonzero origins, tails and uniform identity.
[Record tests](../../tests/record_shared_mask.rs) retain the shared mask’s owner.
[Word tests](../../tests/words.rs) compare table lookups, bit counts, costs, bit matrices and word folds with scalar Rust. [Rebinding a word table](../../tests/word_rebind.rs) leaves the optimizer and code cache counters unchanged.
[Tile table tests](manifold/cache/table.rs) cover abandoned slots, growth and inserts during a read.
[Raster tests](../raster/tests.rs) carry open arguments through an image.
[Product tests](../../tests/quotient.rs) compare a scalar oracle, partial groups, different monoids and changing snapshots. Floating reductions can regroup.

## Behind
As of 2026-12-22 nearest and bilinear reads still lift coordinates in core, and [cell geometry](cell_grid.rs) includes a background colour. See
[language decisions D10 and D13](../../../docs/language/2026-09-25-the-language-is-kernel.md).

## Decided in
[Finite evaluation](../../../docs/DENOTATION.md#5-the-lattice-and-evaluation) ·
[Repeated scenes](../../../docs/MASTER_PLAN.md#automatic-materialization-in-repeated-scenes) ·
[Product types](../../../docs/language/2026-12-15-product-types.md) ·
[Module map](../../../docs/MODULES.md)
