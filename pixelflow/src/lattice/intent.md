# pixelflow-core/src/lattice

**Is.** [Core’s](../../intent.md) finite domain, compiled demand and resulting function on that domain, with `index(collapse(f)) = f` at each valid index.

## Owns
- The [CPU schedule](manifold/schedule.rs) belongs to a compiled manifold.
  A nonempty bake compiles and collapses it. The [projected schedule](../codegen/linker/factored.rs)
  carries the shape used to prove its [coordinate image](../../../docs/compiler/2027-01-01-demanded-images.md).
  Owned and borrowed destinations use the same projection. Only a direct
  traversal can choose a padded sweep.
- [`Lattice<B>`](mod.rs) carries counts `[X, Y]` and a [backend](backend/intent.md). A unit extent fixes an axis. X runs fastest. [`IndexRange`](union.rs) restricts the absolute indices. Changing a coordinate frame belongs in `Kernel::at`.
- [`PlaneRegion::compile`](manifold.rs) binds the extent and first sample to
  [a native grid entry](../../../pixelflow/src/codegen/jit_cache.rs). Only a caller
  keeping that [same grid](../../../docs/language/2026-12-22-the-program-states-its-requirement.md#9-a-fixed-sampling-grid-can-remove-coordinate-conversions)
  may reuse its code. The unrestricted image cache accepts arbitrary origins.
- [`Manifold`](manifold.rs) holds `#1829`'s demanded-image [`CutStages`](../../../pixelflow/src/codegen/linker/factored.rs) when profitable and a fixed cacheline-aligned `[64, 1]` chunk kernel that collapses any band or sub-region without dynamic shape recompilation. [Uniforms](uniform.rs) and table declarations identify inputs across rebinding.
- [Materialization](materialize.rs) selects producer grids and guarded reuse. `Plan::frame` supplies both projected and authorized filtered recipes to one [storage extraction](../../../pixelflow/src/search/egraph/extract/storage.rs).
  A selected lookup may live beneath a named call. Inspect the expanded ABI. The quotation and repeated-call interfaces carry the same [model](../../../pixelflow/src/search/egraph/decision.rs) into estimates and the resident index.
  [PlaneCache](manifold/cache.rs) supplies producers as discrete inputs. [Index tables](materialize/indices.rs) attach the selected ordinal and mixed-axis
  projections to that same directory. The [cofactor pullback](../../../pixelflow/src/search/runtime/tiles/cofactor.rs) restricts demand only where every reader permits it. Keep an immutable
  snapshot per queued frame and keep frame arguments out of the static cache. Pass the same frame policy to
  tile selection, full and tail row entries and later shape requests. `Decisions::prepare_shared_with_search` and `Tables::compile_with_search` compile spatial and index producers with the model captured by the frame.
  Indexed producers already have an extracted expression. Preserve it through emission. Both policies use [priced image reuse](../../../pixelflow/src/codegen/jit_cache/images.rs). Loaded code can be rebound to new inputs. Reusing computed plane data additionally requires matching captures. Explicit policies share resident planes only inside the same plan, including a guarded variant.
  [Product schedules](quotient.rs) run ordered mixed-radix stages over one immutable input snapshot. [Indexed actions](quotient/action.rs) use the
  period and monoid supplied by the caller. [Backend prices](../../../pixelflow/src/search/egraph/quotient/pricing.rs) govern discovery and compare the resulting direct, partition and periodic options.
- [Records](record.rs) project scalar kernels. [RecordManifold](manifold/record.rs) shares comparison units across projections and binds one snapshot to each. `requires` reports the tables still needed after compilation.
- [Word tables](words.rs) are inputs whose samples are words. `WordParam` reads them as `Bits` through `at` and `lookup`. `capture` fixes the table. `WordValues` rebinds it per call
  without a recompile. The byte table example shows both.

- [Shared planes](manifold/cache/resident.rs) are weakly indexed. A digest narrows the candidates. [Prices](../../../pixelflow/src/search/runtime/tiles/cache_cost.rs) can decline a comparison. A hit still
  needs the same source, grid, compiled shape, argument bits and captured data. Each binding keeps its own slot.

## Never
- `PlaneRegion` starts at zero. Compose sampling offsets with `Kernel::at` before compilation. The output must fit the entire region.
- Materialization never resamples a body that crosses between words and reals, nor a call whose result is read as a word. Interpolation would produce a word neither sample held.
- No choice of SIMD width or instruction form. [Codegen](../../../pixelflow/src/codegen/intent.md) compiles the traversal inside a region.

## Contract
- [Domain and table](mod.rs) expose `frame`, `index`, `index2`, `on`, `DiscreteManifold::kernel` and `bilinear`. The table shares immutable samples.
- [CPU demands](backend/cpu.rs) include `scanline`, `from_buffer` and `collapse`. `collapse_rows` writes floats and `collapse_int_rows` preserves packed bits densely.
- [Rows](manifold.rs) are pulled in blocks of any length on the calling thread.
  `export_row` extracts a field once and `compile_row` links it, or extracts it
  itself. Every region shares that extraction, so a sample does not depend on
  its block.

## Enforced by
[Law and binding tests](tests.rs) cover nonzero origins, tails and uniform identity.
Record tests retain the shared mask’s owner.
Word tests compare table lookups, bit counts, costs, bit matrices and word folds with scalar Rust. Rebinding a word table leaves the optimizer and code cache counters unchanged.
Product tests compare a scalar oracle, partial groups, different monoids and changing snapshots. Floating reductions can regroup.

## Behind
As of 2026-12-22 nearest and bilinear reads still lift coordinates in core. See
[language decisions D10 and D13](../../../docs/language/2026-09-25-the-language-is-kernel.md).

## Decided in
[Finite evaluation](../../../docs/DENOTATION.md#5-the-lattice-and-evaluation) ·
[Repeated scenes](../../../docs/MASTER_PLAN.md#automatic-materialization-in-repeated-scenes) ·
[Product types](../../../docs/language/2026-12-15-product-types.md) ·
[Module map](../../../docs/MODULES.md)
