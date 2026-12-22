# pixelflow-core/src/lattice

**Is.** The representable functor of the evaluation boundary (DENOTATION §5, §6):
`Lattice` is the index (an extent, nothing else), `collapse` is tabulation, and
`DiscreteManifold` is the table that is the function, `index(collapse(f)) = f`.
`Manifold` is the kernel compiled at a lattice's shape.

## Owns
- `quotient.rs` compiles the extracted product factors into ordinary lattice collapses over mixed-radix groups and residuals. Native SIMD, WASI, Metal and WebGPU bakes can compare direct evaluation with staged execution. Prepared schedules accept immutable input snapshots. Floating-point reductions can regroup terms.
- `quotient/action.rs` supplies the component lattice for an indexed action. Its period and monoid are declared by the caller. Index arithmetic is exact and each selected stage uses the ordinary product layout.
- `RecordKernel<R>` and `RecordTable<R>` project existing scalar handles.
  `RecordManifold<R>` compiles distinct CPU planes at one extent, shares
  comparison units and binds a single argument snapshot to every plane.
  `requires` reports which open input tables survived compilation.
- Native and WASI consume the same `IndexRange` through `Lattice::from_buffer(range, out).collapse(&program)`.
- The law: `Lattice` has one field, so no origin turns it into `f ∘ shift`.
- Where a sample is taken. `PlaneRegion`'s origin is private; each constructor
  fixes one convention: `at_index` (the raw index, for `collapse` and
  `IndexRange::bake`), `at_point` (`eval_at` only), `rows` (pixel centres).
- The shape table (a `Manifold` compiles each new band shape on first use) and
  the destination: a band is written in place into the caller's plane at its
  stride, `f32` or (`collapse_int_rows`) `u32` bit for bit.
- `IndexRange`, the one sub-lattice; `DiscreteManifold`, write-once memory
  (a shared `Arc<[f32]>`) read back as a `Kernel`.
- `words.rs`: `WordParam`, a `DiscreteParam` whose samples are words, read as
  `Bits` (`at`, `lookup`) and bound as `u32`s (`capture`, or `WordValues` per
  call, rewritten in place and bound again without a recompile). A word rides
  the `f32` buffer as the real sharing its bits; nothing on that path does
  arithmetic. `materialize.rs` never resamples a table read as words, nor a
  call whose result reaches one: an interpolated word is a third word.
  `examples/byte_tables.rs` is the one to copy.

## Never
- No coordinate on the index: `Lattice::collapse` and `IndexRange::bake` use
  `PlaneRegion::at_index` only, and `at_index` and `at_point` are `pub(crate)`.
- A collapse writes a rectangular region into caller-owned memory.
  `Manifold::compile_regions` keeps known shapes resident for lock-free
  lookups. The same `collapse_rows` traverses one row or many.
- `Lattice::sample_x` may tabulate a certified whole-sample cycle. Its
  `DiscreteManifold::kernel` follows the same traversal as a live kernel.
  The caller reduces the absolute integer origin before float conversion.
- `Lattice::export_x` extracts the continuous body before sampling.
  `compile_x` checks the source signature and binds local slots before
  specializing the device clock and resident regions. Both the cycle
  bake and the live field skip search when an image is supplied.
- No lane, width or ISA name in the code here; the batch and tail are the JIT's.
- No unchecked plane. `Manifold::check` checks strided regions.
  Converting an `IndexRange` to a `PlaneRegion` checks exact sample indices.

## Contract
`mod.rs`: `Lattice` (`frame`, `index`, `index2`, `scanline`, `eval_at`, `coord`,
`collapse`, `bake`, `sample_x`, `export_x`, `compile_x`), `AXES`, `DiscreteManifold`, `BilinearSampler`. `manifold.rs`:
`Manifold`, `UniformBlock`, `PlaneRegion`, `DiscreteParam`, `DiscreteArgument`, `PlaneCache`. `words.rs`:
`WordParam`, `WordValues`. `union.rs`: `IndexRange`;
`cell_grid.rs`: `CellGrid*`.

## Enforced by
- Types: `Lattice { extent }`; a private `PlaneRegion.origin`; `DiscreteManifold`
  has `pub(crate)` fields and no `&mut self` method.
- `index_of_collapse_is_the_kernel_everywhere` (`tests.rs`) fails if a coordinate
  returns to the index; `a_band_of_a_new_shape_compiles_once_and_is_reused`
  (`manifold.rs`); `tests/bind_allocates_nothing.rs`; `tests/words.rs` (every
  word op against scalar Rust); desloppify `simd-is-codegens`.

## Behind
- `DiscreteManifold::kernel` and `BilinearSampler::kernel` are read at an `R²`
  coordinate, flooring and clamping in the `Gather`; §6 puts the lift in the
  caller (D10 deletes the sampler).
- `PlaneRegion::rows` bakes the pixel centre into the origin, and `eval_at`
  places its point through `at_point`, not by contramap (no row closes this).
- `IndexRange` is one type for a requested band and a derived region (D3), in
  `union.rs`, still named for the deleted `Union`.
- `cell_grid.rs` is terminal-shaped and holds colour (`default_bg: [f32; 4]`);
  it leaves core (the-language-is-kernel D13).

## Decided in
`docs/DENOTATION.md` §5, §6, §11; `docs/archive/plans/2026-09-06-lattice-is-the-index.md`,
`2026-09-06-kernel-with-a-lattice.md`, `2026-09-16-collapse-is-a-fold.md`,
`2026-10-15-kernels-evaluate-kernels.md` §2, `2026-09-25-the-language-is-kernel.md`.
