# pixelflow-codegen

**Is.** The compiler backend that turns a kernel over a finite lattice into executable code for a chosen target.

[Module map](../../../docs/MODULES.md) · [Public surface](mod.rs) · [Compiler stages and targets](intent.md)

## Owns
- [Exact band coverage](jit_cache/images.rs) requests native rows
  largest first. [Selection](pipeline.rs) can supply a single pointwise
  expression to both emitters. Never share shape-specific traversal products,
  dynamic callback decisions or a selected tail with a standalone cache slot.
  The [band cost row](../../../pixelflow/src/search/egraph/decision/image.rs)
  compares frame calls and additional resident instruction bytes.
- [Native scene linkage](aot.rs) requires an exact process target match
  (`aot::host_slot` / `aot::resident`) and wraps resident text without
  copying or recompiling. Treat the manifest and all its entries as one
  trusted build output. See [scene scheduling](../../../pixelflow-graphics/src/render/contract/archive.rs).
- The implementation of a collapse. [Search](../../../pixelflow/src/search/intent.md) supplies an expression or traversal.
  [Scheduling](program/intent.md) places values, loops and guarded work. Each target supplies operations and storage.
- [Native CPU code](emit/intent.md) for the process [target](isa/intent.md), a tier and its optional CPU features,
  [Wasm SIMD128 and browser exports](web/intent.md), [Metal](metal/intent.md)
  and [WebGPU](webgpu/intent.md). The [crate root](mod.rs) selects available implementations.
- The [compile cache](jit_cache.rs), emitted code lifetimes and [native ahead-of-time linkage](aot.rs).

## Never
- Language meaning belongs to the [IR](../../../pixelflow/src/ir/intent.md). The [lattice backend](../../../pixelflow/src/lattice/backend/intent.md)
  owns typed evaluation, demand and materialization. The [renderer](../../../pixelflow-graphics/src/render/intent.md)
  and [platform](../../../pixelflow-runtime/src/platform/intent.md) own presentation and device integration.
- A caller cannot select physical registers or pass a SIMD value through a native kernel's call boundary.
  Unsupported ISA requests fail explicitly. A failed compile returns a diagnostic or exposes an invariant violation.

## Contract
- `jit_cache::compile` returns `Linked` code and the caller's bindings. The key includes canonical expanded
  structure, sharing, composition and lattice shape. One process has one target, so the key omits it. Rebinding sample data may reuse code. A resize changes the key.
- Rows, pre-extracted rows and pixel plans occupy distinct lazy slots. A key hit can still need compilation.
  Threads that need an empty slot together each build it, outside any lock, and all return the first one stored.
  A failed build can be retried. A successful decision to use ordinary rows can be cached.
- `compile_pixels` requests ordinary rows and an optional pixel tile. `plan_pixels` requests just the tile.
  `extract_tile` separates discovery from emission, and `emit_rows` accepts an extracted, linked expression.
  `linked_tile` finds a fitting linked row extent for a [plane producer](../../../pixelflow/src/lattice/manifold/cache.rs).
  The ordinary lookup still checks the full key. `stats` and `entry_count` observe cache activity.
- Explicit frame policies use `jit_cache::compile_with_schedule`, `compile_extracted_with_schedule`
  and `plan_pixels_with_schedule`. The same model governs source row selection, tile traversal
  and emission, including placement and allocation on native CPUs. Extracted inputs skip search.
  [FrameImages](jit_cache/images.rs) gathers legal loaded programs before compilation.
  The [cache rows](../../../pixelflow/src/search/egraph/decision/image.rs) price reuse against fresh
  compilation under both platform and explicit models. Bind the winning entry to the current
  captures. Keep explicitly built images local to one planning context. The process-wide platform
  cache has no identity for an arbitrary scheduling callback.
  Wasm uses the explicit model in search and the shared loop scheduler. Native register rows
  apply only where this backend assigns physical registers.
- [Linked rows](aot.rs) are emitted for what each tier guarantees, so a host with an optional feature can link code
  that differs in bytes from its JIT's and agrees in value.
- `isa` and vector width are private to this crate; no public API lets callers query, name, infer, or branch on the host ISA (`jit_vector_bytes`, `legalize`, `aot::host_slot`, `ImplTarget::host`, `ObjectFormat::host`, `ObjectArch::host`, `ObjectTarget::host`, `GridRows::as_bytes`, `Trips`, and `EmitTraffic::{vector_bytes, pool, peak_opmask, peak_flags, trips}` are not public). Inside this crate, `PLATFORM_LANES` (from `IsaBackend::LANES`) is the sole way to read the active platform's lane count. GPU grids have their own traversal and launch rules.

## Enforced by
- [Cache sharing](../tests/jit_cache_sharing.rs), [optimizer errors](../tests/optimization_errors.rs)
  and [linked SVGs](../../../pixelflow-svg/tests/include_svg.rs) exercise the client boundary.
- [Tier comparison](../tests/cross_tier.rs), [Metal execution](../tests/metal.rs) and
  [browser targets](web/mod.rs) check concrete implementations. [Word tests](aot.rs) run every tested CPU's target
  that the host can, and its own, and find no optional instruction in linked code.

## Behind
- The ordinary cache is process-local, with a default limit of 256 keys. Live handles can outlast eviction.
  [Linked native rows](linker/dynamic_link.rs) live in `LinkRegistry::global()` with a separate lifetime. Neither mechanism writes a disk cache.
- Source arenas go through `lattice::compile`. The private emitter also serves
  `FrameImages::extracted` for selected producers. `profile_extracted` measures
  that fresh stage in the caller's slots, retaining allocation traffic.

## Decided in
[Backend denotation](../../../docs/DENOTATION.md#10-the-backend)
· [Following an expression](../../../docs/MASTER_PLAN.md#follow-one-expression-through-the-system)
· [Evaluation and backend ownership](../../../docs/language/2026-10-15-kernels-evaluate-kernels.md)
· [Schedule factorization](../../../docs/codegen/2026-10-15-a-schedule-is-a-factorization.md)

## Contractions

The JIT and compute backends lower selected contractions through ordinary kernels. The [packed host program](packed.rs) executes the row schedule with reusable scratch. Metal and WebGPU use an indexed word kernel with bound tables. See the [measurement protocol](../../../docs/results/2026-12-24-packed-picker.md).

[Crate intent](../../intent.md)
