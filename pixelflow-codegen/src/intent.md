# pixelflow-codegen/src

**Is.** The [codegen](../intent.md) target boundary that hands a common scoped computation to a native, SIMD128 or shader selector.

[Module map](../../docs/MODULES.md) · [Target dispatch and exports](mod.rs)
· [Lattice clients](../../pixelflow-core/src/lattice/backend/intent.md)

## Owns
- [Row selection](schedule/rows.rs) uses [RowSearch](../../pixelflow-search/src/runtime.rs)
  for native, browser and shader programs. Targets supply lane width, prices, retained call
  conventions and legal packed projections. [Backend](backend.rs) restores canonical slots.
  [AOT](aot.rs) can reuse an ordinary extraction across tiers. A winning mixed-width layout
  keeps the exact schedule used to price it.
- [Packed host execution](packed.rs) owns the plan and its scratch storage.
  The [row product](../../pixelflow-search/src/contraction/rows/panel.rs) also
  runs inside [incremental extraction](../../pixelflow-search/src/egraph/extract/incremental/product.rs).
  Keep host calibration here. The shared loop receives packed words and
  a compile-time join operation, with no dependency on a target ISA.
- [Scheduling](schedule.rs) legalizes the term, chooses a collapse, legalizes reads and guards,
  then runs `Lower → BindArguments → Nest → Own → Layout → AttachProduct → JoinGuards → PriceCounters`.
  [Product validation](schedule/product.rs) checks memory guards against the final scopes.
  The [program](program/intent.md) records scopes and
  uses [guard paths](guards/intent.md) to place computations demanded by conditional arms.
- [Selection](selection.rs) walks that schedule. [Native emission](emit/intent.md) builds a machine function
  for the [process ISA](isa/intent.md). [SIMD128](web/intent.md) builds a module with typed locals.
- [Shader selection](shader.rs) specializes one sample. A `Dialect` maps `Real`, `Mask` and `Word` to
  [Metal](metal/intent.md) or [WGSL](wgsl.rs). Grid geometry and resource bindings surround the sample.
  [WebGPU](webgpu/intent.md) links WGSL programs to a browser device.

## Never
- Target-specific instruction and device choices stay behind [this seam](mod.rs).
  Browser exports must work without probing the build host's ISA or allocating executable CPU pages.
- Selection preserves guards and fold order. A mask cannot silently become a real-valued shader result.
  Window geometry, DOM calls and frame cadence belong to the [runtime](../../pixelflow-runtime/intent.md).

## Contract
- [Typed passes](pass.rs) compose with `then`. A failed stage ends the chain.
  Only the scheduler constructs `Ready`. Every `Select` consumes it. A raw guard layout
  cannot enter selection. The same rule covers separately scheduled call definitions.
  Each implementation of `Selection` supplies its target operations to `Select`.
- On x86-64 and AArch64, `emit` and `aot` select native implementations. On wasm32 they select
  [the executable adapter](web/executable.rs) and [Wasm linkage](web/aot.rs).
- `web` can emit artifacts on either host. `webgpu` is a wasm32 device path.
  `metal` requires macOS and the corresponding feature.

## Enforced by
- [Pass composition laws](pass.rs), [shared shader arm tests](guard_tests.rs) and
  [generated kernels](../tests/generated_kernels.rs) check ordering, placement and results.
- The [emit boundary](../../scripts/check-emit-boundary.sh) and
  [target gate check](../../scripts/check-cfg-encapsulation.sh) constrain dependency direction.

## Behind
- `shader::sample` schedules a single point. The outer mapping from invocations to samples varies by target.
  Metal can execute a vertical run in one thread. WGSL has distinct fragment and compute entry points.

## Decided in
[Shared search and target decisions](../../docs/MASTER_PLAN.md#shared-search-and-target-decisions)
· [Factorization](../../docs/DENOTATION.md#7-variance-is-factorization-the-schedule-is-a-factorization-of-the-domain)
· [Backend boundaries](../../docs/language/2026-10-15-kernels-evaluate-kernels.md)

## Bound coordinate classes

The [joint coordinate proof](../../docs/compiler/2026-12-25-joint-coordinate-classes.md)
belongs to a single selected program, origin and extent. The row compiler
emits the winning traversal once. A materialized grid owns the immutable
values and copies only the active width on each call.
