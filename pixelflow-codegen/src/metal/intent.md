# pixelflow-codegen/src/metal

**Is.** The macOS device backend that compiles a lattice to Metal and owns the resources needed to evaluate it.

[Module map](../../../docs/MODULES.md) · [Codegen](../intent.md)
· [Metal programs](mod.rs) · [Metal lattice client](../../../pixelflow-core/src/lattice/backend/metal.rs)

## Owns
- The Metal dialect of [shared shader selection](../shader.rs), grid coordinates, plane and texture
  stores, table bindings and dispatch. It lowers with `LoweringTarget::GPU` for domain-guarded native
  SFU transcendentals and direct 2D clamped gathers. The [Objective-C bridge](device.m) manages the device,
  buffers, command completion and GPU execution timing behind the Rust handles.
- Input tables are bound as words (`uint`). A real read reinterprets the word it loaded.
- `PixelCost` prices the frame and candidate tiles from [search](../../../pixelflow-search/src/runtime/tiles.rs).
  `TilePlan::work` supplies the live operation inventory. The target prices the visits
  for its schedule before the [traversal comparison](../../../pixelflow-search/src/runtime/tiles/traversal.rs).
  The [run-height row](../../../pixelflow-search/src/egraph/decision/runs.rs) prices four or eight
  samples per thread only when the run divides a proved Y partition. The default keeps four.
  The selected grid supplies the same height to the shader and dispatch. The frame stays at one
  sample per thread. `Program<u32>::pixels_with_run_model` varies only this run preference.

## Never
- [Lattice evaluation](../../../pixelflow-core/src/lattice/backend/intent.md) decides what planes are needed.
  The caller chooses presentation and cadence. Device code cannot reinterpret a mask as a real result.
- Keep Metal handles local to this backend. [WebGPU](../webgpu/intent.md) shares the sample computation
  and supplies its own resource model.

## Contract
- `Program::compile` evaluates real values at lattice indices. `pixels` emits packed words at pixel centers.
  `bgra` targets a `Surface` backed by an IOSurface. `render` waits for the completed surface.
  `collapse` borrows a plane result and `profile` also reports timing.
- Each program validates a nonempty grid with 32-bit indices. Output and uniforms occupy slots 0 and 1.
  `set` looks up the uniform identity before rebinding.
- The expanded input signature has 29 physical buffer slots. Each open plane needs its own slot.
  When necessary, the linker packs the smallest captured tables into one shared buffer once,
  preserving logical table identities and gather bounds in frame and tiled code.
  Linking fails if the open planes and any captured data cannot fit.
- `into_plane` detaches an immutable output. `Staged::collapse` accepts completed planes by declaration,
  with matching extent and device. A bad binding, compile, allocation or dispatch reports an error.

- On unified-memory devices, `Plane::from_cpu` and `Plane::from_words` initialize
  shared storage in place. Only the initializer writes. Binding checks that the
  CPU slice points at the same shared buffer the encoder reads. `Staged::packed`
  accepts fresh GF(2) planes on each invocation. `Program::packed` and closed
  kernel tables still copy ordinary host slices at compile time.

## Enforced by
- [Device tests](../../tests/metal.rs) compare rebinding against CPU values, exercise partitions
  and packed table bounds, and check mask, open-argument and input-budget refusals.
  [Shared guard tests](../guard_tests.rs) exercise source generation.
- [Foldlight measurements](../../../docs/results/2026-12-15-foldlight-metal.md) record device behavior
  for a specific workload. The `schedule-experiment` feature exposes frame-only comparison.
- [The joint profiler](mod.rs) accepts two or four complete models. Each controls traversal,
  run height and frame extraction for one arm. Only the ordinary frame and legal vertical runs
  can compete. Two programs count as replicas on a fixed input when their Metal source and
  complete grids coincide. The [training adapter](../../../pixelflow-pipeline/examples/joint/metal.rs)
  checks whether two arms or the four-way contrast cancel before requesting GPU timestamps.
  Distinct programs remain measurable when they return the same pixels. The live traversal
  test verifies that a run-height change takes effect when a tile wins.

## Behind
- Device comparisons require macOS with a Metal device. The run model estimates arithmetic from
  a latency prior. It does not measure occupancy or register pressure for a particular dispatch.

## Decided in
[Shared search and target decisions](../../../docs/MASTER_PLAN.md#shared-search-and-target-decisions)
· [Scheduling by variance](../../../docs/DENOTATION.md#7-variance-is-factorization-the-schedule-is-a-factorization-of-the-domain)
