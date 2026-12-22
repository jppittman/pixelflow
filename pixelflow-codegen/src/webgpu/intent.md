# pixelflow-codegen/src/webgpu

**Is.** The wasm32 computation backend that turns a linked lattice expression into a browser WebGPU program and submits its work.

[Module map](../../../docs/MODULES.md) · [Target selection](../intent.md)
· [Programs and guest ABI](mod.rs) · [WebGPU lattice client](../../../pixelflow-core/src/lattice/backend/webgpu.rs)

## Owns
- `WebGpuCompiler` implements the [backend contract](../backend.rs). It selects compute or fragment
  [WGSL](../wgsl.rs) around the [shared sample](../shader.rs), lays out tables and open plane slots,
  and links a device handle through the `webgpu` imports. Releasing the program releases its handle.
- `Staged` retains captured tables. `Batch` maps the dependencies of one lattice pull to ordered dispatches.
  [Metal](../metal/intent.md) has its own implementation of completed planes and staged inputs.

## Never
- [Lattice planning](../../../pixelflow-core/src/lattice/backend/intent.md) decides which stages to evaluate.
  [Browser exports](../web/intent.md) can produce WGSL without a device.
  The [runtime host](../../../pixelflow-runtime/src/platform/web/runtime.js) owns browser objects and queue operations.
  DOM layout, canvas policy and frame cadence stay outside codegen.

## Contract
- `Program::compile` computes real values at lattice indices. `pixels` computes packed words at centers.
  `collapse` borrows the host result and `into_plane` detaches a real output.
  `rgba` renders to a `Surface`. Readback is opt-in via `Surface::with_readback`.
- Grids must be nonempty. [Compute dispatch](../wgsl.rs) additionally requires a 32-bit byte range
  and exactly representable integer coordinates. Captured buffers match declared sample counts.
  `set` uses uniform identity and [Bindings](../../../pixelflow-ir/src/bindings.rs) checks open arguments.
- `Batch::push` borrows a staged program exclusively and orders inputs by declaration. A sample slice must
  match the declared length. An `Input::Output` must name an earlier dispatch with the declared extent.
  `Batch::collapse` reads back only the final plane. Failed link, render or submission returns a diagnostic.

## Enforced by
- [WGSL tests](../wgsl.rs) check bound and open table order, half-open dispatch coverage and shader typing.
  [Lattice tests](../../../pixelflow-core/src/lattice/backend/webgpu.rs) check reordered stage inputs
  and reuse of earlier outputs. [Target checks](../../../scripts/check-cfg-encapsulation.sh) confine platform gates.

## Behind
- Host tests can check generated source. End-to-end execution requires a WebGPU browser and the
  [runtime import implementation](../../../pixelflow-runtime/src/platform/web/intent.md).
  A dispatch ordinal has meaning only within its own submission.

## Decided in
[Product execution on WebGPU](../../../docs/results/2026-12-17-product-webgpu.md)
· [Backend denotation](../../../docs/DENOTATION.md#10-the-backend)
· [Shared search and target decisions](../../../docs/MASTER_PLAN.md#shared-search-and-target-decisions)
