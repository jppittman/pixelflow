# pixelflow/src/codegen/webgpu

**Is.** The wasm32 computation backend that turns a linked lattice expression into a browser WebGPU program and submits its work.

[Module map](../../../../docs/MODULES.md) · [Target selection](../intent.md)
· [Programs and guest ABI](mod.rs) · [WebGPU lattice client](../../../../pixelflow/src/lattice/backend/webgpu.rs)

## Owns
- `WebGpuCompiler` implements the [backend contract](../backend.rs). It queries negotiated device
  capabilities (`pf_wg_caps` -> `WgslCaps`), selects compute or fragment [WGSL](../wgsl.rs) around the
  [shared sample](../shader.rs), lays out uniform or storage arguments, tables and open plane slots,
  and links a device handle through the `webgpu` imports. Releasing the program releases its handle.
- `Staged` retains captured tables. `Batch` maps the dependencies of one lattice pull to ordered dispatches.
  [Metal](../metal/intent.md) has its own implementation of completed planes and staged inputs.

## Never
- [Lattice planning](../../../../pixelflow/src/lattice/backend/intent.md) decides which stages to evaluate.
  [Browser exports](../web/intent.md) can produce WGSL without a device.
  The [runtime host](../../../../pixelflow-runtime/src/platform/web/runtime.js) owns browser objects and queue operations.
  DOM layout, canvas policy and frame cadence stay outside codegen.

## Contract
- The [browser host](../../../../pixelflow-runtime/src/platform/web/runtime.js) returns 0 from
  `pf_wg_caps` only when the adapter is absent, 1 with the capability words on success
  and 2 with a diagnostic on failure. Only absence permits a linked surface to choose SIMD.
- `Program::compile` computes real values at lattice indices. `pixels` computes packed words at centers.
  `collapse` borrows the host result and `into_plane` detaches a real output.
  `rgba` renders to a `Surface`. Readback is opt-in via `Surface::with_readback`.
- Grids must be nonempty. [Compute dispatch](../wgsl_compute.rs) additionally requires a 32-bit byte range
  and exactly representable integer coordinates; 2D extents within `65_535` workgroups per axis use
  `@workgroup_size(8, 8)` (with `RUN_ROWS = 4` vertical runs when height is a multiple of 4) and 1D or
  wider extents fall back to 1D-chunked `@workgroup_size(64)`. Shader emission and host submission share
  the same planned workgroup counts.
- Scalar arguments bind as 16-byte-strided `var<uniform> args: array<vec4f, N>` up to 64 KiB
  (`16_384` floats) and fall back to `var<storage,read>` via `KIND_ARGS_STORAGE` beyond that ceiling.
  Captured buffers match declared sample counts. `set` uses uniform identity and
  [Bindings](../../../../pixelflow/src/ir/bindings.rs) checks open arguments.
- Linked surfaces resolve open table declarations to frame argument positions at export.
  The fragment program reads immutable captures followed by the used frame tables in one
  storage binding. A draw writes only changed snapshots into the latter region. The
  [surface](../../../../pixelflow-graphics/src/render/contract/archive/surface/browser.rs)
  retains the last submitted snapshots so restoring an older frame restores its tables.
- `Batch::push` borrows a staged program exclusively and orders inputs by declaration. A sample slice must
  match the declared length. An `Input::Output` must name an earlier dispatch with the declared extent.
  `Batch::collapse` reads back only the final plane. Failed link, render or submission returns a diagnostic.

## Enforced by
- [WGSL tests](../wgsl.rs) check uniform packing, storage fallback, capability directives and shader typing.
  [Compute tests](../wgsl_compute.rs) check 2D/1D dispatch coverage, vertical runs and table link order.
  [WebGPU host tests](../../../../pixelflow-runtime/src/platform/web/webgpu.test.mjs) check device capability
  negotiation, uniform padding and bridge dispatch. [Lattice tests](../../../../pixelflow/src/lattice/backend/webgpu.rs)
  check reordered stage inputs and reuse of earlier outputs.
  [Target checks](../../../../scripts/check-cfg-encapsulation.sh) confine platform gates.

## Behind
- Host tests can check generated source. End-to-end execution requires a WebGPU browser and the
  [runtime import implementation](../../../../pixelflow-runtime/src/platform/web/intent.md).
  A dispatch ordinal has meaning only within its own submission.

## Decided in
[Product execution on WebGPU](../../../../docs/results/2026-12-17-product-webgpu.md)
· [Backend denotation](../../../../docs/DENOTATION.md#10-the-backend)
· [Shared search and target decisions](../../../../docs/MASTER_PLAN.md#shared-search-and-target-decisions)
