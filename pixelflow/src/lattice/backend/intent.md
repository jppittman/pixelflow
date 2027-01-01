# pixelflow/src/lattice/backend

**Is.** The place where a [lattice demand](../intent.md) adapts its result shape
and extent to an execution target.

## Owns
- [Target adapters](mod.rs) specialize a field for the requested extent.
  For packed fields, `grid.compile(&Pixels(&kernel))` returns a fallible
  `Manifold<B>` on every backend. The lattice type selects the backend.
  `block()` and `set_uniforms()` share one binding contract. A snapshot
  belongs to the manifold that created its layout. Device handles remain
  private and binding a frame never reads pixels back.
- [CPU](cpu.rs) prepares `Manifold` on native and WASI. A collapse can allocate
  a table or borrow an exact rectangular buffer with an absolute index origin.
  [Raster](../../raster/intent.md) distributes the writes.
- [Metal](metal.rs) and [WebGPU](webgpu.rs) store device resources in the manifold.
  On each GPU a one-shot bake handles empty extents, then considers staged
  execution before a direct launch. Compilation errors propagate to the caller.
- [ProductBackend](../quotient.rs) supplies target prices and stage compilation.
  Layout and slot resolution are common. Metal passes device planes between
  stages. WebGPU submits a batch with sample inputs and one final read-back.

## Crossing lattice backends

`on` before evaluation selects a backend for the domain. On a completed table
it preserves both axes and every sample bit without evaluating the field again.

```rust
let samples = grid.bake(&source);
let device = samples.on(target)?;
let host = device.on(Cpu)?;
```

A CPU lattice tabulates into host memory and never tries a device. Placing
that host allocation initializes device storage once, and a refusal is the
caller's error. A completed Metal plane stays shared when moved back to CPU. WebGPU
uses host staging and reads back the final result into Wasm memory. A closed
kernel requires an immutable host capture, cached once per shared result.

## Never
- [Codegen](../../../../pixelflow/src/codegen/intent.md) owns the computation
  backend. Keep shader construction, compilation, device handles and dispatch
  internals behind its [Metal](../../../../pixelflow/src/codegen/metal/intent.md)
  and [WebGPU](../../../../pixelflow/src/codegen/webgpu/intent.md) interfaces.
- A surface is provided by [macOS](../../../../pixelflow-runtime/src/platform/macos/intent.md)
  or the [browser](../../../../pixelflow-runtime/src/platform/web/intent.md).
  The lattice does not acquire a window or run its event loop.

## Contract
- [`Lattice::compile`](mod.rs) accepts a scalar kernel or a packed `Pixels` demand.
  Baking a packed demand materializes its words on the host.
  `bake_pixels` shifts the field by half a sample. Ordinary bake uses indices.
- `LatticeKernel<B>` selects `Program` and `Table` for a supported result.
  `Collapse<B>` runs a bound demand. [CPU records](../manifold/record.rs)
  project onto these same interfaces.
- GPU `compile_surface` prepares BGRA on Metal or RGBA on WebGPU.
  [Graphics packing](../../../../pixelflow-graphics/src/render/packed.rs)
  supplies the Metal surface expression.

## Enforced by
[Packed field tests](../../../../pixelflow-core/tests/manifold.rs) check snapshot isolation
and pixel centers. [CPU tests](../tests.rs) check partial tails and resident origins. Tests in
[Metal](metal.rs) and [WebGPU](webgpu.rs) rebind staged inputs, reject invalid
inputs and retain earlier results. Product tests
exercise pricing and partial layouts independently of GPU availability.

## Behind
As of 2026-12-22 the GPU adapters repeat the one-shot bake decision. Their
stage inputs, ownership and submission rules differ. Sharing that decision
must preserve errors and avoid reading intermediate stages back to the CPU.

## Decided in
[Backend contract](../../../../docs/DENOTATION.md#10-the-backend) ·
[Product pricing](../../../../docs/results/2026-12-17-product-pricing.md) ·
[WebGPU evidence](../../../../docs/results/2026-12-17-product-webgpu.md) ·
[Module map](../../../../docs/MODULES.md)
