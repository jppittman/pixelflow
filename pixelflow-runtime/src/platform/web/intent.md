# pixelflow-runtime/src/platform/web

**Is.** The [platform](../intent.md) adapter that runs the engine through browser
callbacks and WASI workers sharing one memory.

## Owns
- [WebOps, WebWaker and WebWorkers](mod.rs) connect the main driver to
  callback dispatch and worker creation. [Session](session.rs) exports the
  Rust side of dispatch, refresh, Tab interest and the
  audio sinks waiting for a context.
  [Launch](../../engine_troupe/launch/browser.rs) starts the run queue’s workers.
- [openRuntime](runtime.js) owns page resources, canvas presentation and
  animation callbacks. [Shared memory](shared.js), [thread startup](thread.js),
  [WASI imports](wasi.js) (including the `jit.supports_relaxed_simd`
  `WebAssembly.validate` capability probe) and [callback instances](callback.js)
  host compiled code. [DOM input](input.js) feeds [event translation](events.rs).
- [PlatformMemory](mod.rs) carries CPU pixels and a WebGPU surface, and knows which
  holds the picture. The driver uses one frame and returns it after
  presentation. [The audio worklet](worklet.js) pulls an independent
  [prepared scene](../../audio/backend/intent.md) at the context’s rate.

## Never
- Never wait for a worker handshake on the browser principal. Prepare
  audio before transferring a device to its single callback owner.
- Do not build a second browser expression language. [Lattice placement](../../../../pixelflow-core/src/lattice/backend/intent.md)
  selects WASI CPU or WebGPU. [Wasm codegen](../../../../pixelflow-codegen/src/web/intent.md)
  and [WebGPU codegen](../../../../pixelflow-codegen/src/webgpu/intent.md) own
  arithmetic lowering and program semantics. Keep browser APIs in the host.

## Contract
[RenderTarget](mod.rs) draws a `WebGpu` program on the surface, and gives a linked
`Scene::Packed` a chance to [present directly](../../../../pixelflow-graphics/src/render/contract/archive/surface/intent.md).
Both wait for the principal, so the [renderer](../../../../pixelflow-graphics/src/render/renderer/intent.md)
does them on a thread of its own. If the page has no device, that thread draws the first linked
frame with its SIMD program. Later ones, like all other scenes, are drawn on the run queue.
When the main driver finishes, [the host](shared.js) reports the exit and stops the
remaining workers without waiting, since the run queue’s never return.
[Display](../../display/intent.md) owns request credit and
generation. [Foldlight](../../../examples/foldlight/web/intent.md) uses the
ordinary `EngineTroupe` and [scene contract](../../../../pixelflow-graphics/src/render/intent.md).

## Enforced by
[Startup and exit tests](init.test.mjs), [input tests](input.test.mjs), [WASI tests](wasi.test.mjs), [WebGPU host tests](webgpu.test.mjs),
[browser checks](../../../../scripts/foldlight-tabs.mjs) and [offline audio](../../../examples/foldlight/web/verify.js)
exercise distinct host boundaries. [Build packaging](build.sh) targets threaded WASI.
  [The Bazel rule](../../../../bazel/app.bzl) compiles the threaded cdylib and
  pairs the matching host with its [compressed payload](package.sh). The caller
  owns publication and locking.

## Behind
As of 2026-12-22 surface geometry is fixed at launch. `createWebGpuBridge`
in [the host](runtime.js) decodes commands from [the compiler](../../../../pixelflow-codegen/src/webgpu/mod.rs).
Keep both ends of that ABI synchronized. An audio
sink reports no `SinkCreated`, because its context has no rate before a gesture.

## Decided in
[Browser guide](README.md) ·
[WebGPU measurements](../../../../docs/results/2026-12-17-product-webgpu.md) ·
[Module map](../../../../docs/MODULES.md)
