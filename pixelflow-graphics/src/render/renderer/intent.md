# pixelflow-graphics/src/render/renderer

**Is.** The [render](../intent.md) actor that accepts a scene, a frame and opaque
metadata and returns the frame and metadata when the request completes.

## Owns
- [Renderer](actor.rs) reuses the last grid specialization for matching shape
  and metrics. The scene and frame share the pixel type `P`.
- A [pass](pass.rs) distributes missing tiles before drawing disjoint row
  bands. Each helper computes one tile or draws one band per turn. The last
  tile wakes waiting helpers. The last ticket returns the frame.
- [Messages](messages.rs) place draws on Data, playback changes on Control and
  configuration on Management. The reply endpoint is connected before use.
  The finisher retries a full reply port and logs a disconnected receiver.

## Never
- Do not inspect `Meta`. [The coordinator](../../../../pixelflow-runtime/src/render_coordinator.rs)
  uses it to associate a frame with the window that lent it.
- Do not inspect a kernel, choose a pixel format or present a frame.
  [Pass bands](pass.rs) own band claiming and dispatch directly to `Prepared::draw`.
  [Platform storage](../../../../pixelflow-runtime/src/platform/intent.md)
  can provide a surface implementation.

## Contract
- [Exports](mod.rs) include `RenderRequest<P, Meta, M>`, `RenderResponse`,
  `RenderControl`, `RenderManagement`, `RenderConfig` and `RendererHandle`.
  A response carries a `Frame` on both draw and pause paths.
- [Engine startup](../../../../pixelflow-runtime/src/engine_troupe.rs) connects
  the renderer directly to the coordinator on the shared run queue.
- A paused draw returns its loan with no render time. A panic closes the
  reply channel without returning a partially drawn frame.

## Enforced by
[Renderer tests](tests.rs) cover tile and band interleaving, cold grids,
borrowed memory, pauses, shutdown, backpressure and worker failures.
[Runtime integration](../../../../pixelflow-runtime/src/coordinator_node.rs)
checks the request and return path through the coordinator.

## Behind
Compiling a grid at a new size is one turn of the renderer, so it holds a
worker until the whole compile is done.

## Decided in
[Actor transducers](../../../../docs/runtime/actor-scheduler-mealy-transducer.md) ·
[Engine mesh](../../../../docs/runtime/pixelflow-runtime-engine-mesh-migration.md) ·
[Launch boundary](../../../../pixelflow-runtime/src/engine_troupe/launch/intent.md) ·
[Module map](../../../../docs/MODULES.md)
