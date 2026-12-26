# pixelflow-graphics/src/render/renderer

**Is.** The [render](../intent.md) actor that accepts a scene, a frame and opaque
metadata and returns the frame and metadata when the request completes.

## Owns
- [RenderCore](actor.rs) handles drawing, pause, resume, thread count and
  configuration queries. It holds nothing: `RenderConfig` arrives with each message
  and leaves with the output. `RendererActor` keeps it in between. It clamps requests to at least one thread.
  A paused draw immediately returns the unmodified frame with `render_time: None`.
- [Messages](messages.rs) place draws on Data, playback changes on Control and
  configuration on Management. The reply endpoint is connected before use.
  `RendererActor` moves replies to it. A blocked completion violates window
  credit and panics. A disconnected receiver is logged as shutdown.

## Never
- Do not inspect `Meta`. [The coordinator](../../../../pixelflow-runtime/src/render_coordinator.rs)
  uses it to associate a frame with the window that lent it.
- Do not inspect a kernel, choose a pixel format or present a frame.
  [`M::render_scene`](../scene.rs) dispatches to the frame’s `RenderTarget`.
  [CPU workers](../../../../pixelflow-core/src/raster/intent.md) own band claiming.
  [Platform storage](../../../../pixelflow-runtime/src/platform/intent.md)
  can provide a surface implementation.

## Contract
- [Exports](mod.rs) include `RenderRequest<P, Meta, M>`, `RenderResponse`,
  `RenderControl`, `RenderManagement`, `RenderConfig` and `RendererHandle`.
  A response carries a `Frame` on both draw and pause paths.
- [Native launch](../../../../pixelflow-runtime/src/engine_troupe/launch/native.rs)
  uses `spawn_with_setup` and `RendererSetupHandle::register` to attach the
  response sender. [Browser launch](../../../../pixelflow-runtime/src/engine_troupe/launch/browser.rs)
  calls `spawn_linked` with an existing coordinator sender and worker spawner.

## Enforced by
[Core and actor tests](actor.rs) cover metadata, borrowed memory, pause, resume,
thread limits, request delivery and shutdown. [Runtime integration](../../../../pixelflow-runtime/src/coordinator_node.rs)
checks the request and return path through the coordinator.

## Behind
As of 2026-12-22 the `Pause` message comment suggests that Data stops.
The core still answers each draw, preserving the frame loan. Native launch
also uses a forwarding thread while the browser links directly. Evaluate
changes against both startup orders and completion backpressure.

## Decided in
[Actor transducers](../../../../docs/runtime/actor-scheduler-mealy-transducer.md) ·
[Engine mesh](../../../../docs/runtime/pixelflow-runtime-engine-mesh-migration.md) ·
[Launch boundary](../../../../pixelflow-runtime/src/engine_troupe/launch/intent.md) ·
[Module map](../../../../docs/MODULES.md)
