# pixelflow-runtime/src/engine_troupe/launch

**Is.** The target-dependent startup and completion wiring behind
[EngineTroupe](../../engine_troupe.rs) in [runtime](../../../intent.md).

## Owns
- [Native launch](native.rs) queries [codegen’s ISA selection](../../../../pixelflow-codegen/src/isa/intent.md)
  at startup and builds a troupe with a host waker. [Linux](linux.rs)
  shares its `X11Waker` with `LinuxOps`. [macOS](macos.rs) supplies
  `CocoaWaker` and `MetalOps`. The caller runs the driver on the main thread.
- Native `spawn_renderer` starts a [renderer](../../../../pixelflow-graphics/src/render/renderer/intent.md)
  with setup, starts and wakes `RasterizerForwarder`, then registers the
  response sender. The forwarder sends completed frames straight to
  [the coordinator](../../coordinator_node.rs) and has a shutdown handle.
- [Browser launch](browser.rs) links dimensions and workers, clamps requested
  threads to 1 through the smaller of eight and the height (at least one), and relies
  on animation frames for pacing. `spawn_linked` takes the existing completion
  sender. [Web session](../../platform/web/session.rs) owns callback startup.

## Never
- Never wait for a worker handshake on the browser principal. It must return
  to its event loop for initialization and delivery to progress.
- Leave OS calls and wake mechanics to [platform](../../platform/intent.md),
  display policy to [display](../../display/intent.md) and scene compilation
  to the application. Launch does not pick how a kernel is evaluated.

## Contract
[The private module](mod.rs) selects `configure`, `troupe`, `ops`, `spawn_renderer`
and `play`. The common result includes the renderer handle and an optional
forwarder. Native `play_with_audio` lives in [the device adapter](../../audio/device.rs).
Browser `play_with_audio` starts the same session with an [audio scene](../../audio/backend/intent.md).

## Enforced by
[Engine tests](../../engine_troupe.rs) cover forwarding, disconnection and
shutdown. [Topology tests](../../../tests/target_topology.rs) check the intended
mesh. [Browser checks](../../../../scripts/foldlight-tabs.mjs) exercise callback startup.

## Behind
As of 2026-12-22 native startup retains an extra response channel and thread.
Any direct connection must preserve shutdown order, bounded completion and
the browser’s nonblocking initialization.

## Decided in
[Engine mesh](../../../../docs/runtime/pixelflow-runtime-engine-mesh-migration.md) ·
[ISA at startup](../../../../docs/codegen/2026-09-22-the-isa-is-decided-at-startup.md) ·
[Module map](../../../../docs/MODULES.md)
