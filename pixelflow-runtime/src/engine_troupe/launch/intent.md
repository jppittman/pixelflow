# pixelflow-runtime/src/engine_troupe/launch

**Is.** The target-dependent startup and completion wiring behind
[EngineTroupe](../../engine_troupe.rs) in [runtime](../../../intent.md).

## Owns
- [Native launch](native.rs) queries [codegen’s ISA selection](../../../../pixelflow-codegen/src/isa/intent.md)
  at startup and builds a troupe with a host waker. [Linux](linux.rs)
  shares its `X11Waker` with `LinuxOps`. [macOS](macos.rs) supplies
  `CocoaWaker` and `MetalOps`. The caller runs the driver on the main thread.
- [Browser launch](browser.rs) links dimensions, clamps requested threads to 1
  through the smaller of eight and the height (at least one), and starts the
  workers the [shared queue](../../../../docs/runtime/2026-12-24-one-run-queue.md)
  is missing, because WASI cannot count cores. It relies on animation frames for
  pacing. [Web session](../../platform/web/session.rs) owns callback startup.

## Never
- Never wait for a worker handshake on the browser principal. It must return
  to its event loop for initialization and delivery to progress.
- Leave OS calls and wake mechanics to [platform](../../platform/intent.md),
  display policy to [display](../../display/intent.md) and scene compilation
  to the application. Launch does not pick how a kernel is evaluated.

## Contract
[The private module](mod.rs) selects `configure`, `troupe`, `ops` and `play`.
[EngineTroupe](../../engine_troupe.rs) starts the [renderer](../../../../pixelflow-graphics/src/render/renderer/intent.md)
the same way everywhere, answering the coordinator directly. Native `play_with_audio` lives in [the device adapter](../../audio/device.rs).
Browser `play_with_audio` starts the same session with an [audio scene](../../audio/backend/intent.md).

## Enforced by
[Engine tests](../../engine_troupe.rs) cover the renderer’s answers, disconnection and
shutdown. [Topology tests](../../../tests/target_topology.rs) check the intended
mesh. [Browser checks](../../../../scripts/foldlight-tabs.mjs) exercise callback startup.

## Behind
As of December 2026 the coordinator has a queue of its own, which quitting
closes. The renderer is on the shared one and leaves when its handle drops.

## Decided in
[Engine mesh](../../../../docs/runtime/pixelflow-runtime-engine-mesh-migration.md) ·
[ISA at startup](../../../../docs/codegen/2026-09-22-the-isa-is-decided-at-startup.md) ·
[Module map](../../../../docs/MODULES.md)
