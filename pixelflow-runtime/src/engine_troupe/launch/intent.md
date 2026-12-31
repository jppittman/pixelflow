# pixelflow-runtime/src/engine_troupe/launch

**Is.** The target-dependent startup and completion wiring behind
[EngineTroupe](../../engine_troupe.rs) in [runtime](../../../intent.md).

## Owns
- [Native launch](native.rs) queries [codegen’s ISA selection](../../../../pixelflow-codegen/src/isa/intent.md)
  at startup and gives the driver a host waker. [Linux](linux.rs)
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
[The private module](mod.rs) selects `configure`, `waker` and `play`.
[EngineTroupe](../../engine_troupe.rs) starts every mailbox the same way everywhere.
Native `play` waits until all of them and the renderer’s have left. The browser may not wait, so its
session evicts them when the driver stops.
Native `play_with_audio` lives in [the device adapter](../../audio/device.rs).
Browser `play_with_audio` starts the same session with an [audio scene](../../audio/backend/intent.md).

## Enforced by
[Whole runs](../tests.rs) cover quitting, dying actors and full rings on a fake
platform. [Topology tests](../../../tests/target_topology.rs) check the
mesh. [Browser checks](../../../../scripts/foldlight-tabs.mjs) exercise callback startup.

## Behind
As of December 2026 nothing runs the browser’s stop path in a test.
Nor does CI run the main thread’s wakes in a browser while workers hold the queue’s lock.

## Decided in
[Engine mesh](../../../../docs/runtime/pixelflow-runtime-engine-mesh-migration.md) ·
[ISA at startup](../../../../docs/codegen/2026-09-22-the-isa-is-decided-at-startup.md) ·
[Module map](../../../../docs/MODULES.md)
