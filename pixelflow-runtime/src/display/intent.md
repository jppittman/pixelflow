# pixelflow-runtime/src/display

**Is.** The [runtime](../../intent.md) protocol that turns refresh and drawable
observations into frame requests, exclusive frame loans and presentations.

## Owns
- [PlatformOps](ops.rs) supplies allocation and host effects. Ops return
  `DriverOut` with ordered events, released windows and the latest refresh.
  [PlatformActor](platform.rs) delivers those observations to the engine.
  [DriverActor](driver.rs) hosts it on the troupe’s calling thread.
- `PlatformCore` composes [pacing](../vsync_actor.rs) with [WindowKeeper](window_keeper.rs).
  A tick can issue one request with available credit and a nonempty target.
  At most one request waits behind the current composition. Once credit
  returns, the next display observation supplies the time for the new frame.
  [Submission or skip](../engine_core.rs) returns pacing credit. The actual
  frame stays borrowed until the platform releases it.
- [FrameTarget](messages.rs) captures logical size, scale, physical extent
  and pool generation. Each surface change retires old loans, even when
  dimensions repeat. The actor forwards every geometry event. At `EndBatch`
  pending demand for the latest nonempty surface allocates `Ops::FRAMES` once.

## Never
- Keep Cocoa, X11, canvas and storage access in [platform](../platform/intent.md).
  An ops implementation records effects without an engine handle.
- Do not send `RequestWindow` to the OS. The keeper grants a resting buffer.
  Do not blit superseded frames or recycle one still owned by a compositor.
- `CreateSink` goes directly to ops, and so does the `Destroy` that closes it.
  An [audio sink](../audio/backend/intent.md) pulls its own samples on its
  device's clock, so no sound is presented and none uses visual credit.

## Contract
[Exports](mod.rs) include `DriverActor`, `DisplayEvent`, `Platform` and the
[conditional driver alias](drivers/intent.md). [Messages](messages.rs) define
`DisplayData`, `DisplayControl`, `DisplayMgmt`, `Surface` and `Window`.
[The coordinator](../render_coordinator.rs) tears the window into a frame
and opaque metadata and rejoins them on return. `Presented` distinguishes a
current blit from a superseded loan. `DriverEmit::Blitted` releases ownership.

## Enforced by
[Actor tests](../../tests/platform_actor_tests.rs) check delegation and demanded
allocation. [Keeper tests](window_keeper.rs) exercise one to three frames,
resize bursts and physical pixel dimensions. [Pacing tests](../vsync_actor.rs)
separate submission credit from presentation. [macOS tests](../../tests/macos_presentation/macos.rs)
drive the real hand-back path.

## Behind
As of 2026-12-22 `WindowKeeper::surface_changed` eagerly allocates for direct
callers. The actor instead separates observation and demand. Preserve this
difference when sharing setup or changing how empty surfaces are handled.

## Decided in
[Presentation](../../../docs/runtime/2026-12-11-zero-copy-presentation.md) ·
[Engine mesh](../../../docs/runtime/pixelflow-runtime-engine-mesh-migration.md) ·
[Module map](../../../docs/MODULES.md)
