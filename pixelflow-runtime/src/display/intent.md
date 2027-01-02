# pixelflow-runtime/src/display

**Is.** The [runtime](../../intent.md) protocol that turns refresh and drawable
observations into frame requests, exclusive frame loans and presentations.

## Owns
- [Driver](driver.rs) is the handler that owns the window. Its mailbox is an ordinary
  one, run by the thread that called `play`. `DriverHost::pass` takes a burst of messages,
  then has [PlatformOps](ops.rs) pump the OS and hands what it saw to the handler as
  more messages. Only that pump waits, and only when the mailbox is empty.
- `EngineLine` is the driver's wiring. It keeps what the engine has no room for, in
  order. The lanes are drained meanwhile, and no OS event is read until it is gone.
- [Pacing](pacing.rs) allows a bounded number of unanswered requests, and at most the application's
  frame rate. [Submission or skip](../engine_core.rs) answers it. `DisplayControl::FrameRate`
  changes that rate, which is what the engine makes of `EngineControl::UpdateRefreshRate`. The actual frame
  stays borrowed in the [WindowKeeper](window_keeper.rs) until the platform releases it.
- [FrameTarget](messages.rs) captures logical size, scale, physical extent
  and pool generation. Each surface change retires old loans, even when
  dimensions repeat. The driver forwards every geometry event. After each message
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
[Exports](mod.rs) include `DisplayEvent` and `PlatformOps`. [Messages](messages.rs) define
`DisplayData`, `DisplayControl`, `DisplayMgmt`, `Surface` and `Window`.
[The coordinator](../render_coordinator.rs) tears the window into a frame
and opaque metadata and rejoins them on return. `Presented` distinguishes a
current blit from a superseded loan. `DriverOut::released` and the window `present`
returns give up ownership.

## Enforced by
[Driver tests](driver.rs) check order to a full engine, demanded allocation and shutdown. [Keeper tests](window_keeper.rs) exercise one to three frames,
resize bursts and physical pixel dimensions. [Pacing tests](pacing.rs)
separate submission credit from presentation. [macOS tests](../../tests/macos_presentation/macos.rs)
drive the real hand-back path.

## Behind
As of 2026-12-22 `WindowKeeper::surface_changed` eagerly allocates for direct
callers. The driver instead separates observation and demand. Preserve this
difference when sharing setup or changing how empty surfaces are handled.

## Decided in
[Presentation](../../../docs/runtime/2026-12-11-zero-copy-presentation.md) ·
[Engine mesh](../../../docs/runtime/pixelflow-runtime-engine-mesh-migration.md) ·
[Module map](../../../docs/MODULES.md)
