# pixelflow-runtime/src/platform/macos

**Is.** The [platform](../intent.md) implementation that runs AppKit on the main
thread and displays the same kind of IOSurface for CPU and Metal frames.

## Owns
- [MetalOps](platform.rs) pumps native events, reports geometry and supplies
  three frames per pool. [MacWindow](window.rs) owns the window, view, layer
  and [display link](display_link.rs). A refresh subscription can start
  before first presentation. [Event translation](events.rs) flips Y for input.
- The reported `Surface` carries layout points, backing scale and drawable
  pixels. [Allocation](surface.rs) uses the physical extent, a validated
  pixel format, a colour-space tag and a pitch of bytes per row divided by four.
- `IoSurfaceMemory` is locked for CPU access. `Unlocked` exposes no pixel
  slice. Under `metal`, `render_metal` temporarily unlocks the renderer’s
  exclusive surface, reuses its texture view and relocks after completion.
- `MacWindow::present` swaps layer contents and holds the displaced surface.
  `release_unused` checks held surfaces on pump passes and returns each
  released loan to [display](../../display/intent.md) after locking it again.

## Never
- Never release on layer swap or write to a shown surface. A refresh can
  wake the pump but does not prove the compositor has finished reading.
- AppKit calls belong on the main thread. [CocoaWaker](../waker.rs) enqueues
  a main-queue wake. Return platform observations through `DriverOut`.
- [The renderer](../../../../pixelflow-graphics/src/render/renderer/intent.md)
  selects the storage’s render method. [Metal codegen](../../../../pixelflow-codegen/src/metal/intent.md)
  owns the computation and shader. This host supplies the texture and lifetime.

## Contract
[Exports](mod.rs) include `MetalOps`, `Presentation`, `PlatformMemory` and
[`MacAudioSink`](audio.rs) for AudioQueue. [Launch](../../engine_troupe/launch/macos.rs)
constructs ops and waker. `handle_os` drains the event queue, observes resize,
reclaims surfaces and reports refresh timing to [pacing](../../vsync_actor.rs).

## Enforced by
[Surface tests](surface.rs) check base addresses, pitch and output.
[The main-thread harness](../../../tests/macos_presentation/main.rs) drives
[presentation tests](../../../tests/macos_presentation/macos.rs) against a window
server, including pinned surfaces, resize, release and teardown.

## Behind
As of 2026-12-22 main-thread placement relies on troupe wiring. A failed
`MacWindow::new` prints an error but sends no failure to the engine.
An [audio sink](audio.rs) ends with an error if its queue refuses a buffer, but
a device that only stops asking for them is not noticed. The owner is told of
neither, and needs an observable failed state. A sink reads its device's
latency once, so changing the default output leaves it stale.

## Decided in
[Surface ownership](../../../../docs/runtime/2026-12-11-zero-copy-presentation.md) ·
[Engine mesh](../../../../docs/runtime/pixelflow-runtime-engine-mesh-migration.md) ·
[Module map](../../../../docs/MODULES.md)
