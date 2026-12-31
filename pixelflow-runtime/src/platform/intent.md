# pixelflow-runtime/src/platform

**Is.** The host-specific side of [runtime](../../intent.md) where one target
supplies OS or browser operations, pixel storage and event-loop wakeups.

## Owns
- [Platform selection](mod.rs) fixes `PlatformMemory` and `PlatformFrame` for a build. [Graphics](../../../pixelflow-graphics/src/render/color.rs)
  supplies `PlatformPixel`. The [pixel module](../pixel.rs) exposes this
  combination to runtime callers.
- [Linux](linux/intent.md) supplies `LinuxOps` and an X11 allocation.
  [macOS](macos/intent.md) supplies `MetalOps` and IOSurface memory.
  [Browser](web/intent.md) supplies `WebOps` and worker-accessible storage.
- [X11](linux/waker.rs) and [Cocoa](macos/waker.rs) wakers end a pump that waits. [Launch](../engine_troupe/launch/intent.md)
  pairs each waker with its ops. [Audio sinks](../audio/backend/intent.md)
  open on a `CreateSink` message, as windows do on `Create`.

## Never
- Keep window loan accounting, stale-generation decisions and frame credit
  in [display](../display/intent.md). Ops place observations in [DriverOut](../display/ops.rs).
  A wakeup conveys readiness without carrying an application message.
- Keep arithmetic, ISA selection and shader generation in
  [codegen](../../../pixelflow/src/codegen/intent.md). Platform memory lends the renderer a mutable pixel slice.

## Contract
`PlatformMemory` determines the storage and pitch of each loan. A native
`WakeHandler` leaves an event the loop reads even if it was not waiting yet.
WASI connects callbacks through the [web session](web/session.rs).

## Enforced by
[Driver tests](../display/driver.rs) exercise ops without a
window server. [Target checks](../../../scripts/check-cfg-encapsulation.sh)
and [driver coverage](../../../scripts/check-driver-cfg-coverage.sh) guard the
selection boundary. Real host tests live with each target.

## Behind
As of 2026-12-22 ops selection uses `target_os` while native wake implementations
also use driver flags.
Check [build selection](../../build.rs), wake paths and exports together when
introducing a target or changing feature combinations.

## Decided in
[Presentation](../../../docs/runtime/2026-12-11-zero-copy-presentation.md) ·
[Driver design](../../../docs/runtime/2026-09-03-wayland-driver.md) ·
[Module map](../../../docs/MODULES.md)
