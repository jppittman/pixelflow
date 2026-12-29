# pixelflow-runtime/src/platform

**Is.** The host-specific side of [runtime](../../intent.md) where one target
supplies OS or browser operations, pixel storage and event-loop wakeups.

## Owns
- `application!` gives one Rust function the [native entry point](entry.rs)
  or the [browser reactor export](web/mod.rs).
- [Platform selection](mod.rs) fixes `ActivePlatform`, `PlatformDriver`,
  `PlatformMemory` and `PlatformFrame` for a build. [Graphics](../../../pixelflow-graphics/src/render/color.rs)
  supplies `PlatformPixel`. The [pixel module](../pixel.rs) exposes this
  combination to runtime callers.
- [Linux](linux/intent.md) supplies `LinuxOps` and an X11 allocation.
  [macOS](macos/intent.md) supplies `MetalOps` and IOSurface memory.
  [Browser](web/intent.md) supplies `WebOps` and worker-accessible storage.
- [Native wakers](waker.rs) interrupt the host pump. [Launch](../engine_troupe/launch/intent.md)
  pairs each waker with its ops. [Audio startup](../audio/backend/intent.md)
  reaches the native sink through `NativeAudioSink` or a browser worklet.

## Never
- Keep window loan accounting, stale-generation decisions and frame credit
  in [display](../display/intent.md). Ops place observations in [DriverOut](../display/ops.rs).
  A wakeup conveys readiness without carrying an application message.
- Keep arithmetic, ISA selection and shader generation in
  [codegen](../../../pixelflow-codegen/src/intent.md). Platform memory implements
  the [render target](../../../pixelflow-graphics/src/render/intent.md) contract
  so the same actor can present either CPU pixels or a device submission.

## Contract
[The selected types](mod.rs) wrap `PlatformActor<Ops>` in `DriverActor`.
`PlatformMemory` determines the storage and pitch of each loan. Native
`EventLoopWaker::wake` returns `Result`. Its scheduler adapters report failures.
WASI connects callbacks through the [web session](web/session.rs).

## Enforced by
[Generic actor tests](../../tests/platform_actor_tests.rs) exercise ops without a
window server. [Target checks](../../../scripts/check-cfg-encapsulation.sh)
and [driver coverage](../../../scripts/check-driver-cfg-coverage.sh) guard the
selection boundary. Real host tests live with each target.

## Behind
As of 2026-12-22 ops selection uses `target_os` while native wake implementations
and [the Cocoa alias](../display/drivers/intent.md) also use driver flags.
Check [build selection](../../build.rs), wake paths and exports together when
introducing a target or changing feature combinations.

## Decided in
[Presentation](../../../docs/runtime/2026-12-11-zero-copy-presentation.md) ·
[Driver design](../../../docs/runtime/2026-09-03-wayland-driver.md) ·
[Module map](../../../docs/MODULES.md)
