# pixelflow-runtime/src/display/drivers

**Is.** The [display](../intent.md) module that exposes a named macOS driver
type when the build selects Cocoa.

## Owns
- [Module selection](mod.rs) gates the [MetalDisplayDriver alias](metal.rs)
  on `use_cocoa_display`, set by [the build script](../../../build.rs).
  [The parent](../mod.rs) re-exports the same alias.
- The name expands to `DriverActor<PlatformActor<MetalOps>>`.
  [DriverActor](../driver.rs) delegates on the main thread.
  [PlatformActor](../platform.rs) connects platform effects to the engine.
  [MetalOps](../../platform/macos/intent.md) performs host operations.

## Never
- No driver state, OS call, shader selection or message handling in an alias.
  `MetalDisplayDriver` names the window driver even for CPU-rendered scenes.
  [Metal codegen](../../../../pixelflow-codegen/src/metal/intent.md) is a separate
  computation backend.
- A new driver implements [PlatformOps](../ops.rs) and uses the common keeper
  and pacing logic. Keep target selection in module declarations and exports.

## Contract
The only live export here is `MetalDisplayDriver`. [Platform selection](../../platform/intent.md)
provides `ActivePlatform` and `PlatformDriver` for the engine, including
[Linux](../../platform/linux/intent.md) and [WASI](../../platform/web/intent.md).
[Launch](../../engine_troupe/launch/intent.md) constructs the corresponding ops.

## Enforced by
The `PlatformOps` bound is checked by the type system.
[Driver coverage](../../../../scripts/check-driver-cfg-coverage.sh) tracks build flags.
[Platform tests](../../../tests/platform_actor_tests.rs) exercise the generic actor.
[macOS presentation](../../../tests/macos_presentation/macos.rs) exercises the ops.

## Behind
As of 2026-12-22 `platform::PlatformDriver` expands to the same type on macOS.
The commented X11 exports do not declare a Linux driver. Check downstream
imports and driver-flag coverage before collapsing the duplicate aliases.

## Decided in
[Driver seam](../../../../docs/runtime/2026-09-03-wayland-driver.md) ·
[Engine mesh](../../../../docs/runtime/pixelflow-runtime-engine-mesh-migration.md) ·
[Module map](../../../../docs/MODULES.md)
