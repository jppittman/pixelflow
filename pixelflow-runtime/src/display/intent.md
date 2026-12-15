# pixelflow-runtime/src/display

**Is.** This module connects the lattice to the OS window (DENOTATION §5).
The OS reports a drawable extent. The platform allocates frames at that
extent, lends them to the renderer and presents the result. Backends
return observations to the platform actor, which sends them to the engine.

## Owns
- The seam: `PlatformOps` and `DriverOut`/`DriverEmit`, the effects a step returns.
- The adapter `PlatformActor<Ops>`, the only holder of the engine handle here and
  so the only place a `DriverEmit` becomes a send; `DriverActor<P>` is the troupe's
  `[main]` actor.
- `PlatformCore` composes pacing and buffer ownership. `VsyncCore` consumes
  `DriverOut.refresh` observations, commands and render feedback. It can
  grant one request per refresh, subject to the frame limit and available credit.
- Each `SurfaceChanged` retires the previous generation immediately. Every
  geometry event reaches the app in order. At `EndBatch`, outstanding demand
  for a nonempty drawable materializes one pool of `PlatformOps::FRAMES`
  buffers at the latest size. Frame requests sample geometry and generation
  together so a late scene cannot bind to a replacement pool.
- The message vocabulary (`Display{Data,Control,Mgmt,Event}`, `Window`, `Surface`).

## Never
- No Cocoa, X11 or `unsafe` in this directory; the OS is reached only through a
  `PlatformOps` impl in `platform/` or `drivers/`.
- A `PlatformOps` method holds no engine handle and sends nothing: it pushes into
  the `&mut DriverOut` it is given, so it runs with no engine or scheduler.
- A backend never sees `DisplayMgmt::RequestWindow`. It allocates frame memory when
  the keeper asks (`PlatformOps::allocate`) and decides nothing about how many
  frames exist or who holds them.
- No platform `#[cfg]` on an item: `use_*_display` gates only `mod` and one-line
  `pub use` in `mod.rs` and `drivers/mod.rs`.
- No ignored send: `PlatformActor` panics, naming the send, if the engine refuses it.

## Contract
`mod.rs` is the module list and re-exports (`DriverActor`, `DisplayEvent`, `Platform`,
the active `*DisplayDriver`); it declares no trait. `ops.rs`: `PlatformOps`,
`DriverOut`, `DriverEmit`; `PlatformOps::allocate` returns a `PlatformFrame`.
`platform.rs`: `Platform` (an actor marker), `PlatformActor`.
`driver.rs`: `DriverActor`. `window_keeper.rs`: `WindowKeeper`, `Presented`,
`WindowKeeper::new(frames)`; `surface_changed` takes the surface and an allocator,
called `frames` times.
`messages.rs`: the vocabulary. `MetalOps` and `LinuxOps` live in `platform/`.

## Enforced by
- `DriverOut` carries the effects of a `PlatformOps` step. `Window` moves by
  value (one holder). `Presented` is `#[must_use]` and names the superseded case.
  The keeper checks the size of each new pool.
- desloppify `effects-are-returned` (cites `DriverOut`).
- `pixelflow-runtime/tests/platform_actor_tests.rs` (delegation through a mock
  `PlatformOps`; a backend emitting with no engine; `n` frames allocated through the
  ops per surface change, for n = 1, 2, 3) and the unit tests in `window_keeper.rs`,
  each for n = 1, 2, 3 (`n` distinct frames lent, then none; a waiting request granted
  on release; a resize supersedes every old frame wherever it is; n = 1 is the single
  buffer; a point-extent frame refused).
- `tests/macos_presentation/` drives `MetalOps` and a `WindowKeeper` together against a
  window server: three frames lent, a held frame given back once, nothing leaked by resizes.
- `scripts/check-cfg-encapsulation.sh` (no baseline entry here);
  `scripts/check-driver-cfg-coverage.sh` (each `use_*_display` has a CI job or gap).

## Behind
- The seam is not in `mod.rs` (2026-10-15): `PlatformOps` is in `ops.rs`, `Platform`
  in `platform.rs`, and `mod.rs`'s doc still describes a `DisplayDriver`. The
  behavioral-contracts skill names it; no Linear issue or plan closes it.
- `driver.rs` still holds the deprecated `DisplayDriver` trait; only
  `drivers/web/mod.rs` implements it, sending `EngineData::PresentComplete`, which no
  longer exists. The web driver does not build (no wasm32 JIT backend); untracked.
- `messages.rs` still documents a `PresentComplete` return; `Present` is the return
  under the pull protocol (mesh-migration design §8).
- `drivers::MetalDisplayDriver` and `platform::PlatformDriver` are the same type on macOS.

## Decided in
`docs/runtime/pixelflow-runtime-engine-mesh-migration.md` (Draft 2026-07-25): §5.1
the send leaves the ops, §7.1 `Window::tear`, §8 the pull protocol;
`docs/runtime/2026-12-11-zero-copy-presentation.md` §3.5 (the platform allocates, the
keeper decides), §4 (a frame shown while the next is drawn);
`docs/runtime/2026-09-03-wayland-driver.md`.
