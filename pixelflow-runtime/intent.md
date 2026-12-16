# pixelflow-runtime

**Is.** The platform end of the pull: it holds the OS window, takes the lattice's
extent from the OS (a frame request captures size and generation, DENOTATION §5),
lends the frame a `collapse` writes into, and shows the result. It carries no
language: it is the actors, threads and drivers around a collapse.

## Browser

The [browser host](web/README.md) drives [WebOps](src/platform/web.rs) from
callbacks. The [session](src/platform/web/session.rs) retains the last scene
for renderer changes. The [worklet](src/audio/backend/worklet.rs) pulls the
Rust mixer at device rate. [Foldlight](examples/foldlight/web/README.md)
exercises both renderers and separate music and effect windows.

## Owns
- Audio output. `AudioScene` binds sounds and creates independent `AudioWindow` ports.
  It can also reserve a pool for driver-managed window creation and destruction.
  The device clock maps each field's time domain to a half-open sample range.
  `AudioTarget` samples the latest presentation on each window at the device rate.
  A cue owns a dedicated window. An overlay applies its gain to the accumulated
  mix in window creation order, then adds the cue at its own level.
  With `audio`, `EngineTroupe::play_with_audio` owns the CPAL stream.
- The windowing platform: `PlatformOps` behind `PlatformActor`, `ActivePlatform`,
  the event loop, and the OS's pixel format (`PlatformPixel`). The driver is the
  troupe's `[main]` actor, so it runs on the thread that built the `Troupe`.
- `platform::PlatformPixel` re-exports the graphics framebuffer format;
  `platform::PlatformMemory` is where a frame's pixels live, chosen per OS beside it;
  `PlatformFrame` is the two together. `pixel` re-exports all three;
  `testing::frame` makes one with no platform running.
- The frame pool and pacing policy. On the first loan after a surface change
  `PlatformActor` asks the driver to allocate `PlatformOps::FRAMES` buffers. Its
  [`PlatformCore`](src/display/platform.rs) composes the `WindowKeeper`
  and `VsyncCore` transducers. Native refresh events drive pacing.
- The engine's wiring, including the driver on the main thread, the engine,
  the hosted render coordinator and the renderer.
- Input vocabulary (`KeySymbol`, `Modifiers`), application registration
  (`register` for an external `Application`, `register_transducer` for an
  inline machine), and the first `isa::detect()` call (`Troupe::with_config`).

## Never
- No terminal logic (PTY, ANSI, cell) and no dependency on `core-term`.
- No SIMD, lane or width. PixelFlow core compiles the kernels.
- No compilation, allocation or blocking waits while filling an audio block.
- No Cocoa or X11 call outside `platform/`; Cocoa only on the main thread.
- No per-frame heap allocation: the buffer is recycled by hand-back.
- No decision in a handler: a pure core (`EngineCore`, `VsyncCore`, `CoordinatorCore`,
  `RenderCoordinator`) returns what to emit; the adapter sends.
- No message on the wrong lane, no send result ignored: bulk data rides Data;
  input, resize and close ride Control or Management.
- No platform `#[cfg]` on an item in a platform-agnostic file.

## Contract
`src/lib.rs` re-exports `api::public::*`, `RuntimeError`, `EngineConfig`,
`WindowConfig`, `actor_scheduler` as `actor`, `Troupe` as `EngineTroupe`;
`engine_troupe.rs` is the bootstrap; `engine_core.rs`, `coordinator_node.rs`,
`render_coordinator.rs`, `vsync_actor.rs` are the pure cores and their nodes;
`build.rs` picks the driver cfg (`use_cocoa_display`, `use_x11_display`,
`use_web_display`), links X11 and Xext for the X11 driver (a missing one fails the
build), and sets `x11_display_tests` when `PIXELFLOW_X11_DISPLAY_TESTS` is set; `api/`, `display/`, `platform/`, `testing/` have their own `intent.md`.

## Enforced by
- `scripts/check-cfg-encapsulation.sh` (job `cfg-encapsulation`), baselined in
  `scripts/cfg_encapsulation_baseline.txt`; a new violation fails.
- `scripts/check-driver-cfg-coverage.sh`: every `use_*_display` cfg is built by a
  CI job or tracked as a known gap; `scripts/check-wasm-status.sh` holds the web
  driver's failure at its baseline.
- desloppify `actor-lane-choice`, `per-frame-allocation`, `no-terminal-logic-in-pixelflow`.
- CI job `x11-display` runs the X11 backend against Xvfb, with and without MIT-SHM.
- `tests/target_topology.rs` (the mesh's edges, via `Topology`),
  `tests/platform_actor_tests.rs` (`PlatformActor` over a mock `PlatformOps`).

## Behind
- `EngineHandler` still relays app input to the coordinator; the mediator is not
  yet a mesh (mesh-migration design, Draft 2026-07-25, §8).
- `traits.rs` holds an `EngineEvent` nothing imports, shadowing
  `api::public::EngineEvent`.

## Decided in
`docs/runtime/pixelflow-runtime-engine-mesh-migration.md`,
`docs/runtime/actor-scheduler-mealy-transducer.md`,
`docs/codegen/2026-09-22-the-isa-is-decided-at-startup.md`; CLAUDE.md "Platform Notes".
