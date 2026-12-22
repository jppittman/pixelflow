# pixelflow-runtime/src/api

**Is.** The message and registration contract between an application and
[the runtime](../../intent.md), including the identity of each requested frame.

## Owns
- [Public messages](public.rs) separate window lifecycle and scale changes
  (Control), keys, pointer, paste and focus (Management), and frame requests
  (Data). `RequestFrame` carries timing and a [FrameTarget](../display/messages.rs)
  combining logical and physical geometry with the pool generation.
- [Engine messages](private.rs) connect engine, driver and coordinator. This
  includes `EngineData`, `EngineControl`, `GreenReadyBundle`, producer handles,
  scheduler construction and the display event queue sizes.
- Registration consumes `UnregisteredEngineHandle`. Both paths send registration
  before `CreateWindow` and return an `EngineHandle` only after both sends succeed.

## Never
- Never infer target identity from width and height. A replacement pool can
  have the same dimensions. [Display](../display/intent.md) owns generations.
- Application code supplies a compiled [scene](../../../pixelflow-graphics/src/render/intent.md).
  No shader compilation, coordinate mapping or OS event decoding belongs here.
- Inline applications may only produce a scene in response to a frame request.
  Propagate registration and delivery errors to the caller.

## Contract
- [Modules](mod.rs) are re-exported selectively at the [crate root](../lib.rs).
  `register` takes an external `Application`. `register_transducer` takes an
  `EngineEvent -> Option<Scene>` machine hosted on the engine thread.
- [EngineHandler](../engine_troupe.rs) pairs inline output with the request’s
  target as `AppData::RenderFrame` or `Skipped`. External callers also have
  `RenderSurface`, which omits the generation. [EngineCore](../engine_core.rs)
  returns the pacing token for all three. `Skipped` submits no scene.
- `AppManagement` carries configuration, window, clipboard and quit commands.
  `Application::send` reports `RuntimeError`. `EngineHandle::send` returns the
  actor scheduler’s `SendError`.

## Enforced by
[Lane tests](../../tests/application_send_tests.rs) check event dispatch.
[Core tests](../engine_core.rs) check skips and submissions. [Coordinator tests](../render_coordinator.rs)
reject stale scenes even on same-size replacement.

## Behind
As of 2026-12-22 `private` is public and the [terminal](../../../core-term/src/terminal_app.rs)
uses its types. `DriverCommand` persists in [the legacy driver trait](../display/driver.rs).
The `Skipped` comment suggests a blank presentation that the core never requests.

## Decided in
[Engine mesh](../../../docs/runtime/pixelflow-runtime-engine-mesh-migration.md) ·
[Actor model](../../../docs/runtime/actor-scheduler-mealy-transducer.md) ·
[Module map](../../../docs/MODULES.md)
