# pixelflow-runtime/src/api

**Is.** The message and registration contract between an application and
[the runtime](../../intent.md), including the identity of each requested frame.

## Owns
- [Public messages](public.rs) separate window lifecycle and scale changes
  (Control), keys, pointer, paste and focus (Management), and frame requests
  (Data). `RequestFrame` carries timing and a [FrameTarget](../display/messages.rs)
  combining logical and physical geometry with the pool generation.
- [Engine messages](private.rs) connect engine, driver and coordinator. This
  includes `EngineData`, `EngineControl`, producer handles and
  scheduler construction.
- Registration consumes `UnregisteredEngineHandle`. Both paths start the
  mailbox that hears the driver, ask for the window and return an `EngineHandle`.

## Never
- Never infer target identity from width and height. A replacement pool can
  have the same dimensions. [Display](../display/intent.md) owns generations.
- Application code supplies a compiled [scene](../../../pixelflow-graphics/src/render/intent.md).
  No shader compilation, coordinate mapping or OS event decoding belongs here.
- Inline applications may only produce a scene in response to a frame request.
  Propagate registration and delivery errors to the caller.

## Contract
- [Modules](mod.rs) are re-exported selectively at the [crate root](../lib.rs).
  `register` takes a `PortTarget<EngineEvent>`, which hands back an event
  it has no room for. `register_transducer` takes an
  `EngineEvent -> Option<Scene>` machine that lives in the engine’s mailbox.
- [The mailbox](../engine_node.rs) pairs inline output with the request’s
  target as `AppData::RenderFrame` or `Skipped`. External callers also have
  `RenderSurface`, which omits the generation. [EngineCore](../engine_core.rs)
  returns the pacing token for all three. `Skipped` submits no scene.
- `AppManagement` carries window, clipboard and quit commands.
  `EngineHandle::send` returns the
  actor scheduler’s `SendError`.

## Enforced by
[Lane tests](../../tests/application_send_tests.rs) check event dispatch
and refusal.
[Core tests](../engine_core.rs) check skips and submissions. [Coordinator tests](../render_coordinator.rs)
reject stale scenes even on same-size replacement.

## Behind
As of 2026-12-22 `private` is public and the [terminal](../../../core-term/src/terminal_app.rs)
uses its types (tracked as a shrink-only exception in
[pixelflow_exports_exceptions.txt](../../../scripts/pixelflow_exports_exceptions.txt)).
The `Skipped` comment suggests a blank presentation that the core never requests.

## Decided in
[Engine mesh](../../../docs/runtime/pixelflow-runtime-engine-mesh-migration.md) ·
[Actor model](../../../docs/runtime/actor-scheduler-mealy-transducer.md) ·
[Module map](../../../docs/MODULES.md)
