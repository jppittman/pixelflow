# pixelflow-runtime/src/testing

**Is.** A set of fixtures that let tests exercise [runtime](../../intent.md)
message and frame contracts without launching a live window.

## Owns
- [Frame construction](frame.rs) asks `TestMemory::with_extent` for storage
  and its actual pitch, then calls `PlatformFrame::from_memory`. [Platform](../platform/intent.md)
  supplies implementations for [X11](../platform/linux/memory.rs),
  [macOS](../platform/macos/surface.rs) and [WASI](../platform/web/mod.rs).
- [Constant scenes](scene.rs) build normalized channels and use the
  [graphics packer](../../../pixelflow-graphics/src/render/intent.md) to prepare
  a real CPU scene at the requested extent.
- [MockEngine](mock_engine.rs) runs a recording actor on its own thread.
  `ReceivedMessage` preserves the [engine lane](../api/intent.md) and payload.

## Never
- Do not treat fixture storage as proof of compositor ownership or completion.
  Exercise that behavior through the [display contract](../display/intent.md)
  and real platform tests.
- Keep the same memory, packing and lane types as production. A fixture
  cannot define a second semantics for a submitted scene.

## Contract
[Exports](mod.rs) include `frame`, `TestMemory`, `constant_scene`, `black_scene`
and `MockEngine`. `take_handle` transfers one producer exactly once. `messages`
locks the recording. The message enum lives under `mock_engine`.

## Enforced by
[Engine tests](../engine_core.rs), [keeper tests](../display/window_keeper.rs)
and [coordinator tests](../render_coordinator.rs) use real geometry and scene
values. [Platform actor tests](../../tests/platform_actor_tests.rs) inject
`PlatformOps` directly to observe allocation and delivery order.

## Behind
As of 2026-12-22 [the crate root](../lib.rs) ships these fixtures publicly.
No in-tree test constructs `MockEngine` and it retains an unjoined thread.
`constant_scene` repeats [`constant_platform_scene`](../../../pixelflow-graphics/src/render/scene.rs).
Check external users before narrowing exports. The [macOS test](../../tests/macos_integration_tests.rs)
records why the old recorder setup did not exercise actual presentation.

## Decided in
[What tests observe](../../../docs/process/2026-10-13-tests-check-the-as-if-contract.md) ·
[Presentation](../../../docs/runtime/2026-12-11-zero-copy-presentation.md) ·
[Module map](../../../docs/MODULES.md)
