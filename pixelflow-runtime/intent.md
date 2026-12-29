# pixelflow-runtime

**Is.** The application and host end of a pull, where a display refresh asks
for a frame or a device clock asks for the next interval of audio.

## Owns
- [EngineTroupe](src/engine_troupe.rs) wires the engine, main driver, hosted
  coordinator and [renderer](../pixelflow-graphics/src/render/renderer/intent.md).
  [Launch](src/engine_troupe/launch/intent.md) chooses the waker, platform ops
  and completion route. [The API](src/api/intent.md) supports external apps
  and inline transducers, including a projection of Tab navigation policy.
- [EngineCore](src/engine_core.rs) translates events and frame replies.
  [The coordinator](src/render_coordinator.rs) matches a pending scene to a
  drawable loan. [Its node](src/coordinator_node.rs) delivers requests and
  completions. [Display](src/display/intent.md) owns pacing, generations and pools.
- [Platform](src/platform/intent.md) selects drawable storage, OS input and
  presentation for [Linux](src/platform/linux/intent.md), [macOS](src/platform/macos/intent.md)
  or the [browser](src/platform/web/intent.md). [Build configuration](build.rs)
  emits driver flags and checks X11 libraries.
- [AudioScene](src/audio.rs) binds sounds, independent windows, cues and overlays.
  [Audio adapters](src/audio/backend/intent.md) link prepared programs to
  native sinks or a browser worklet. Audio runs on its own sample clock.
  [Sampled windows](src/audio/sampled.rs) accept complete finite lattices after startup.
  Row and phase follow from the device interval and presentation origin.

## Never
- The application owns game and terminal state. [Graphics](../pixelflow-graphics/intent.md)
  owns colour and packing. [Core](../pixelflow-core/src/lattice/intent.md)
  prepares lattice demands. [Codegen](../pixelflow-codegen/src/intent.md)
  owns machine and shader generation, including WebGPU.
- Keep input and refresh handling independent of per-pixel work. Return a
  pacing token even on a skipped request. Never present a stale generation.

## Contract
[Root exports](src/lib.rs) include the public API, `RuntimeError`, `EngineConfig`,
`WindowConfig`, `actor` and `EngineTroupe`. Construct with `with_config`, obtain
`engine_handle`, register an application and call `play` or `play_with_audio`.
See [Foldlight native](examples/foldlight/native/intent.md) and
[Foldlight web](examples/foldlight/web/intent.md) for the two startup sequences.

## Enforced by
[Topology tests](tests/target_topology.rs) model the actor graph.
[Platform tests](tests/platform_actor_tests.rs) check demand and loan order.
[Fixtures](src/testing/intent.md) use actual frame types.
[Platform checks](../scripts/check-cfg-encapsulation.sh) guard target boundaries.

## Behind
As of 2026-12-22 [traits](src/traits.rs) defines a second `EngineEvent`.
The engine still relays application submissions while completions travel
directly to the coordinator. The migration plan describes the intended graph.

## Decided in
[Engine mesh](../docs/runtime/pixelflow-runtime-engine-mesh-migration.md) ·
[Zero-copy presentation](../docs/runtime/2026-12-11-zero-copy-presentation.md) ·
[Module map](../docs/MODULES.md)
