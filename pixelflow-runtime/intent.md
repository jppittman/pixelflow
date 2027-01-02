# pixelflow-runtime

**Is.** The application and host end of a pull, where a display refresh asks
for a frame or a device clock asks for the next interval of audio.

## Owns
- [EngineTroupe](src/engine_troupe.rs) wires two engine mailboxes, the
  coordinator, the main driver and [renderer](../pixelflow-graphics/src/render/renderer/intent.md).
  [Launch](src/engine_troupe/launch/intent.md) chooses the waker, platform ops
  and event loop. [The API](src/api/intent.md) supports external apps
  and inline transducers, including a projection of Tab navigation policy.
- [EngineCore](src/engine_core.rs) translates events and frame replies.
  [Its mailboxes](src/engine_node.rs) hold an inline app and deliver what it returns.
  [DriverLine](src/driver_line.rs) stops the driver when a mailbox dies.
  [The coordinator](src/render_coordinator.rs) matches a pending scene to a
  drawable loan. [Its node](src/coordinator_node.rs) delivers requests and
  completions. [Display](src/display/intent.md) owns pacing, generations and pools.
- [Platform](src/platform/intent.md) selects drawable storage, OS input and
  presentation for [Linux](src/platform/linux/intent.md), [macOS](src/platform/macos/intent.md)
  or the [browser](src/platform/web/intent.md). [Build configuration](build.rs)
  emits driver flags and checks X11 libraries.
- [AudioScene](src/audio.rs) is one kernel and the [starts](src/audio/start.rs) it reads.
  [Audio adapters](src/audio/backend/intent.md) link prepared programs to
  native sinks or a browser worklet. Audio runs on its own sample clock.
  [Sampled windows](src/audio/sampled.rs) accept complete finite lattices after startup.
  Row and phase follow from the device interval and presentation origin.

## Never
- The application owns game and terminal state. [Graphics](../pixelflow-graphics/intent.md)
  owns colour and packing. [Core](../pixelflow/src/lattice/intent.md)
  prepares lattice demands. [Codegen](../pixelflow/src/codegen/intent.md)
  owns machine and shader generation, including WebGPU.
- Keep input and refresh handling independent of per-pixel work. Only the driver
  has a thread, and only a thread may wait for room to send. Return a
  pacing token even on a skipped request. Never present a stale generation.

## Contract
[Root exports](src/lib.rs) include the public API, `RuntimeError`, `EngineConfig`,
`WindowConfig`, `actor` and `EngineTroupe`. Construct with `with_config`, obtain
`engine_handle`, register an application and call `play`.
`play` fails if an actor or the application died before anyone quit.
See [Foldlight native](examples/foldlight/native/intent.md) and
[Foldlight web](examples/foldlight/web/intent.md) for the two startup sequences.

## Enforced by
[Topology tests](tests/target_topology.rs) model the actor graph.
[Whole runs](src/engine_troupe/tests.rs) check every way to stop.
[Platform tests](tests/platform_actor_tests.rs) check demand and loan order.
[Fixtures](src/testing/intent.md) use actual frame types.
[Platform checks](../scripts/check-cfg-encapsulation.sh) guard target boundaries.
`scripts/check-pixelflow-exports.sh` guards the crate root and `api` module
against new leaks; remaining internal exports in
[pixelflow_exports_exceptions.txt](../scripts/pixelflow_exports_exceptions.txt)
only shrink.

## Behind
As of 2026-12-22 [traits](src/traits.rs) defines a second `EngineEvent`.
`audio` (`AudioScene`, `Start`), `AudioDevice`, `SinkDescriptor`, `api::private`,
and the internal modules (`display`, `pixel`, `platform`, `render_coordinator`,
`testing`, `traits`, `vsync_actor`) remain public as shrink-only exceptions in
[pixelflow_exports_exceptions.txt](../scripts/pixelflow_exports_exceptions.txt);
audio controls belong in the message/event protocol rather than a separate public
module surface.

## Decided in
[One run queue](../docs/runtime/2026-12-24-one-run-queue.md) ·
[Engine mesh](../docs/runtime/pixelflow-runtime-engine-mesh-migration.md) ·
[Zero-copy presentation](../docs/runtime/2026-12-11-zero-copy-presentation.md) ·
[Module map](../docs/MODULES.md)
