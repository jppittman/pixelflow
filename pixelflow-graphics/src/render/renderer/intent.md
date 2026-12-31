# pixelflow-graphics/src/render/renderer

**Is.** The [render](../intent.md) mailboxes that take a scene, a frame and opaque
metadata, and return the frame and metadata.

## Owns
- [The renderer](actor.rs) handles drawing, pause, resume, thread count and
  configuration queries. It holds nothing but its helper count: its state arrives
  with each message and leaves with the output. It draws nothing itself. It gives
  each request to its helpers, or to the device of the frame's memory.
- [A helper](actor.rs) draws one band a turn. The last mailbox takes tickets in
  and answers. No edge between them that can wait for room closes a cycle.
- [The pass](pass.rs) owns a frame while helpers draw it. Its one unsafe block
  turns a claimed band into a mutable slice, and argues why no two overlap.
- [Messages](messages.rs) place draws on Data, playback changes on Control and
  configuration on Management. A thread count is at least one.

## Never
- Do not wait for a frame. The [run queue contract](../../../../docs/runtime/2026-12-24-one-run-queue.md#drawing-in-bands)
  says how one is drawn without that. Only a device is waited for, on a thread
  that exists only for frame memory that has one.
- Do not inspect `Meta`. [The coordinator](../../../../pixelflow-runtime/src/render_coordinator.rs)
  uses it to associate a frame with the window that lent it.
- Do not inspect a kernel, choose a pixel format or present a frame.
  [The scene](../scene.rs) says what its bands are and draws one.
  [Platform storage](../../../../pixelflow-runtime/src/platform/intent.md)
  says which scenes its device draws.

## Contract
- [`start`](mod.rs) is the one way to start a renderer. It takes the queue, the
  thread count and where answers go, and returns a handle and a seat. Dropping
  either leaves no mailbox behind.
- A response carries the frame whether it was drawn or not. `render_time` is
  `None` for a paused draw. Frames can overtake each other.
- Steady drawing allocates nothing. Passes are used again.
- A panic while drawing closes the answer channel. It never returns the frame.

## Enforced by
[Tests](tests.rs) cover metadata, borrowed memory, empty frames, pause, thread
limits, turns between bands, full rings, renderers sharing a queue, eviction in
the middle of a frame and behind a full ring, panicking bands and a stand-in device.
[Runtime integration](../../../../pixelflow-runtime/src/coordinator_node.rs)
checks the request and return path through the coordinator.

## Behind
As of December 2026 a frame gets a fixed number of tickets, whatever its size,
so a frame of a few cheap bands still wakes every helper it has a band for.

## Decided in
[One run queue](../../../../docs/runtime/2026-12-24-one-run-queue.md) ·
[Launch boundary](../../../../pixelflow-runtime/src/engine_troupe/launch/intent.md) ·
[Module map](../../../../docs/MODULES.md)
