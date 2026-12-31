# One run queue

**Status:** Current for the queue and its mailboxes, and for glyph tiles. The rest of the migration
below has not started.

Every actor in the process shares one queue, `RunQueue::shared()`, with a worker for each core.
The [README](../../actor-scheduler/README.md#run-queue) describes the queue. This page says what
an actor must do to live on it, and what stays off it.

## What a mailbox promises

1. **Its actor is static.** It is a `Handler`, so `self` is shared and never changes. State
   arrives in the message and leaves in what the handler returns. `Stateful` keeps it in the
   mailbox in between. A `Cell` in `self` is a cache of something referentially transparent.
2. **It does not send.** It returns an output word and a `Wiring` delivers it with `send_port`.
   `ActorHandle::send` and `GreenSender::send` wait for room, so they are for threads. On a
   worker they can wait for a mailbox that only this worker would have run.
3. **It does not wait.** No `recv`, `join`, sleep or poll of a descriptor. To use another
   actor's result, it sends a message and returns. The result arrives as another message.

A thread of its own is for an actor that breaks the third promise: the platform's main thread,
the PTY reader and writer, and audio devices. Its decisions are still a static handler. Its
sends may wait.

## How a mailbox leaves

`Place::start` and `MailboxBuilder::start` return a `Seat`. Dropping it evicts the mailbox, as
does `Message::Shutdown`. `Seat::keep` leaves the mailbox until its senders are gone. Two
mailboxes that send to each other keep each other alive, so somebody must hold the seat of one.

## Cycles

Two actors that can each wait for room at the other can stop each other for good. The edges that
can fill must form a DAG. An edge that closes a cycle has a bound its ring cannot exceed, and the
wiring says what the bound is.

## Drawing in bands

Nobody waits for a frame. The renderer is a mailbox, and so is each of its helpers.

1. A render request reaches the renderer with its scene, its frame and its `meta`. The renderer
   puts them in a pass and sends each helper a ticket for it. Then its turn is over.
2. A helper draws one band a turn. It claims the next band from the pass, draws it, and goes to
   the back of the queue. Between bands the worker runs whoever else is ready, so a key press
   gets in during a frame.
3. A helper that finds no band left gives up its ticket. The last ticket given up owns the pass
   again. That helper takes the frame out and sends it to the renderer.
4. The renderer sends the response to whoever asked.

The pass owns everything its bands touch, so it borrows from nobody's stack and nothing has to
join. The frame comes back whatever happened to the request: a paused renderer returns it undrawn.

A frame drawn by a device is not a pass. If submitting it waits for the device, that wait belongs
on a thread of its own, never on a worker.

## Tables fill on demand

An actor does not bake. It says what it wants drawn, and the bands that need a sample compute it.

- **Glyphs.** The terminal gives each new character a slot in the atlas and records which glyph
  belongs there. It bakes nothing. Before a band samples its cells, it fills the slots those
  cells name that are still empty.
- **Nobody waits for a tile.** A tile is empty, started or ready. Whoever needs a tile that
  another worker has started computes it as well. Both write the same samples, and only a ready
  tile is read. The [tile protocol](../../pixelflow-core/src/lattice/manifold/cache/tiles.rs)
  says why that is safe.
- **Nor for a program.** Two workers that need the same program at once each compile it. The
  [code cache](../../pixelflow-codegen/src/jit_cache.rs) and the
  [graph cache](../../pixelflow-search/src/runtime.rs) keep the first result, and hold no lock
  while they compute one. A kernel with named parts still optimizes them on scoped threads that
  its caller joins. A glyph has none. A worker must not compile one that does until that
  [fan-out](../../pixelflow-search/src/runtime.rs) is gone.
- **A frame keeps its atlas.** Growing the atlas makes a new one. Frames in flight keep theirs.

`Lattice::bake`, `Lattice::collapse` and `Scene::render` are functions. They compute on the
thread that calls them and use no other. Tests, tools and start-up call them. A handler does not.

## What this replaces

| Was | Becomes |
|---|---|
| A pool of raster threads for each rendering thread | Band messages on the shared queue |
| Threads that a large bake borrows, and scoped threads that fill captured tables | The calling thread |
| Glyphs baked inside the terminal's handler | Tiles filled by the bands that need them |
| A renderer thread, and a thread forwarding its replies | A mailbox wired to the coordinator |
| The engine's thread | A mailbox |
| The PTY parser's thread | A mailbox |
| The terminal's thread | A mailbox |
