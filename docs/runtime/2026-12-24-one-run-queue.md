# One run queue

**Status:** Current. Any thread may still draw a frame by itself, by calling `Scene::render`.

Every actor in the process shares one queue, `RunQueue::shared()`, with a worker for each core.
The [README](../../actor-scheduler/README.md#run-queue) describes the queue. This page says what
an actor must do to live on it, and what stays off it.

## What a mailbox promises

1. **Its actor is static.** It is a `Handler`, so `self` is shared and never changes. State
   arrives in the message and leaves in what the handler returns. `Stateful` keeps it in the
   mailbox in between. A `Cell` in `self` is a cache of something referentially transparent.
2. **It does not send.** It returns an output word and a `Wiring` delivers it with `send_port`.
   `ActorHandle::send` waits for room, so it is for threads. On a
   worker it can wait for a mailbox that only this worker would have run.
3. **It does not wait.** No `recv`, `join`, sleep or poll of a descriptor. To use another
   actor's result, it sends a message and returns. The result arrives as another message.
4. **It yields.** One turn does a bounded amount. An actor with more to do returns a message to
   itself, which it gets after everybody who is waiting now.

A thread of its own is for an actor that breaks the third promise: the platform's main thread
and audio devices. Its decisions are still a static handler. Its
sends may wait.

Anybody may wake a mailbox, including a browser's main thread, which traps if it blocks. So a
thread that is not a worker never blocks on the queue's lock. It polls the lock, which is held for
a few loads and stores.

## How a mailbox leaves

`Place::start` and `MailboxBuilder::start` return a `Seat`. Dropping it evicts the mailbox, as
does `Message::Shutdown`. `Seat::keep` leaves the mailbox until its senders are gone. Two
mailboxes that send to each other keep each other alive, so somebody must hold the seat of one.

The queue drops a mailbox whose actor panics and goes on. Its peers find its channels closed.
Whoever needs that peer must treat this as an error, or a frame disappears without a word.

### How the engine stops

The driver stops when it is told to quit, or when a mailbox that sends to it is dropped without
being told to leave. Either way `play` then evicts both engine mailboxes. The coordinator leaves
once neither can send to it, and the renderer leaves with the coordinator, after the frame it is
drawing. `play` returns when the last mailbox of all these has left, so nothing of the engine is
on the queue then. It returns an error unless somebody quit.

One kind of failed run ends sooner. If a render helper panics, `play` does not wait for the other
helpers, which leave after the frame they are drawing.

A browser page may not wait. There `play` has already returned, the same steps happen in the
callback that sees the driver stop, and the page then stops the workers.

## Cycles

Two actors that can each wait for room at the other can stop each other for good. The edges that
can fill must form a DAG. An edge that closes a cycle has a bound its ring cannot exceed, and the
wiring says what the bound is.

### The engine's cycles

```text
driver ──▶ events ──▶ application ──▶ commands ──▶ driver
              └──────────▶ coordinator ◀──┘
                            │  ▲   └──▶ driver
                            ▼  │
                          renderer
```

The engine is two mailboxes. *Events* hears the driver and *commands* hears the application.
Both run `EngineCore`, which has no state. An application registered as a transducer lives in the
events mailbox. Any other application is a port that hands back an event it has no room for.

Such an application has to keep listening. If its port stays full for three seconds, the engine
treats it as gone and the run fails, even if the window is closing. A mailbox has no clock, so the
driver wakes the events mailbox on every refresh, and it then looks at how long it has waited.

| Cycle | What keeps it moving |
|---|---|
| driver, events, application, commands, driver | The driver never waits for the engine. It keeps the events that do not fit, in order, and reads no more from the OS until they are gone. Meanwhile it goes on taking messages. An application that never makes room ends the run after three seconds. |
| driver, events, driver, when the application is in the mailbox | As above. The events mailbox sends the driver only pacing credit, which the driver has given out. |
| driver, events, coordinator, driver | As above. The coordinator also has at most one window request and the frames it was lent on the way to the driver, so that ring cannot fill. |
| application, events, application | Events and commands are separate mailboxes. An application waiting to send a command never waits for the mailbox that is waiting for the application. |
| coordinator, renderer, coordinator | One frame at a time. The ring for finished frames holds eight. |

What the driver keeps is short. While it holds anything it reads no OS events, so only its answers
to messages can add to it, such as a paste. Its thread offers a full
engine the same message again every two milliseconds, because a ring that drains wakes a mailbox
on the queue and not a thread.

### The renderer's cycles

The renderer has no such cycle. Requests, tickets and frames all travel towards whoever asked.
One edge does point back: a drawn pass returns to the renderer to be used again. It never waits.
When its ring of four is full, the pass is freed instead.

### The PTY's cycles

- **A mailbox and itself.** The reader and the writer each send themselves the message that says
  to go on. Each asks for one at a time, and the ring holds two.
- **Terminal, writer, child and reader.** The shell can stop reading its input while its output
  waits for the terminal. The writer takes every write into memory whether the shell reads or
  not, so the terminal's edge to it always drains. That memory is not bounded: it holds what the
  shell has been sent and has not read.

## Waiting for a descriptor

One thread in the terminal waits on descriptors, for whoever asks. A mailbox that finds its
descriptor would block returns a request to arm it, and the wiring makes the system call. The
kernel lets any thread do that while the poller waits, so nothing has to wake the poller. When the
descriptor is ready the poller sends the mailbox one message, and says no more until it is armed
again. The [poller](../../core-term/src/io/poller.rs) says why a late answer cannot reach a
registration that came after.

## Drawing in bands

Nobody waits for a frame. Three kinds of mailbox pass it along: the renderer, its helpers, and
one that takes frames home.

1. A render request reaches the renderer with its scene, its frame and its `meta`. The renderer
   compiles the scene, lists the tiles it samples that are not computed yet, and puts it all in a
   pass. It sends a ticket for the pass to as many helpers as the frame gets threads.
   Then its turn is over. It sends all the tickets or, while one of those helpers has no room,
   none. A renderer can therefore be evicted at any time without taking a started frame with it.
2. A helper does one thing a turn. It claims the next tile of the pass and computes it or, once
   all the tiles are ready, claims the next band and draws it. Then it goes to the back of the
   queue. In between the worker runs whoever else is ready, so a key press gets in during a
   frame. A helper that finds every tile claimed and some unfinished has nothing to do. It is
   idle until whoever finishes the last tile wakes it.
3. A helper that finds nothing left sends its ticket home. The last ticket of a pass owns the
   pass again, so the mailbox that takes it in can take the frame out.
4. That mailbox sends the response to whoever asked. It answers, and not the renderer, because
   then no edge that can wait for room points back at the renderer.

The pass owns everything its bands touch, so it borrows from nobody's stack and nothing has to
join. The frame comes back whatever happened to the request: a paused renderer returns it undrawn.

Several frames can be drawn at once, and a short one can come home before a long one that was
sent first. A caller that cares which frame it got says so in `meta`.

If a tile or a band panics, its helper is gone and its pass can never be whole. The mailbox that takes
frames home notices the missing helper and panics too, which closes the channel to whoever asked.

A frame drawn by a device is not a pass. Submitting it to Metal or WebGPU waits for the device,
so frame memory that has a device brings one thread with it, and the renderer sends it the scenes
made for that device. Memory without a device brings no thread.

## Tables fill on demand

An actor does not bake or compile. It says what it wants drawn, and whoever draws it does both.

- **Glyphs.** The terminal gives each new character a slot in the atlas and records which glyph
  belongs there. It bakes nothing. The helpers fill the slots a frame names before they draw it,
  one a turn.
- **The grid's program.** The terminal's scene is the grid's layout, its cells and its atlas. The
  renderer compiles that in one long turn, and keeps the program until the layout changes. A
  drag compiles only the sizes that are drawn. Only requests to the renderer wait for it.
- **Nobody waits for another frame's tile.** A tile is empty, started or ready. A frame that needs
  a tile that another frame has started computes it as well. Both write the same samples, and only a ready
  tile is read. The [tile protocol](../../pixelflow-core/src/lattice/manifold/cache/tiles.rs)
  says why that is safe.
- **Index tables come first.** The turn that divides a frame into bands also fills the tables
  that a scene's indices select, because every band reads them.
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

| Was | Is |
|---|---|
| A pool of raster threads for each rendering thread | Band messages on the shared queue |
| Threads that a large bake borrows, and scoped threads that fill captured tables | The calling thread |
| Glyphs baked inside the terminal's handler | Tiles filled by helpers, one a turn |
| The grid compiled inside the terminal's handler | A description that the renderer compiles |
| A renderer thread, and a thread forwarding its replies | Mailboxes wired to the coordinator |
| The engine's thread, and the coordinator's own queue | Two mailboxes and one, on the shared queue |
| Threads for the PTY's reader, parser and writer | Two mailboxes, and one thread that waits on descriptors |
| The terminal's thread | A mailbox |
