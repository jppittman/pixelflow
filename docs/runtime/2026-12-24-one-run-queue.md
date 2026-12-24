# One run queue

**Status:** Current for the queue and its mailboxes. The migration below has not started.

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

A frame is a set of band messages, and nobody waits for them. The frame's buffer travels with its
bands. The worker that finishes the last band sends the frame on. Between bands a worker runs
whoever else is ready, so a key press gets in during a frame.

An actor does not call `Lattice::bake` and wait for the pool. The one that bakes today is the
terminal, through `GlyphAtlas::uv`. Whether it sends that work as a message, or stops asking and
lets the bands fill glyph tiles as they need them, is not settled.

## What this replaces

| Was | Becomes |
|---|---|
| A pool of raster threads for each rendering thread | Band messages on the shared queue |
| Scoped threads that fill captured tables | Messages on the same queue |
| A renderer thread, and a thread forwarding its replies | A mailbox wired to the coordinator |
| The engine's thread | A mailbox |
| The PTY parser's thread | A mailbox |
| The terminal's thread | A mailbox |
