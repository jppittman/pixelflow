# actor-scheduler

**Is.** The runtime that gives an application's actors bounded mailboxes,
wakeups and execution time, outside the [kernel language](../docs/DENOTATION.md#11-not-concepts).

## Owns
- [MailboxBuilder](src/run_queue.rs) registers producers before the mailbox
  starts. Each producer gets a dedicated [SPSC ring](src/spsc.rs) per lane.
  [Sharded receivers](src/sharded.rs) drain producers round-robin.
- Control → Management → Control → Data is a bounded cycle. Each Control
  visit gets half the budget, floored at one. An idle mailbox starts over at the first.
  [SchedulerParams](src/params.rs) owns burst limits, backoff and validation.
- `ActorHandle::send` yields on full Data rings. Control and Management
  spin, yield and back off with jitter, returning `SendError::Timeout` on
  exhaustion. A disconnected destination is an error.
- Wakes coalesce. Shutdown is a latch and takes precedence over pending work.

## Never
- No application payload types, PTY operations or display pacing here.
- No cloning a producer, adding one after build, running a shutdown through
  a handler or blocking a `RunQueue` worker in a transition. Keep unsafe ring
  access inside `spsc`. Handler errors and disconnected wiring panic.

## Contract
- [Handler](src/handler.rs) is the actor whose `self` is static. State it would
  change arrives in the message and leaves in the one it returns, so any
  number of threads may run one. A `Cell` in `self` is a cache, never state.
  `Stateful` seats one in a `Node` with that state.
- [RunQueue](src/run_queue.rs) shares workers between mailboxes, one message a
  turn while another waits, first come first served. A mailbox is resting, queued or running and
  never two of them. A full target rests its sender until the ring drains.
  Dropping the queue drops its mailboxes. Only a worker blocks on its lock.
  `RunQueue::shared` serves the process. Dropping a `Seat` or sending
  `Message::Shutdown` evicts one mailbox. `WorkerSpawner` places the workers.
- `MailboxBuilder` makes one mailbox, fed through `ActorHandle`s, that lives at a
  `Place` in a queue or at a [Bell](src/host.rs). A bell is answered by a thread with
  an event loop of its own, which polls the `Node` and waits only while the bell is
  quiet. Shutdown is a latch at both.
- [Transducer](src/mealy.rs) composes via `then` and `on_some`. A `Node` is an
  actor, its inbox, its `Wiring` and what it has not yet delivered. It takes
  one input a poll, and none while an output is parked.
  `Lanes::by_priority` makes one inbox of three lanes.

## Enforced by
- [Lane tests](src/mealy.rs) cover priority and progress under flood.
  [Hosted tests](tests/hosted.rs) cover rings around a wait, coalescing and shutdown.
- [Run queue tests](tests/run_queue.rs) cover order across workers, turns,
  the wake after a full target drains, and closing.

## Behind
- December 2026. A machine can still hold a sender, and nothing checks that the edges
  which wait form a DAG.

## Decided in
[Migration guide](README.md#composing-transducers) ·
[Backpressure design](../docs/archive/designs/actor-scheduler-backpressure.md) ·
[Transducer design and implementation update](../docs/runtime/actor-scheduler-mealy-transducer.md) ·
[Module index](../docs/MODULES.md)
