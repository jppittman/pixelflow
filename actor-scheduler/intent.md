# actor-scheduler

**Is.** The runtime that gives an application's actors bounded mailboxes,
wakeups and execution time, outside the [kernel language](../docs/DENOTATION.md#11-not-concepts).

## Owns
- [ActorBuilder](src/lib.rs) registers producers before consuming itself at
  build. Each producer gets a dedicated [SPSC ring](src/spsc.rs) per lane.
  [Sharded receivers](src/sharded.rs) drain producers round-robin.
- Control → Management → Control → Data is a bounded cycle. Each Control
  visit gets half the budget, floored at one. [SchedulerParams](src/params.rs)
  owns burst limits, backoff, validation and the ten coordinates used by
  [scheduler tuning](benches/bench_optimize.rs).
- `ActorHandle::send` yields on full Data rings. Control and Management
  spin, yield and back off with jitter, returning `SendError::Timeout` on
  exhaustion. A disconnected destination is an error.
- The [doorbell](src/doorbell.rs) coalesces wakes. Shutdown latches before
  the external waker fires and takes precedence over pending work.

## Never
- No application payload types, PTY operations or display pacing here.
  [Troupe and port macros](../actor-scheduler-macros/intent.md) specify topology.
  Generic clocks live in [actors](src/actors/intent.md).
- No cloning a producer, adding one after build, running a shutdown through
  a handler or blocking a `RunQueue` worker in a transition. Keep unsafe ring
  access inside `spsc`. Handler errors and disconnected wiring panic.

## Contract
- [Public API](src/lib.rs) pairs `ActorTypes` and `Actor` with `ActorScheduler`.
  Add `TroupeActor` for `troupe!`. `WorkerSpawner` places the workers.
  External loops consume their wake token, call `dispatch` for a burst,
  let `WakeHandler` rearm for work or disconnect, and unregister on `Break`.
- [Handler](src/handler.rs) is the actor whose `self` is static. State it would
  change arrives in the message and leaves in the one it returns, so any
  number of threads may run one. A `Cell` in `self` is a cache, never state.
  `Stateful` seats one in a `Node` with that state.
- [RunQueue](src/run_queue.rs) shares workers between mailboxes, one message a
  turn, first come first served. A mailbox is resting, queued or running and
  never two of them. A full target rests its sender until the ring drains.
  Dropping the queue drops its mailboxes.
- [Transducer](src/mealy.rs) composes via `then` and `on_some`. A `Node`
  routes lanes, resumes a continuation ahead of new inputs and retries
  unsent output ports through `Wiring` before either. `DedicatedThread` or
  a `RunQueue` drives nodes. A parked output retains
  the value and prevents the next step.

## Enforced by
- [Priority and ordering](tests/priority_and_order.rs), [stress](tests/stress_tests.rs)
  and [dedicated threads](tests/dedicated_thread.rs) cover progress under
  flood, shutdown and broken wiring. [Callback tests](tests/callback.rs)
  cover wake coalescing, busy handlers and the final disconnect check.
- [Run queue tests](tests/run_queue.rs) cover order across workers, turns,
  the wake after a full target drains, and closing.
- [Port tests](tests/ports.rs) exercise retries. The [lane review rule](../desloppify/rules/actor-lane-choice.json)
  checks how clients classify sends. A machine can still hold a sender.

## Behind
- December 2026. No workspace crate uses `DedicatedThread`, `with_os`,
  `with_continuation` or custom `Routes` outside tests.
- December 2026. `ActorScheduler::handle_wake` and `Node::poll` encode the
  same priority cycle as a burst and a cursor. Check both when changing
  budgets. The [dedicated-thread builder](src/lib.rs) sizes a sweep using
  the full Control limit, which differs from two halves at odd limits.
  `Message` and `send` comments understate timeout behavior.
  Some parameter comments still give old defaults. Read `SchedulerParams::DEFAULT`.

## Decided in
[Migration guide](README.md#composing-transducers) ·
[Backpressure design](../docs/archive/designs/actor-scheduler-backpressure.md) ·
[Transducer design and implementation update](../docs/runtime/actor-scheduler-mealy-transducer.md) ·
[Module index](../docs/MODULES.md)
