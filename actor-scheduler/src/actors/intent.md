# actor-scheduler/src/actors

**Is.** Reusable application-independent actors for the [scheduler](../../intent.md),
currently a clock that lets an actor receive a tick without waiting in a handler.

## Owns
- [Timer](timer.rs) starts one named OS thread. `Schedule::After` fires
  once. `Every` starts each wait after the callback returns, so callbacks
  cannot overlap and a slow callback delays the next tick.
- A command channel interrupts `recv_timeout`. An interval change starts
  a new wait. A stop command, disconnection or `ControlFlow::Break` ends
  the loop. A command after thread exit has no remaining work to affect.
- `stop(self)` joins the thread, including after a one-shot or callback
  break. Dropping the handle disconnects without joining, so a callback
  already in flight can still touch its captures.

## Never
- Keep message types, lane selection and send error handling in the caller.
  The timer only depends on `std`. [Display](../../../pixelflow-runtime/src/display/intent.md)
  owns native refresh observations and pacing.
- No handler sleeps to implement a tick. Stop and join the timer before
  tearing down resources that the callback uses.

## Contract
[Module exports](mod.rs) are `Schedule` and `Timer`. Bind the `#[must_use]`
handle returned by `Timer::spawn(name, schedule, on_fire)`. The callback is
`FnMut() -> ControlFlow<()>`, `Send` and `'static`. Use `set_interval` to
reschedule and `stop` to observe a callback panic through the join.
Thread creation failure panics at spawn.

## Enforced by
[Timer tests](timer.rs) count one-shot and repeating callbacks, break
explicitly, shorten an hour-long wait and stop before the first fire.
Exact-count tests join before asserting. The drop test only checks the
counter directly after drop. [Repeated CI](../../../.github/workflows/postsubmit-flake-detection.yaml)
helps catch ordering failures.

## Behind
December 2026. The `set_interval` comment says an existing wait finishes
at its old duration. The command wakes the receive loop immediately.
The draft's shared reactor remains a proposal. Each timer still has a thread.

## Decided in
[Transducer design, waking and reactor](../../../docs/runtime/actor-scheduler-mealy-transducer.md) ·
[Backpressure for callback sends](../../../docs/archive/designs/actor-scheduler-backpressure.md) ·
[Module index](../../../docs/MODULES.md)
