# actor-scheduler-macros

**Is.** The two proc macros that translate actor declarations into typed
topology for the [scheduler](../actor-scheduler/intent.md).

## Owns
- [troupe!](src/lib.rs) gives every actor a `Directory` with its own
  producer for every actor. `[expose]` makes a handle available to a
  parent. `[waker]` allocates a `Wakers` slot, as does `[main]`. Exactly
  one actor stays on the calling thread. `Directory::shutdown` signals
  actors in reverse declaration order. Expansion also supplies the
  default troupe buffer size.
- `ports!` generates one `Option<T>` per output and one `SpscSender<T>`
  per deliverable port. Generated `flush` tries every deliverable port.
  A `[self]` port becomes a continuation, with no target field or send.

## Never
- Keep scheduling, retry, backpressure and thread placement policy behind
  [ActorBuilder and WorkerSpawner](../actor-scheduler/src/lib.rs) and
  [mealy::send_port](../actor-scheduler/src/mealy.rs). The [proc macro crate](Cargo.toml)
  depends only on the compiler's macro API and emits scheduler paths.
- Reject empty port lists, two self ports, `[drop]` and unknown attributes
  during expansion. A full destination must retain its pending value.

## Contract
Import `troupe` and `ports` through `actor_scheduler`. A troupe generates
`Directory`, `ExposedHandles`, `Wakers`, `Troupe` and `run`. Construct with
`new`, `new_with_waker` or `new_with_wakers` and register exposed producers
via `exposed`. `launch(self, workers)` seals the builders and returns the
main scheduler and actor. `play(self)` drives them in a native thread scope.
A port declaration generates `{Actor}Out`, `{Actor}Wiring`, its `Wiring`
implementation and, with `[self]`, `take_continuation`.

## Enforced by
- [Launch](../actor-scheduler/tests/launch.rs), [generic](../actor-scheduler/tests/generic_type.rs)
  and [simple actors](../actor-scheduler/tests/simple_type.rs) compile
  expansions against real traits. [Ports](../actor-scheduler/tests/ports.rs)
  exercise parking, retry and continuation extraction.
- See the [PTY troupe](../core-term/src/io/event_monitor_actor/intent.md)
  and [engine troupe](../pixelflow-runtime/src/engine_troupe.rs) for how
  callers supply actor types and platform wakers.

## Behind
December 2026. The troupe parser skips stray non-identifiers at declaration
boundaries and leaves duplicate names to rustc. Compile-fail coverage for
refusals is missing. Generated `shutdown` discards the result of every send,
including disconnects. Distinguish an already-stopped peer from other
errors before changing teardown behavior.

## Decided in
[PTY topology and wakers](../docs/archive/designs/pty-actor-troupe.md) ·
[Transducer port design](../docs/runtime/actor-scheduler-mealy-transducer.md) ·
[Module index](../docs/MODULES.md)
