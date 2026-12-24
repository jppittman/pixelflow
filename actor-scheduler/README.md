# actor-scheduler

PixelFlow uses this crate to keep input responsive while frames are being
rendered. Start with a [transducer](#composing-transducers) for state you
want to step directly or compose with another machine. When you need a
queue between steps, a `Node` supplies scheduling and delivery. A node
can run on its own OS thread or share a [host](#hosting-several-nodes)
with other nodes.

The crate also supports dedicated-thread `Actor` implementations with
separate handlers for each lane and a hook for native event loops. Both
scheduling paths use the same three priorities and bounded queues.

## Dedicated-thread scheduler

Each producer registered with `ActorBuilder` receives a dedicated SPSC queue for every lane.
The consumer drains those shards round-robin, avoiding a shared producer-side queue lock and
isolating a full shard to its producer.

| Lane | Priority | Typical use |
|---|---|---|
| Control | Highest | Resize, close |
| Management | Middle | Key presses, configuration and lifecycle |
| Data | Lowest | PTY bytes and frame data |

One scheduling cycle visits Control, Management, Control again, then Data.
Burst limits give Data a turn under sustained Control traffic. The sender
also sees backpressure. `ActorHandle::send` yields while a Data queue is
full. Control and Management retry with backoff and can return
`SendError::Timeout`. All three can return `SendError::Disconnected`.

```text
producer A ── SPSC shards ──┐
producer B ── SPSC shards ──┼── ShardedInbox ── ActorScheduler ── Actor
producer C ── SPSC shards ──┘                         ▲
                                                      │
                                             bounded doorbell
```

Producers are registered before `build()` seals the scheduler. Topology is static after that
point.

### Single producer

```rust
use actor_scheduler::{
    Actor, ActorScheduler, ActorStatus, HandlerError, HandlerResult, Message, SystemStatus,
};

struct Counter(u64);

impl Actor<u64, (), ()> for Counter {
    fn handle_data(&mut self, value: u64) -> HandlerResult {
        self.0 += value;
        Ok(())
    }

    fn handle_control(&mut self, _msg: ()) -> HandlerResult {
        Ok(())
    }

    fn handle_management(&mut self, _msg: ()) -> HandlerResult {
        Ok(())
    }

    fn handle_os(&mut self, _status: SystemStatus) -> Result<ActorStatus, HandlerError> {
        Ok(ActorStatus::Idle)
    }
}

fn main() {
    let (handle, mut scheduler) = ActorScheduler::<u64, (), ()>::new(100, 1024);
    let worker = std::thread::spawn(move || {
        let mut counter = Counter(0);
        scheduler.run(&mut counter);
        counter.0
    });
    handle.send(Message::Data(1)).expect("deliver increment");
    drop(handle);
    assert_eq!(worker.join().expect("counter thread failed"), 1);
}
```

To register multiple producers, add each one before building the scheduler.

```rust
use actor_scheduler::ActorBuilder;

let mut builder = ActorBuilder::<Vec<u8>, (), ()>::new(4096, None);
let pty = builder.add_producer();
let input = builder.add_producer();
let scheduler = builder.build();
```

`troupe!` builds statically declared actor groups on top of this layer. It creates the actor
directory and dedicated SPSC handles at startup.

## Static handlers

A `Handler` borrows `self`, owns its message and returns one:

```rust
pub trait Handler<D, C, M> {
    type Out;
    fn handle_data(&self, msg: D) -> Result<Self::Out, HandlerError>;
    fn handle_control(&self, msg: C) -> Result<Self::Out, HandlerError>;
    fn handle_management(&self, msg: M) -> Result<Self::Out, HandlerError>;
}
```

Whatever a handler needs is static and in `self`, or it is in the message. An actor with
memory takes `(State, Event)` and returns `(State, Effects)`. The returned message can have
a different type and go somewhere else. Since `self` never changes, any thread can run the
actor, and several can run it at once. An actor that caches something referentially
transparent in a `Cell` is copied to each thread instead of shared.

`Stateful::new(actor, state)` seats a handler in a `Node`. The node lends the state with each
message and keeps what comes back, beside the lanes and the outbox. Send the node to another
thread and the next message runs there. There is one state, so messages still run one at a
time and in order.

The render coordinator runs this way, and frame pacing is a `Stateful` stepped inline by the
platform. `EngineCore` and `RenderCore` are handlers whose `Actor` adapters still perform the
sends.

## Composing transducers

A machine consumes one input per step. Its caller chooses the order of observations.

```rust
pub trait Transducer {
    type Input;
    type Output;
    fn step(&mut self, input: Self::Input) -> Result<Self::Output, HandlerError>;
    // Provided methods include then and on_some.
}
```

`a.then(b)` moves each result of `a` directly into `b`. Both machines retain state.
An error stops the step without rolling back earlier state changes. When `a` emits
`Option<B::Input>`, use `a.then(b.on_some())` to leave `b` untouched on `None`.
The [Foldlight example](../pixelflow-runtime/examples/foldlight.rs) uses
`simulation.then(draw.on_some())`. Input updates the game. A frame
request advances the simulation and emits a snapshot if the window has
a nonzero drawable extent. Only snapshots reach the drawing step.

### Migrating a lane-based machine

1. Define one domain input type. An enum works for multiple kinds of observation.
2. Replace `step_data`, `step_control`, and `step_management` with one `step`.
   Rename the associated `Out` type to `Output`. It no longer requires `Default`.
3. For one inbox use `Node::new`. For multiple inboxes pass `Routes` to
   `Node::routed` or `ActorBuilder::build_routed_thread`. Each route is a constructor
   from a lane message to the machine's input. If the machine consumes explicit
   `Lane` variants, use `new_with_lanes` or `build_dedicated_thread`.
4. Install optional continuation extraction with `with_continuation` and native
   polling with `with_os`. Only a dedicated driver polls the OS.

A synchronous composition has one delivery boundary. Intermediate values have no
queue, independent priority, or retry of their own. Keep separate nodes when those
properties matter. Reordering inputs can change a stateful machine's behavior.

### Scheduled delivery

A `Node` owns a `Transducer`, its inbox lanes, typed output `Wiring`, and at most one pending
output word. `Node::poll()` performs at most one transition. It always retries a blocked
outbox before consuming another input, so downstream backpressure stops the producer without
suspending a partially executed handler.

The `ports!` macro generates an output word and matching wiring. A full downstream port
parks the output. One `[self]` port may carry a continuation without entering a queue.
Pass its generated extractor to `with_continuation`.

```rust
use actor_scheduler::ports;

struct RenderCommand;
struct ParserInput;

ports! {
    Parser {
        render: RenderCommand,
        write: Vec<u8>,
        continue_parse: ParserInput [self],
    }
}
```

`Topology` validates the static graph before it runs. A cycle made entirely of blocking edges
is rejected. A self-continuation has a reserved slot and cannot block.

## Run queue

A `RunQueue` is one queue of runnable mailboxes shared by its worker threads.

```rust
let queue = RunQueue::new(workers, spawner);
let place = queue.place();
let (tx, rx) = green_channel(64, place.waker());
place.start(Node::new(actor, rx, wiring));
```

A worker takes the mailbox at the front, runs one message, and puts the mailbox at the back if
it has more. Mailboxes take turns, so a deep one delays another by a turn rather than by its
whole backlog. That is why there is no priority between mailboxes. Control, Management and Data
still have theirs inside one.

A mailbox is resting, queued or running, never two of them, so its messages run in order and
its state needs no lock. For an actor that should run on several workers at once, start several
mailboxes. The raster workers do this, sharing one counter of bands between their inboxes.

A mailbox whose message does not fit in its target rests, and the ring wakes it when the target
drains. Nothing spins.

Nothing preempts either. A long message delays everyone by its length, and an actor that blocks
holds a worker, so give a blocking actor its own thread.

Dropping the `RunQueue` stops the workers after their current message and drops every mailbox.

The full design and its non-goals are recorded in
[`docs/runtime/actor-scheduler-mealy-transducer.md`](../docs/runtime/actor-scheduler-mealy-transducer.md).

## Lifecycle and shutdown

A node reports `Step::Halted` when all input lanes have disconnected and
their queues have drained. The run queue drops that mailbox. A failed transition
or disconnected output during a flush panics the scheduling thread.

`ActorScheduler::run` returns `()` on normal termination. Dropping every
producer and waker lets it drain buffered messages, as in the counter
example. Sending `Message::Shutdown` sets a latch that takes precedence
over queued work. The only shutdown mode is `ShutdownMode::Immediate`.

## Tuning and benchmarks

`SchedulerParams` is shared by both scheduling tiers. The repository contains benchmark
tooling, including a Bayesian parameter search, but no recorded parameter set or throughput
number is treated as portable across machines and workloads.

```bash
cargo bench -p actor-scheduler
cargo bench -p actor-scheduler --bench bench_throughput
cargo bench -p actor-scheduler --bench bench_latency
cargo bench -p actor-scheduler --bench bench_adversarial
cargo bench -p actor-scheduler --bench bench_mealy
cargo bench -p actor-scheduler --bench bench_optimize
```

## Design constraints

- Register dedicated-thread producers during initialization.
- Keep hosted topology static while a host is running.
- Apply coalescing policy before a machine emits a value for delivery.
- Run each transition to completion. Store pending delivery in the outbox.
- Check for blocking cycles when constructing the topology.

## License

Apache-2.0
