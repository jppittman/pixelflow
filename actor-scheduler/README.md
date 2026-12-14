# actor-scheduler

`actor-scheduler` is a priority-aware actor runtime for workloads where control traffic must
remain responsive while data traffic is busy. It provides two layers that share the same
three-lane scheduling model:

1. Dedicated OS-thread actors backed by producer-sharded SPSC queues.
2. Hosted Mealy transducers (“green actors”) that run one transition at a time inside an
   ordinary actor.

The runtime crate uses `std` plus the workspace `actor-scheduler-macros` proc-macro crate.
Criterion is used by its benchmark targets.

## Dedicated-thread scheduler

Each producer registered with `ActorBuilder` receives a dedicated SPSC queue for every lane.
The consumer drains those shards round-robin, avoiding a shared producer-side queue lock and
isolating a full shard to its producer.

| Lane | Priority | Typical use |
|---|---|---|
| Control | Highest | Keystrokes, resize, close |
| Management | Middle | Configuration and lifecycle |
| Data | Lowest | PTY bytes and frame data |

One scheduling cycle visits Control, Management, Control again, then Data. Every visit is
burst-limited: Control gets lower latency without being allowed to prevent Data from making
forward progress.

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

    fn park(&mut self, _status: SystemStatus) -> Result<ActorStatus, HandlerError> {
        Ok(ActorStatus::Idle)
    }
}

let (handle, mut scheduler) = ActorScheduler::<u64, (), ()>::new(100, 1024);

std::thread::spawn(move || {
    let mut counter = Counter(0);
    let exit = scheduler.run(&mut counter);
    assert!(!exit.is_failed(), "counter stopped: {exit}");
});

handle.send(Message::Data(1)).unwrap();
```

For multiple producers, register each one explicitly:

```rust
use actor_scheduler::ActorBuilder;

let mut builder = ActorBuilder::<Vec<u8>, (), ()>::new(4096, None);
let pty = builder.add_producer();
let input = builder.add_producer();
let scheduler = builder.build();
```

`troupe!` builds statically declared actor groups on top of this layer. It creates the actor
directory and dedicated SPSC handles at startup; it is not a dynamic actor registry.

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
The [Foldlight example](../pixelflow-runtime/examples/foldlight.rs) uses this to
advance gameplay on input events and draw only on frame requests.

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

## Host: green actors on the existing runtime

`Host` is an ordinary dedicated-thread `Actor` whose `handle_os` method sweeps owned `Node`s. There
is no second thread pool or coroutine runtime:

```text
ActorScheduler on one OS thread
              │
             Host
       ┌──────┼──────┐
       ▼      ▼      ▼
     Node A Node B Node C
```

The host owns a heterogeneous set of green actors. They do not migrate between threads and
therefore do not need to be `Send`; sweep order is adoption order. Adopting a pipeline in
topological order lets one host sweep carry a message through several local stages.

External producers use `green_channel`/`GreenSender`, which first pushes the message and then
wakes the host. A quiet host reports `Idle`, allowing its OS thread to sleep on the ordinary
scheduler doorbell.

Because a `Host` is itself an actor, a green actor may conceptually contain another host. That
recursive placement is preserved as a deferred capability for future larger static systems.
The current scope does not add dynamic spawning, migration, work stealing, or automatic
hierarchical topology construction.

The full design and its non-goals are recorded in
[`docs/runtime/actor-scheduler-mealy-transducer.md`](../docs/runtime/actor-scheduler-mealy-transducer.md).

## Lifecycle and shutdown

Green actors return `Exit` values when they halt. A host records those exits, but restart
policy belongs to a supervisor rather than the host itself.

Dedicated-thread schedulers support:

- `ShutdownMode::Immediate`
- `ShutdownMode::DrainControl`
- `ShutdownMode::DrainAll { timeout }`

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
- Keep transition handlers run-to-completion; suspension state belongs in the outbox.
- Validate cyclic backpressure at topology construction rather than discovering deadlock at
  runtime.

## License

Apache-2.0
