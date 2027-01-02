# actor-scheduler

PixelFlow uses this crate to keep input responsive while frames are being
rendered. An actor is a [handler](#static-handlers) with a mailbox. It runs one
message at a time on the workers of a [run queue](#run-queue), or on a
[thread with an event loop](#on-a-thread-with-an-event-loop), and never waits.

| Lane | Priority | Typical use |
|---|---|---|
| Control | Highest | Resize, close |
| Management | Middle | Key presses, configuration and lifecycle |
| Data | Lowest | PTY bytes and frame data |

A mailbox takes Control, Management, Control again, then Data. Burst limits give
Data a turn under sustained Control traffic. Every producer has a ring of its own
in each lane, so a full one holds up nobody else.

An actor's own messages go out through its [wiring](#scheduled-delivery). A plain
thread calls `ActorHandle::send`, which yields while a Data ring is full. Control
and Management retry with backoff and can return `SendError::Timeout`. All three
can return `SendError::Disconnected`. The [crate docs](src/lib.rs) start with a
whole example.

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

The display driver, the render coordinator and the renderer run this way. `EngineCore` is a handler that runs in two mailboxes.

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
3. Give `Node::new` an inbox of that input. A lone receiver is one. For priority lanes,
   `Lanes { control, management, data }.by_priority(params)` is an inbox of `Lane`.

A synchronous composition has one delivery boundary. Intermediate values have no
queue, independent priority, or retry of their own. Keep separate nodes when those
properties matter. Reordering inputs can change a stateful machine's behavior.

### Scheduled delivery

A `Node` owns a `Transducer`, its inbox, typed output `Wiring`, and at most one pending
output word. `Node::poll()` performs at most one transition. It always retries a blocked
outbox before consuming another input, so downstream backpressure stops the producer without
suspending a partially executed handler.

A full downstream port parks the output.

## Run queue

A `RunQueue` is one queue of runnable mailboxes shared by its worker threads.

```rust
let queue = RunQueue::new(workers, spawner);
let place = queue.place();
let (tx, rx) = green_channel(64, place.waker());
let seat = place.start(Node::new(actor, rx, wiring));
```

A worker takes the mailbox at the front, runs one message, and puts the mailbox at the back if
it has more. Mailboxes take turns, so a deep one delays another by a turn rather than by its
whole backlog. While no other mailbox waits, the worker keeps the one it has and runs its next
message without going back to the queue. That is why there is no priority between mailboxes. Control, Management and Data
still have theirs inside one.

A mailbox is resting, queued or running, never two of them, so its messages run in order and
its state needs no lock. For an actor that should run on several workers at once, start several
mailboxes. The renderer's helpers do this, sharing one counter of bands between their inboxes.

A mailbox whose message does not fit in its target rests, and the ring wakes it when the target
drains. Nothing spins.

Nothing preempts either. A long message delays everyone by its length, and an actor that blocks
holds a worker. An actor waits by returning: the answer, or the news that a descriptor is
ready, is its next message.

`RunQueue::shared()` is the queue for the whole process. It never closes. Starting a mailbox
returns its `Seat`, and dropping the seat evicts the mailbox. `Seat::keep` leaves it until its
senders are gone. `MailboxBuilder` starts one that several `ActorHandle`s feed. See
[one run queue](../docs/runtime/2026-12-24-one-run-queue.md) for what an actor there must not do.

An actor that panics loses its own mailbox. The worker reports it and carries on with the others.

Dropping any other `RunQueue` stops the workers after their current message and drops every mailbox.

The full design and its non-goals are recorded in
[`docs/runtime/actor-scheduler-mealy-transducer.md`](../docs/runtime/actor-scheduler-mealy-transducer.md).

## On a thread with an event loop

An OS wants its windows handled on one thread. That thread takes the mailbox instead of a
queue's worker. `MailboxBuilder::hosted` makes the same mailbox with the same `ActorHandle`s,
and a send rings a `Bell`.

```rust
let bell = Arc::new(Bell::new(Some(waker)));
let mut mailbox = MailboxBuilder::hosted(bell.clone(), 16, SchedulerParams::DEFAULT);
let handle = mailbox.add_producer();
let mut node = Node::new(actor, mailbox.mail(), wiring);

while bell.answer() {
    while node.poll() == Step::Ran {}
    if !bell.is_rung() {
        event_loop.wait();
    }
}
```

A sender publishes its message and then rings. If it rang before `answer`, the polls see the
message. If it rings afterwards, it finds the bell quiet and calls the `WakeHandler`, so the
wait ends as long as the event loop remembers a wake that comes early. Rings coalesce until
the next `answer`. A host with nothing else to wait on calls `Bell::park`. `answer` returns
`false` for good once somebody sends `Message::Shutdown`.

## Lifecycle and shutdown

A node reports `Step::Halted` when its inbox has disconnected and drained. The run queue drops that mailbox. A failed transition
or disconnected output during a flush panics the scheduling thread.

Dropping every producer lets a mailbox drain what is waiting first. `Message::Shutdown`
does not wait: it is a latch that ends the mailbox at once.

## Design constraints

- Register every producer before the mailbox starts.
- Apply coalescing policy before a machine emits a value for delivery.
- Run each transition to completion. Store pending delivery in the outbox.
- Edges that can wait must form a DAG. An actor on a cycle keeps draining its lanes.

## License

Apache-2.0
