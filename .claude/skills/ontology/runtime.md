# The runtime and actors

### Priority lane. Homonym of the SIMD lane

- **Is:** three lanes, Control > Management > Data, with Shutdown above them
  in the mailbox. "Control/Management prioritize latency over throughput."
  Senders publish into per-producer SPSC lanes and wake the mailbox. It
  takes the lanes in priority order, with burst limits.
- **Is not:** unbounded or never-blocking on Control. "Control creates
  backpressure by timing out senders who are too aggressive. If the timeout
  exceeds a threshold, an error is returned." A SIMD lane.
- **Follows:** a send's result is never ignored (`unused_must_use = "deny"`).
  Bulk or continuous data goes on Data, and a latency-critical event never
  does. In the Mealy design "every port parks" (a sender parks on a full
  target ring and resumes when it is not full), and the
  `Delivery::{Blocking, Droppable}` split is deleted.
- **Lives:** `actor_scheduler::Message<D, C, M>`, `ActorHandle::send`,
  `Lanes::by_priority` (`actor-scheduler/src/mealy.rs`), `SendError::Timeout`
  (`actor-scheduler/src/error.rs`), `spsc.rs`; AGENTS.md "Actor Model";
  `docs/runtime/actor-scheduler-mealy-transducer.md`.

### Actor

- **Is:** a `Handler`: `&self`, one message in, one message out. State it would
  change arrives with the message and leaves with the answer (`Stateful`). It
  runs in a `Node`, one message a turn, on the shared run queue
  (`docs/runtime/2026-12-24-one-run-queue.md`), or on a thread that has an
  event loop and answers a `Bell`.
- **Is not:** a loop, or a place to wait. More to do is a message.
- **Follows:** input is separated from rendering. What an actor would wait for
  comes to it as a message.
- **Lives:** `Handler`, `Stateful` (`actor-scheduler/src/handler.rs`), `Node`
  (`mealy.rs`), `RunQueue`, `MailboxBuilder` (`run_queue.rs`), `Bell`
  (`host.rs`).

### Driver (PlatformOps)

- **Is:** the display backend seam. "Outbound events are returned via
  `DriverOut` rather than sent, so an implementation can be driven and
  observed with no engine, no scheduler, and no channels in the loop." The
  platform runs on the main thread, which Cocoa requires.
- **Is not:** pure under Wayland: "Does not survive: the driver as a function
  of its inputs alone." Not something a spawned thread may run on macOS.
- **Follows:** under Wayland, a release becomes asynchronous, so the driver
  needs two buffers. The poll is hand-rolled over the connection fd and a
  wake eventfd. The staging field is a `DriverOut`, not a second type. No
  per-frame heap allocation (ping-pong buffers).
- **Lives:** `PlatformOps`, `DriverOut`
  (`pixelflow-runtime/src/display/ops.rs`), `display/driver.rs`,
  `platform/{linux,macos}/`; `docs/runtime/2026-09-03-wayland-driver.md`;
  AGENTS.md "Platform Notes". The Wayland driver is unbuilt.
