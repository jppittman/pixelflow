# Design Doc: Actor Scheduler — The Mealy-Transducer Actor

> **Implementation update, December 2026.** The [scheduler migration guide](../../actor-scheduler/README.md#composing-transducers)
> describes the current API. The platform composes frame ownership and pacing inline.
> The original design below records the earlier lane-based interface.
>
> **Direction, December 2026.** [`Handler`](../../actor-scheduler/README.md#static-handlers)
> replaces `&mut self` with `&self`: everything mutable arrives in the message and leaves in
> the one returned. State then belongs to the mailbox rather than to a thread, so an actor
> can move between threads and a stateless one can run on several.
> [`RunQueue`](../../actor-scheduler/README.md#run-queue) schedules those mailboxes and replaces
> `Host`, which §5.1 to §5.4 describe. It is the shared queue §5.2 deferred. The engine,
> the render coordinator and the renderer run on it.
>
> A `Node` is now an actor, its inbox, its wiring and its undelivered output. The continuation
> slot (§2.3, `[self]` in §7.2), the dedicated-thread driver and the OS hook (§5) had no users
> and are gone. So are `Actor` and `ActorScheduler`, which gave an actor a thread to block.
> `Topology`, `Credit`, `NoLane`, `ports!`, `troupe!` and the macros crate are superseded and
> deleted. The benches this design cites now drive mailboxes. The display driver is a mailbox run by the
> [thread that owns the event loop](../../actor-scheduler/README.md#on-a-thread-with-an-event-loop).

## Metadata
- **Author**: jppittman (with Claude)
- **Status**: Draft
- **Created**: 2026-07-24
- **Supersedes**: `docs/archive/designs/actor-scheduler-supervisor-migration.md` (the Kubernetes/kubelet framing)
- **Reviewers**: —

---

## 1. Overview

An actor is a **Mealy machine**: `δ : State × Input → State × Output`. A handler takes
`&mut self` (the state transition) and the incoming message (the input symbol), and it
**returns** the messages it wants to emit (the output word). It does not call `send`. It
does not block. It does not suspend. It runs to completion and returns.

```rust
fn handle_control(&mut self, msg: C) -> Result<Out, HandlerError>;
//  &mut self = S → S'      msg = input      Ok(out) = output word     Err = failed step
```

The scheduler owns everything the handler used to: it takes the returned output, routes it,
applies backpressure, and decides when the actor runs again. That single inversion — **effects
are return values, not calls** — is the whole design. Everything else falls out of it.

### 1.1 Why the Kubernetes framing died

The prior design (`docs/archive/designs/actor-scheduler-supervisor-migration.md`) modelled the system as a cluster:
Node = core, Kubelet = thread, Pod = actor group, ClusterIP = stable address. It was a
*supervision* metaphor wearing a *scheduling* costume, and it explicitly punted on the thing
that actually mattered (`Non-Goals`: "Preemptive scheduling within the kubelet — cooperative
only"). It also welded *actor* to *OS thread*, so adding an actor cost a thread — the opposite
of the goal. The kubelet that got built was a restart babysitter, and `poll_once` — the
cooperative step it needed — leaked the scheduling strategy into the actor's public API.

The replacement is not a smaller cluster. It is a different primitive, and scheduling becomes a
property of the primitive itself. No pods, no clusterIPs, no kubelet in the common path. What
this paragraph originally said next — that supervision becomes a plain concern for some future
supervisor to pick up — did not survive contact with `panic = "abort"`; see §8's updated entry
for why failures panic instead.

### 1.2 Goals

- An actor is as cheap to add as a `Mutex` — an allocation, never a thread.
- Separate the **logical** unit (the actor) from the **hardware** unit (thread / core / process).
- No `async`, no coroutines, no generated state machine, no yield macro.
- Cooperative multiplexing where the *actor step* is the scheduling quantum.
- Backpressure and yielding are the scheduler's job, invisible to the handler author.

### 1.3 Non-Goals

- Preemption *inside* a handler (a handler is run-to-completion; anything that must be preempted
  gets its own thread or process — see §5).
- Dynamic 1000-actor swarms. This is a concurrency *primitive*, not a runtime for a fleet.
- Changing the three public priority lanes (Control > Management > Data) or the System lane.

---

## 2. The primitive

### 2.1 State lives in `self`; the handler is pure between inputs

Because the handler returns its effects instead of performing them, it never has a live stack to
suspend. Everything that must survive from one input to the next is already in `self`. There is
no continuation to capture, no program counter, no boxed future. A handler is a pure function
`(state, input) → (state, output)` with the state mutation done in place.

It is **Mealy, not Moore**: the output is a function of state *and* input (you echo the byte you
just received). Moore would only see state. Mealy is also the tighter encoding — fewer states
for the same behavior.

### 2.2 Output is a struct of typed ports (fan-out)

Fan-out targets have *different* message types (`app → engine` is `EngineMsg`; `app → write` is
`PtyMsg`). A `Vec<Msg>` or a union enum would erase that. The topology is static, so the output
is a struct with one optional, statically-typed slot per downstream port:

```rust
struct AppOut {
    engine: Option<EngineMsg>,   // fire the engine port, or not
    write:  Option<PtyMsg>,      // different type, still checked
}

// fan-out: Ok(AppOut { engine: Some(Render), write: Some(Echo(b)) })
// silence: Ok(AppOut::default())     // all ports None
```

This is the hardware Mealy picture literally: N output lines, each transition asserts a subset.
Zero-alloc (a fixed struct), each port type-correct to its target, generated by the macro from
the actor's declared outputs. Each port's message variant already encodes its priority lane, so
routing carries the lane for free.

### 2.3 A port addressed to yourself is the yield

To continue working without monopolising the worker, emit a message to your **own** inbox and
return. The scheduler runs everyone else, comes back, feeds you your own message, and you resume
on the next step. That is the "yield on send" this design chased for weeks — with no coroutine,
no `async`, no `pc`. It is a self-edge in the machine. Cooperative yield is an ordinary output.

**The continuation slot.** A self-edge routed through a *queue* deadlocks the moment that queue
fills: the only actor that can drain it is the one parked on writing to it. Making the queue
unbounded does not fix this — *there is no such thing as an unbounded queue, only a queue whose
bound you have not written down.* So the self-port does not go through `Wiring` at all. The
scheduler lifts it out of the output word into a dedicated slot of capacity **one**, drained
before the inbox:

- a step consumes at most one continuation and produces at most one (the output word has a
  single slot per port), and
- the slot is emptied immediately before the step that could refill it.

So the slot can never be full when written, can never block, and can never park. The bound is
one message, and it is written down. Draining continuation-first also means a machine finishes
the work unit it started before accepting new work, which bounds half-finished computations at
one.

---

## 3. The scheduler

The scheduler is the only thing that sends. On each step it:

1. Calls one handler with one input, gets back `Ok(Out)` or `Err(e)`.
2. For each `Some` port in `Out`, stages the message to that target's ring.
3. If a target ring is full, flushes the ports it can and **holds the remainder** — a parked
   actor's outbox is just the `Out` struct with already-flushed ports zeroed. Ports are
   independent, so partial flush is trivial.
4. Does **not** call that actor's next handler until its outbox has drained (correct
   backpressure: an actor cannot outrun its slowest consumer; it just parks).
5. On `Err(e)`, panics with `e`'s message — every build profile sets `panic = "abort"`, so there
   is no restart path to run; a "recoverable" error was never actually recoverable. `Err` carries
   no output — "emit *and* warn" is a message variant, not an error. The mutual exclusion keeps a
   step legible. (See §8's reversal of the entry that once proposed a restart policy here.)

### 3.1 Blocking edges must form a DAG

The self-edge is the degenerate case of a general hazard: two actors that can each block
sending to the other deadlock the same way. A is parked because B's inbox is full, B is parked
because A's inbox is full, and the only actor that can drain either inbox is the one parked on
the other. Bounded dataflow networks call this *artificial deadlock*; the classical fix (Parks
1995 — detect global deadlock at runtime, then grow the smallest blocked buffer) buys generality
at the price of a runtime deadlock detector and buffers that silently grow. Growing the buffer
is just declining to write the bound down again.

A static topology does not need to pay that. The graph is known before anything runs, so the
cycle is rejected at bootstrap by a topological sort — no runtime cost, no detector, no growth:

> **Blocking edges must form a DAG. A cycle may only be closed by an edge that cannot block.**

**Update, post-shedding-removal:** one edge cannot block, and so is exempt — the **continuation**
(§2.3), which has a dedicated one-message slot. A droppable delivery kind used to be the second
exemption; it had zero production users, its own escape hatch (`Delivery::Droppable`/`[drop]`)
was never reached for by real code, and the one place the runtime actually shed a message did it
by hand-rolling `try_send` outside this mechanism entirely rather than declaring a `[drop]` port
— the abstraction's one real-world instance was a bypass of it. It is deleted; every port parks.

Request/response therefore remains expressible only when the reply edge is credit-bounded: the
requester never has more outstanding requests than the reply ring holds, so a blocking reply port
can never actually find it full (§3.2). The validator returns the topological order as a
by-product, which is also the right polling order — upstream first drains a pipeline in one sweep
instead of trickling one message per pass.

### 3.2 Credit-bounded edges (resolves §9.3)

**Update, post-shedding-removal:** the claim below that a credit-bounded request/response pair
*is* a droppable port no longer holds as stated, because there is no droppable port left to be.
The surviving argument is narrower and still correct: `Credit` bounds outstanding requests below
the reply ring's capacity, so the edge **never actually fills** — a blocking port on that edge is
safe because the park is unreachable, not because the port sheds. `Topology`'s DAG check cannot
see that (it only sees "blocking or not"), so a credit-bounded edge is safe to declare
`blocking_edge` in practice but is not, itself, verified acyclic by the checker if it closes a
cycle — the proof that it cannot actually park is `Credit`'s invariant, not the graph's.

```rust
struct Credit { available: u32, max: u32 }
// try_consume() -> bool   before deciding whether to emit a request
// release()               when the step handling the corresponding reply runs
```

The requester holds one `Credit` per edge in its own `self` — never shared, never atomic,
touched only during that actor's own step. As long as `max` does not exceed the reply ring's
capacity, and every request is gated by `try_consume`, the ring can never fill from this edge: a
park on it would be a backstop for a bug, not a path the well-behaved system ever takes.

This is a straight replacement for a hand-rolled global atomic token bucket — the shape a
request/response actor pair reaches for today (§9.1) — with per-edge, non-atomic, typed state.
No new `Topology` primitive, no new port kind: `Credit` plus the one delivery kind that exists.

### 3.3 Waking

The resume trigger is the existing wake ("target ring not-full" → wake the parked sender), which
is a doorbell event on the **System lane** — the same lane that carries Wake/Shutdown, and the
natural home for a reactor (an `epoll_wait` fed by an in-process `eventfd`, IO fds, timers, and
— across processes — a `signalfd`). See §5.

---

## 4. Why there is no macro, no async, no coroutine

**The type shape is the style guide.** Because output is a return value, the only place a
handler can emit is its end. The instant you want to send, the handler is over and control is
back at the scheduler. A sprawling stateful handler that wants to fire mid-computation has
nowhere to put that fire except the return — which pressures it into smaller maps. The
architecture does not *permit* the sprawling handler; it makes the tight one the only pleasant
one. Frequent yield is not a feature that was added — it is the residue of "effects are return
values." A macro would only re-enforce what the signature already refuses.

`poll_once` is removed. The stepping it exposed still exists — it is `handle`, driven by the
scheduler — but it is no longer in anyone's public API. The `poll_once` leak was about *who
drives the stepping* (the caller, publicly), not that stepping exists. Runtime-driven stepping
behind a straight-line authoring model is the fix, not the leak.

---

## 5. Placement: logical actor vs hardware

The actor is logical. Where it runs is a separate, one-line decision on the *same* trait:

| Placement | Mechanism | Use for |
|-----------|-----------|---------|
| **Green** (default) | Owned by a host actor; the step is the quantum | The common case; cheap, no thread |
| **Dedicated thread** | Own OS thread, kernel-preempted | Blocking-in-`park` (epoll, platform loop) or latency-critical |
| **Own process** | Separate address space, kernel-preempted, fault-isolated, `SIGSTOP`-pausable | CPU-heavy or untrusted (e.g. a compiler actor) |

Rules that fall out:
- A green actor **may not block** — not in a handler, not in `park`. Blocking on the OS forces
  the dedicated tier. (This is why `park` stays: it is the OS-bridge hook for that tier.)
- Preemption granularity is the process/thread, never the green actor. Anything that needs real
  preemption gets its own thread or process. A signal nudges a worker to yield at step
  boundaries; it cannot interrupt a handler mid-body (nor should it need to).

### 5.1 The two tiers compose by self-hosting

The green tier is not a second runtime. A **host** is an ordinary `Actor`, run by the ordinary
`ActorScheduler` on an ordinary OS thread; what makes it a worker is that its `park` sweeps a
set of green `Node`s instead of bridging to the OS. The existing scheduler is kept, not
replaced — it is the thing the green tier runs *on*.

`Actor::park` already returns `ActorStatus`, and the scheduler already honours it, so the
important behavior is free: the host returns `Busy` while any green actor ran (the scheduler
keeps sweeping without blocking) and `Idle` once they are all quiet (the scheduler blocks on the
doorbell and **the thread sleeps at 0% CPU**). That contract was in the trait all along.

### 5.2 Ownership, not migration

A host *owns* its green actors; they never move to another thread. The measured win (§7.1) comes
from co-locating a pipeline so a message walks it in one sweep with no cross-thread hop — a
shared run queue that could pull a green actor onto any worker would trade that away for load
balancing nothing has yet asked for. Sweep order is adoption order, so adopting in the
topological order `Topology::validate` returns makes one sweep push a message the whole length
of a pipeline.

Ownership also buys a smaller API: a green actor that never migrates is never sent between
threads, so **it needs no `Send` bound** and may hold `Rc`, `RefCell`, or a pointer into a
thread-local arena. A host is therefore built where it runs. If a shared pool is ever added for
genuinely independent work, `Send` is exactly the bound that separates the two — the type
carries the distinction, not a convention.

The out-of-process tier carries no transport machinery here, deliberately. The actors that want
process isolation (a compiler actor) are low-rate — source in, artifact out — so ordinary
messaging suffices. A shared-memory transport was considered and dropped (§8).

### 5.3 Deferred: hosts may nest

The recursive shape is intentional: a host is itself an actor, so it may run as a green actor
inside another host rather than directly on an OS-thread scheduler. A host is therefore both a
bounded locality domain for its children and one schedulable node in its parent's domain. A
large static topology can scale by nesting bounded local groups instead of putting every actor
in one global run queue: only the roots of that hierarchy need dedicated OS threads.

Nothing needs that hierarchy today, so this design does **not** add nested-host construction,
automatic partitioning, recursive wake propagation, or scheduling policy between levels. Those
mechanics are deliberately cut from the current work. What is preserved is the closure property
that leaves the option open: the green tier runs on the existing actor runtime, and a group of
green actors can later be presented to its parent as one green actor without replacing either
runtime.

### 5.4 Waking a host

A host with nothing to do sleeps on its doorbell, so anything that makes a green actor
runnable without going through the host's own lanes has to ring that bell. `Waker` is that
capability, and `GreenSender` is the pair that must always travel together: **push the message
into the green actor's inbox, then wake the host.**

The order is load-bearing. Waking first admits a lost wakeup — the host wakes, sweeps, finds
the inbox still empty, reports `Idle`, and goes back to sleep just as the message lands.
Pushing first means the host either sees the message on the sweep it is already doing, or is
still holding the pending wake that will start another one.

Two properties come free from the existing doorbell: it has capacity one and **coalesces**, so
a burst of green sends cannot back it up or fail (one pending wake is all "you have work"
needs); and a `Waker` that outlives its scheduler is harmless, because a wake with nobody to
receive it is a no-op rather than an error. That is the one place `Waker` deliberately differs
from `ActorHandle::wake`, which panics on a disconnected doorbell.

This makes the host's own lanes unnecessary: all three of its message types are `!`,
so a host provably has no messages of its own and routes nothing. Work goes straight to the
actor that will handle it.

### 5.5 The System lane is the reactor

Wake, Shutdown, IO readiness, and timers are all System-priority events sharing one park point
(`epoll_wait` / `kqueue`). Priority ordering is unaffected — it is applied when lanes are
drained, not at the reactor. Blocking IO lives on dedicated-thread actors that turn readiness
into messages; an IO actor forwarding a `DataReady` message *is* a Waker in disguise.

---

## 6. Determinism and testing

`(state, input) → (state, output)` is a pure function, so an actor is table-testable: feed a
symbol, assert the output word. No scheduler in the loop, no mocked sends. For a terminal
emulator this is a large win — the ANSI parser and the terminal state machine become property
tests over transition tables.

---

## 7. What changes in the code

| Change | Where |
|--------|-------|
| `handle_*` returns `Result<Out, HandlerError>` (was `Result<(), _>`); the typed `Out` struct is generated | `actor-scheduler/src/lib.rs`, macros |
| Typed-handle macro retargets generated calls from *ring send* to *output-port assignment* | `actor-scheduler-macros` |
| Scheduler owns staging + partial flush + park-on-full; wake on ring-not-full | `actor-scheduler/src/lib.rs` |
| `poll_once` removed from the public API | `actor-scheduler/src/lib.rs` |
| Kubelet / `PodSlot` registry / `ServiceHandle` deleted; `PodPhase` → `Exit` (two variants, both actually returned) | removed |
| `Host`: an `Actor` whose `park` sweeps owned green `Node`s, `Busy`/`Idle` driving the thread | replaced by `actor-scheduler/src/run_queue.rs` |
| `Waker` + `GreenSender`/`green_channel`: push-then-wake, so a green actor can be fed from another thread | `actor-scheduler/src/lib.rs`, `host.rs` |
| `ports!` generating the output word + wiring + flush from a port declaration | `actor-scheduler-macros/src/lib.rs` |
| `PortTarget`: one trait `send_port` uses for all three port target kinds (`SpscSender`, `ActorHandle`, `GreenSender`) — deleted `Delivery` (`Blocking`/`Droppable`); every port parks | `actor-scheduler/src/mealy.rs` |
| `Credit`: sender-side budget that keeps a credit-bounded request/response edge's blocking reply port from ever actually parking | `actor-scheduler/src/mealy.rs` |
| `Transducer` gains `Control`/`Management`/`Data` + `step_control`/`step_management` (defaulted); `Node` gains three lanes (`Lanes`, `NoLane`, `Slot` cycle) reusing `SchedulerParams` | `actor-scheduler/src/mealy.rs` |

### 7.1 Benchmarking

Benchmark the prototype (`actor-scheduler/src/mealy.rs`) against the existing path whenever
the scheduler or runtime topology changes. The comparison should cover dispatch and multi-stage
pipelines. The transducer arm needs no waker while actors are co-located, while a multi-worker
runtime adds coordination. This can inform co-location decisions, but does not argue for abolishing
threads.

### 7.2 `ports!`

The output word and its wiring are pure boilerplate, and one of them is quietly dangerous: a
port omitted from a hand-written `flush` is a message that vanishes with no error anywhere.
`ports!` generates both from a declaration:

```rust
ports! {
    App {
        engine: Render,        // parks the actor when full — the only delivery kind
        write: Echo,
        again: u32 [self],     // continuation: goes to the slot, not the wiring
    }
}
```

**Update, post-shedding-removal:** `[drop]` is gone. It had zero production users, and the
`ports!` port kinds it named (`Blocking`/`Droppable`/`self`) are now just `Blocking`/`self` — the
two delivery disciplines §3.1 now recognizes. `[drop]` in a port declaration is a named
compile-time panic ("droppable ports are gone; every port parks") rather than silently accepted
or a confusing parse error, so a stale declaration from before this change fails loudly at the
call site instead of quietly compiling into something else. A `[self]` port gets **no wiring
field at all** — a continuation cannot be attached to a queue even by mistake, and the generated
`flush` `debug_assert!`s that the scheduler lifted it first.

More than one `[self]` port is a compile-time panic, because the continuation slot holds
exactly one message.

Recommended first step: prove the runtime **before** touching the macro. Hand-write one actor in
the `handle → Out struct` form that fans out and parks on a full downstream ring, and confirm the
scheduler stages, partial-flushes, and resumes it correctly. Then generate that shape.

---

## 8. Paths not taken (the subtractive arc)

This design was reached by deletion. Recorded so it is not re-derived:

- **Kubernetes / kubelet / pods / ClusterIP** — a supervision metaphor masquerading as
  scheduling; welded actor to thread. Dropped (§1.1).
- **`poll_once` as public API** — leaked the scheduling strategy to the caller. Removed (§4).
- **Green-thread executor with dynamic spawn / work-stealing** — machinery for a 1000-actor
  fleet that is not the goal. The goal is a primitive.
- **Hidden `async` / coroutine macro (pc-in-`self`)** — both exist only to suspend a live stack
  mid-handler. Returning effects means there is no stack to suspend, so both are unnecessary.
- **`&mut Outbox` sink** — a returned value into a caller buffer is the same thing without the
  threaded parameter; the return reads as more transparent (effects-as-values).
- **A yield macro** — the self-port already yields; the type shape already forces frequent
  yielding. Nothing to enforce.
- **The Kubernetes supervision machinery** (`Kubelet`, `PodSlot`/`PodRegistry`, `ServiceHandle`,
  `RestartPolicy`, `PodPhase`'s unreachable phases) — ~1 500 lines implementing a cluster
  metaphor for a handful of in-process actors. Deleted outright rather than renamed. This entry
  originally left the door open for the restart policy and frequency gate to "return as a plain
  supervisor reading `Host::exits()` when something actually needs restarting," with `PodPhase`
  surviving as `Exit`. **That door is now closed too.** Every build profile in this workspace
  sets `panic = "abort"`, which means a "recoverable" `HandlerError` variant was never actually
  recoverable — nothing could unwind to a supervisor that might read an exit reason and decide
  to respawn. A supervisor that cannot unwind, restart, or resume is theater wearing the shape of
  one. `HandlerError` collapsed to a single variant, `Exit` and the whole `Host`
  supervision surface (`Supervision`, `Stuck`, `NodeId`, `Host::exits`/`Host::remove`,
  `HostOut::supervision`) were deleted, and every failure — a handler `Err`, or a `Wiring` flush
  discovering its target gone — panics at the point of discovery instead of being reported
  upward. Fail fast, fail loudly; there is no restart path left to wire one into.
- **A shared work-stealing run queue for green actors** — the obvious way to balance load, and
  the wrong default here. The measured win is *locality* (§7.1): co-locating a pipeline removes
  the cross-thread hop entirely. A shared queue reintroduces that hop for any edge whose
  endpoints land on different workers, and on a serially-dependent chain there is no parallelism
  to win back. Deferred until a workload shows real imbalance; ownership stays the default.
- **A shared-memory cross-process transport** (`Shared<T>` relative pointers, a `ShmSafe`
  marker bounding cross-process channels, an shm arena + alloc macro) — real, and it would
  have kept the rings fast across an address-space boundary. Dropped because nothing needs it:
  the actors that want process isolation are low-rate (a compiler actor is source in, artifact
  out), so ordinary messaging suffices, and the framebuffer that *would* have justified a
  shared segment is not crossing a process boundary. Adding a pointer-freeness discipline to
  the type system to serve a bandwidth problem we do not have is exactly the machinery this
  design keeps subtracting.

Each removal made the primitive more opinionated, not less capable. That is the tell.

---

## 9. Case study: auditing the pixelflow-runtime engine

`pixelflow-runtime/src/engine_troupe.rs` is the intended eventual consumer of this design, and
the stated end goal is to remove `EngineHandler` as a central mediator and let `driver`, `vsync`,
`rasterizer`, and `app` communicate directly. Auditing that file against the DAG rule before any
of this lands there surfaced findings worth recording so they are not rediscovered cold.

### 9.1 Four real cycles, held together by hand today

Every one of `EngineHandler`'s peer relationships is bidirectional:

- **engine ↔ vsync** — engine sends `RenderedResponse`/`VsyncCommand`; `VsyncActor` independently
  holds an `engine_handle` and sends `EngineData::VSync` ticks back (`vsync_actor.rs:138,261-272`).
  The existing comment calls this "for feedback loop" (`engine_troupe.rs:47`).
- **engine ↔ rasterizer** — engine sends `RenderRequest`; a forwarding thread reads responses and
  calls `engine_handle.send(EngineData::RenderComplete)` (`engine_troupe.rs:341-373`). The
  rasterizer is deliberately kept outside the `troupe!` macro's static topology via a bootstrap
  handshake, which is itself a sign this edge doesn't fit the current model.
- **engine ↔ app** — engine sends `RequestFrame`; app sends `EngineData::FromApp(AppData::
  RenderSurface)` back (`engine_troupe.rs:98,108,384-402`).
- **engine ↔ driver** — driver forwards `DisplayEvent`; engine sends `DisplayControl`/
  `DisplayData`, and `PresentComplete` hands the `Window` buffer back so engine can reuse it —
  the ping-pong buffer strategy is itself a resource-return cycle (`engine_troupe.rs:167-190`).

All four are 2-cycles among **blocking** sends: `ActorHandle::send` spin-yields on a full Data
ring (`lib.rs:761-775`) rather than returning or dropping. `Topology::validate` would reject
every one of them today.

This isn't hypothetical: `vsync_actor.rs:20-22` is a **global atomic token bucket**, decremented
before a tick and incremented on frame completion — an unenforced, hand-rolled instance of
exactly the credit-bounded edge §3.2 formalizes. `PendingRender.stale` (`engine_troupe.rs:37-
39,129-152`) is a hand-written droppable policy: discard a render superseded by a resize. Both
are the runtime already reaching for what `Credit` and a droppable delivery kind would have given
for free — this design isn't proposing new machinery so much as typing and checking machinery
that already exists informally. (The droppable kind itself did not survive contact with
production, though — see §3.1/§9.2: the runtime's one real shedding instance ended up bypassing
it rather than adopting it.)

### 9.2 Dropping is only safe for recoverable loss — an audit, not a rule (superseded)

**Update, post-shedding-removal:** `[drop]` is gone, so the answer to "which edges may drop" is
now *none* — every port parks. This section is kept for the audit trail (the reasoning below is
why shedding was never extended past the one real instance, and why that instance turned out to
bypass the mechanism rather than use it), not as live guidance for a delivery kind that no longer
exists.

`[drop]` was safe only for data whose loss the next message could recover from. In the audited
flow: vsync ticks themselves and a `RenderComplete` for an already-`stale` render were the
candidates. `PresentComplete` and a non-stale `RenderComplete` were never safe to `[drop]` — the
former is the only path the `Window` buffer returns on (drop it and the ping-pong buffer is gone,
forever, silently); the latter clears `pending_render` (drop it and the engine hangs waiting for
a response that was discarded). The type system could not tell "droppable frame" from "the only
copy of this buffer" apart, and that per-edge human judgment call turned out to be exactly the
gap: the one place production actually shed a message (the coordinator's FPS telemetry port) did
so by hand-rolling `try_send` outside `Delivery` entirely, not by declaring `[drop]` — an
abstraction whose one real-world instance bypasses it is not earning its keep, which is the
subtraction §3.1/§7.2 record.

### 9.3 Credit-bounded edges: resolved

Was open (§10 below, formerly here): does the topology need a third edge kind for request/
response? No — see §3.2. `Credit` alone is sufficient — no new `Topology` primitive, and (after
shedding's removal, §3.1) no droppable delivery kind either: a credit-bounded reply edge is a
plain blocking port whose park is provably unreachable.

### 9.4 What the audit reassures rather than worries about

- `EngineHandler.render_threads` ("work-stealing parallelism", `engine_troupe.rs:65-66`) is a
  real, present need for exactly the migratable/`Send`-bounded pool §5.2 carved out as the
  opt-in exception to owned-by-default. That split wasn't speculative.
- `VsyncActor`'s dedicated clock thread, sending explicit `Tick` messages specifically to avoid
  depending on `park` timing (`vsync_actor.rs:6-9`), **resolves** the open question about where
  timer ticks belong (previously listed in §10): a real actor sends ticks as ordinary messages;
  `park` does not need to synthesize them.
- The `Application` trait (a runtime-defined boundary wrapping an `ActorHandle`, so
  `pixelflow-runtime` stays generic over `core-term`'s concrete app type) is not a gap: the wire
  *message types* (`EngineEvent`, `AppData`, …) are already concrete within `pixelflow-runtime`.
  Only the *implementation* of `Application` is erased, not the port's type — `ports!` needs
  nothing new here.

### 9.5 Priority lanes: closed

Was the real gap: `Transducer::In` was one type, `Node` held one inbox — no Control/Management/
Data priority anywhere in the Mealy machinery, while the existing engine leans on exactly that
ordering to keep `Quit`/resize/key-input responsive under render load.

Closed by porting `ActorScheduler::handle_wake`'s drain algorithm rather than designing a new
one, per the direction given at the point this gap was found. `Transducer` now has `Control`/
`Management`/`Data` associated types (mirroring `ActorTypes`) and three step methods —
`step_control`/`step_management` default to the silent transition, so a single-lane actor still
writes one method and two `type X = !;` lines, exactly as `Host` already does for its
own `Actor` impl. `Node` holds three lanes (`RC`/`RM` default to [`NoLane`], a permanently-
disconnected stand-in, so every existing call site — `Node::new(actor, data, wiring)` — is
unchanged) and cycles Control(half) → Management → Control(half) → Data via a `Slot` state
machine, reusing `SchedulerParams` verbatim for the limits.

The one real translation decision: the old algorithm drains a *burst* of messages per lane per
wake, because nothing else shares that OS thread. `Node::poll` still does at most one message
per call — draining a burst here would let one green actor hog its `Host` for as long as its
burst limit allowed, which is exactly what `Host::sweep`'s per-node fairness exists to prevent.
So the same cycle is spread across many `poll()` calls instead of batched into one: the *ratio*
of attention across lanes is preserved, the *granularity* is not.

A continuation always resumes on the data lane — it is more work, not a control or management
signal — and still bypasses the lane cycle entirely, exactly as before.

**A bug the unit tests missed, that a benchmark caught.** A slot that finished a `poll()` sitting
exactly at its budget limit used to advance lazily — only when the *next* call found it still
there. With small limits and idle other lanes, that costs the wraparound its one spare
iteration, and a message could sit queued while `poll()` reported `Idle`. The existing tests
used small message counts and never wrapped a full cycle within them. The benchmark `bench_priority.rs` had a
drain-to-completion loop that did, immediately. Fixed by `Node::advance_if_exhausted`: roll over the
instant the budget is spent, not on the next call's discovery of it. A regression test was added
alongside the fix.

---

## 10. Open questions

- **Self-port as a named verb?** First-class `yield`/continuation syntax in the macro, or
  just "a port that points home." Vocabulary vs. emergent trick. (The runtime already treats it
  as distinct — it has its own slot — which argues for naming it.)
- **Burst cardinality.** A port fires at most once per step; bursts batch into one message
  (`ScreenOps(batch)`). Confirm no actor needs a port to emit a *variable number of distinct*
  messages per input (which would make that port carry a collection).
- **Eliding the wake syscall.** `GreenSender` rings the doorbell on every delivery. The
  doorbell coalesces, so this is cheap and correct, but a parked/running flag on the host would
  let a producer skip the ring entirely while the host is already sweeping — the trick mio uses
  for its eventfd. Worth measuring before adding.
- **`ports!` and three lanes.** The macro still only generates `Out`/`Wiring` from a port
  declaration; it does not yet touch `Transducer`'s `Control`/`Management`/`Data` associated
  types or the three `step_*` methods, which are still hand-written. Whether that is worth
  generating (e.g. from an `in { control: X, management: Y, data: Z }` block) depends on how
  verbose lane-aware actors turn out to be in practice.

Resolved: credit-bounded edges (§9.3, §3.2), timer ticks for the dedicated tier (§9.4, by
existing precedent), and priority lanes for `Transducer`/`Node` (§9.5) — kept out of this list;
see the case study for why.
