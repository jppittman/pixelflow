//! Mealy-transducer actors: the handler returns its output instead of sending it.
//!
//! An actor is a Mealy machine — `δ : State × Input → State × Output`. A step takes
//! `&mut self` (the state transition) and one input message, and **returns** the messages it
//! wants to emit. It never calls `send`, never blocks, and always runs to completion, so
//! there is no live stack to suspend: everything that survives between inputs is already in
//! `self`.
//!
//! The scheduler owns all sending. It takes the returned output, delivers each set port to
//! its target, and — when a target is full — keeps the undelivered remainder and declines to
//! step that actor again until the remainder drains. Backpressure is therefore a property of
//! the runtime, invisible to the handler author, and an actor can never outrun its slowest
//! consumer.
//!
//! Design: `docs/runtime/actor-scheduler-mealy-transducer.md`.
//!
//! # Status
//!
//! Prototype. This module proves the runtime semantics (stage → partial flush → park →
//! resume, and Control/Management/Data priority) by hand, before the
//! `troupe!`/typed-handle macros are retargeted to generate the port structs. It is additive:
//! the existing [`Actor`](crate::Actor) / [`ActorScheduler`](crate::ActorScheduler) path is
//! untouched.
//!
//! # The three pieces
//!
//! | Piece | Role |
//! |-------|------|
//! | [`Transducer`] | The actor: one step per input, `(state, input) → (state, output)` |
//! | [`Wiring`] | Where the output ports go. Delivers set ports; leaves blocked ones in place |
//! | [`Node`] | Scheduler-side: actor + inbox + wiring + the parked outbox |
//!
//! Splitting `Transducer` from `Wiring` is what makes the step pure: the actor produces
//! *values* and never holds a sender, so it is table-testable with no scheduler in the loop.
//!
//! # Priority
//!
//! Priority belongs to the inbox. [`Lanes::by_priority`] makes one [`Inbox`] of three lanes,
//! taking Control, Management, Control, then Data, with the burst limits of
//! [`ActorScheduler`](crate::ActorScheduler). A [`Node`] takes one message per poll, so a
//! mailbox in a [`RunQueue`](crate::RunQueue) never holds a worker for longer than one step
//! while others wait.

use std::marker::PhantomData;

use crate::HandlerError;
use crate::SchedulerParams;
use crate::spsc::{SpscSender, TryRecvError, TrySendError};

// ────────────────────────────────────────────────────────────────────────────
// The actor
// ────────────────────────────────────────────────────────────────────────────

/// A Mealy machine: one input symbol in, one output word out, state
/// mutated in place.
///
/// It is Mealy rather than Moore because the output is a function of state *and* input —
/// you echo the byte you just received. Moore would only see state.
///
/// The step is pure in the sense that matters: it performs no effects. `Ok(out)` describes
/// what should be emitted; `Err(e)` is a failed transition and emits nothing. "Emit *and*
/// warn" is deliberately not expressible — that is a message variant, not an error.
///
/// Input order is decided by the caller. No queues, timers, or lane tags are required.
pub trait Transducer {
    /// One observation.
    type Input;
    /// One result, which may itself be a product of optional effects.
    type Output;
    /// Consume exactly one input.
    fn step(&mut self, input: Self::Input) -> Result<Self::Output, HandlerError>;

    /// Pass each result directly to the next machine. Errors stop propagation;
    /// state changes already made by either machine are not rolled back.
    fn then<B: Transducer<Input = Self::Output>>(self, second: B) -> Then<Self, B>
    where
        Self: Sized,
    {
        Then {
            first: self,
            second,
        }
    }
    /// Lift a machine over optional input. An absent input leaves its state untouched.
    fn on_some(self) -> OnSome<Self>
    where
        Self: Sized,
    {
        OnSome(self)
    }
}

/// Conditional composition for a producer that sometimes emits no value.
pub struct OnSome<T>(T);
impl<T: Transducer> Transducer for OnSome<T> {
    type Input = Option<T::Input>;
    type Output = Option<T::Output>;
    fn step(&mut self, input: Self::Input) -> Result<Self::Output, HandlerError> {
        input.map(|value| self.0.step(value)).transpose()
    }
}

/// Two machines with a private synchronous edge. Only the final result is delivered.
pub struct Then<A, B> {
    first: A,
    second: B,
}
impl<A: Transducer, B: Transducer<Input = A::Output>> Transducer for Then<A, B> {
    type Input = A::Input;
    type Output = B::Output;
    fn step(&mut self, input: Self::Input) -> Result<Self::Output, HandlerError> {
        self.second.step(self.first.step(input)?)
    }
}

/// A message and the lane it came in on.
#[derive(Debug)]
pub enum Lane<C, M, D> {
    /// High-priority input.
    Control(C),
    /// Management input.
    Management(M),
    /// Normal input.
    Data(D),
}

/// Whether an output word was fully delivered.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Flush {
    /// Every set port was delivered; nothing remains.
    Done,
    /// At least one port could not be delivered (target full). The undelivered ports are
    /// still set in the output word, which the [`Node`] keeps as its parked outbox.
    Blocked,
    /// At least one target is **gone**. Like [`Blocked`](Flush::Blocked), the undelivered ports
    /// are **retained** in the output word — that is the load-bearing half of this variant.
    ///
    /// Previously a disconnected target was reported as [`Done`](Flush::Done), which consumed
    /// the message. For a port carrying a moved resource — the render pipeline's sole frame
    /// buffer, say — that silently destroyed it, and left the sender believing it had been
    /// delivered. Retaining the payload keeps the aftermath inspectable — in a core dump, if
    /// nowhere else — once [`Node`] turns this into a panic; see [`Node::poll`].
    ///
    /// This variant deliberately carries no policy of its own: it is how a [`Wiring`] *reports*
    /// a gone target. [`Node`] is what decides what a gone target means, and it panics.
    Disconnected,
}

/// Where an actor's output ports go.
///
/// Generated by the macro in the final design; hand-written here. An implementation takes
/// each set port out of the output word and tries to deliver it, **putting it back if the
/// target is full**. Ports are independent, so a partial flush is the natural behavior: the
/// ports that fit go now, the rest wait.
pub trait Wiring {
    /// The output word this wiring knows how to deliver.
    type Out;

    /// Deliver what fits. Clears delivered ports; leaves blocked ports set.
    fn flush(&mut self, out: &mut Self::Out) -> Flush;
}

/// A target a port can be delivered to: try once, hand the message back on refusal.
///
/// The scheduler owns send policy — a caller names a *target* (a lane's [`SpscSender`], an
/// [`ActorHandle`](crate::ActorHandle), a [`GreenSender`](crate::GreenSender)), never a
/// policy — so this is one trait implemented for each transport rather than three `send_port`-shaped
/// functions, one per target kind.
///
/// A mailbox whose message comes back [`Full`](TrySendError::Full) rests until the target has
/// room. The rings of [`crate::spsc`] see to that wake. A transport of another kind that can be
/// full must wake its sender itself.
pub trait PortTarget<T> {
    /// Try once. Hand the message back on refusal — the target was full or gone.
    fn try_deliver(&self, msg: T) -> Result<(), TrySendError<T>>;
}

impl<T> PortTarget<T> for std::sync::mpsc::Sender<T> {
    fn try_deliver(&self, msg: T) -> Result<(), TrySendError<T>> {
        self.send(msg)
            .map_err(|err| TrySendError::Disconnected(err.0))
    }
}

impl<T> PortTarget<T> for SpscSender<T> {
    fn try_deliver(&self, msg: T) -> Result<(), TrySendError<T>> {
        self.try_send(msg)
    }
}

/// Deliver one port. Every port parks — there is no shedding policy to choose.
///
/// The building block every generated `Wiring::flush` is made of.
///
/// Outcomes:
/// - **Delivered**, or the port was empty → [`Flush::Done`].
/// - **Target full** → the message is put back in `port`, [`Flush::Blocked`]. Retry when the
///   ring drains.
/// - **Target gone** → the message is **put back in `port`**, [`Flush::Disconnected`]. It is
///   deliberately *not* dropped: for a port carrying a moved resource, dropping here would
///   destroy it with nobody having decided to, while the sender believed it was delivered.
///   Blocking forever on a dead consumer would deadlock, so this reports rather than parks. The
///   retained payload has nowhere left to go — [`Node`] panics on this outcome — but it stays
///   inspectable, in a core dump if nowhere else, instead of vanishing with the panic.
pub fn send_port<T, Tgt: PortTarget<T>>(port: &mut Option<T>, target: &Tgt) -> Flush {
    let Some(msg) = port.take() else {
        return Flush::Done;
    };
    match target.try_deliver(msg) {
        Ok(()) => Flush::Done,
        Err(TrySendError::Full(msg)) => {
            *port = Some(msg);
            Flush::Blocked
        }
        // The target is gone. Put the message back rather than dropping it: for a port carrying
        // a moved resource, dropping here destroys it with nobody having decided to.
        Err(TrySendError::Disconnected(msg)) => {
            *port = Some(msg);
            Flush::Disconnected
        }
    }
}

/// Combine port outcomes. `Disconnected` outranks `Blocked` outranks `Done` — a dead peer is
/// news the caller needs even if another port merely filled up, and it does not resolve by
/// waiting the way backpressure does.
///
/// **Consumes the iterator fully; never short-circuits.** A hand-written `Wiring::flush` may
/// pass a lazy iterator of [`send_port`] calls, so returning early would skip the sends that
/// hadn't been evaluated yet. Since a disconnected port stays set in the outbox and is retried
/// from the front every time, those later ports would be starved permanently — which is exactly
/// the independent-port partial flush this module promises.
#[must_use]
pub fn all(outcomes: impl IntoIterator<Item = Flush>) -> Flush {
    let mut worst = Flush::Done;
    for outcome in outcomes {
        worst = match (worst, outcome) {
            (Flush::Disconnected, _) | (_, Flush::Disconnected) => Flush::Disconnected,
            (Flush::Blocked, _) | (_, Flush::Blocked) => Flush::Blocked,
            (Flush::Done, Flush::Done) => Flush::Done,
        };
    }
    worst
}

// ────────────────────────────────────────────────────────────────────────────
// The scheduler's view of an actor
// ────────────────────────────────────────────────────────────────────────────

/// What one [`Node::poll`] accomplished.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Step {
    /// Consumed an input and advanced the machine.
    Ran,
    /// Parked on backpressure: a target is full and the outbox still holds ports. The actor
    /// will not be stepped again until the outbox drains.
    Blocked,
    /// No input available. Nothing to do until a message arrives.
    Idle,
    /// Terminal: every lane disconnected. The actor is done and should be removed.
    ///
    /// The only inhabitant of what used to be `Exit` — a handler failure no longer produces a
    /// `Step` at all, because [`Node`] panics on it directly (see [`Node::poll`]) instead of
    /// returning a value describing the failure.
    Halted,
}

/// Pulling one input symbol. Implemented for the SPSC receiver; a trait so tests can drive a
/// node from a plain queue, and so an in-process worker can later use a non-atomic inbox.
pub trait Inbox {
    /// The symbol type.
    type Item;
    /// Take the next symbol, if any.
    fn take(&mut self) -> Result<Self::Item, TryRecvError>;
}

impl<T> Inbox for crate::spsc::SpscReceiver<T> {
    type Item = T;

    fn take(&mut self) -> Result<T, TryRecvError> {
        self.try_recv()
    }
}

/// An inbox with no producer: always reports [`TryRecvError::Disconnected`].
///
/// Stands in for one of the [`Lanes`] an actor does not use. Disconnected, not merely empty:
/// there will never be a sender, so the lanes that do have one decide when the actor halts.
pub struct NoLane<T>(PhantomData<T>);

impl<T> NoLane<T> {
    /// A permanently empty lane.
    #[must_use]
    pub fn new() -> Self {
        Self(PhantomData)
    }
}

impl<T> Default for NoLane<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> Inbox for NoLane<T> {
    type Item = T;

    fn take(&mut self) -> Result<T, TryRecvError> {
        Err(TryRecvError::Disconnected)
    }
}

/// Which lane is favored. Control has two turns a lap, so a control message that arrives
/// during the management turn is seen before data.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Turn {
    Control1,
    Management,
    Control2,
    Data,
}

impl Turn {
    const PER_LAP: usize = 4;

    fn next(self) -> Self {
        match self {
            Turn::Control1 => Turn::Management,
            Turn::Management => Turn::Control2,
            Turn::Control2 => Turn::Data,
            Turn::Data => Turn::Control1,
        }
    }
}

/// Three inboxes, one for each priority.
pub struct Lanes<RC, RM, RD> {
    /// Highest priority.
    pub control: RC,
    /// Middle priority.
    pub management: RM,
    /// Lowest priority, and the only lane every actor has.
    pub data: RD,
}

impl<RC: Inbox, RM: Inbox, RD: Inbox> Lanes<RC, RM, RD> {
    /// One inbox that takes from the lanes in priority order.
    ///
    /// Each lane keeps its turn for at most its burst limit in `params`, so no backlog starves
    /// another lane.
    #[must_use]
    pub fn by_priority(self, params: SchedulerParams) -> Prioritized<RC, RM, RD> {
        Prioritized {
            lanes: self,
            turn: Turn::Control1,
            taken: 0,
            control_limit: (params.control_burst_limit() / 2).max(1),
            management_limit: params.management_burst_limit().max(1),
            data_limit: params.default_data_burst_limit.max(1),
        }
    }
}

/// [`Lanes`] read in priority order. Made by [`Lanes::by_priority`].
pub struct Prioritized<RC, RM, RD> {
    lanes: Lanes<RC, RM, RD>,
    turn: Turn,
    /// Messages taken in this turn. Always below the turn's limit between calls: a spent turn
    /// ends at once, so one lap in [`Inbox::take`] always looks at every lane.
    taken: usize,
    /// Half the control burst, because control has two turns a lap.
    control_limit: usize,
    management_limit: usize,
    data_limit: usize,
}

impl<RC, RM, RD> Prioritized<RC, RM, RD> {
    fn end_turn(&mut self) {
        self.turn = self.turn.next();
        self.taken = 0;
    }
}

impl<RC: Inbox, RM: Inbox, RD: Inbox> Inbox for Prioritized<RC, RM, RD> {
    type Item = Lane<RC::Item, RM::Item, RD::Item>;

    /// Disconnected only once every lane is.
    fn take(&mut self) -> Result<Self::Item, TryRecvError> {
        let mut nothing = TryRecvError::Disconnected;
        for _ in 0..Turn::PER_LAP {
            let (limit, next) = match self.turn {
                Turn::Control1 | Turn::Control2 => (
                    self.control_limit,
                    self.lanes.control.take().map(Lane::Control),
                ),
                Turn::Management => (
                    self.management_limit,
                    self.lanes.management.take().map(Lane::Management),
                ),
                Turn::Data => (self.data_limit, self.lanes.data.take().map(Lane::Data)),
            };
            match next {
                Ok(msg) => {
                    self.taken += 1;
                    if self.taken >= limit {
                        self.end_turn();
                    }
                    return Ok(msg);
                }
                Err(TryRecvError::Empty) => nothing = TryRecvError::Empty,
                Err(TryRecvError::Disconnected) => {}
            }
            self.end_turn();
        }
        Err(nothing)
    }
}

/// The scheduler side of one actor: the machine, its inbox, its wiring, and its outbox.
///
/// The outbox is the entire suspension state. Because a step runs to completion, a parked
/// actor's `self` is always consistent — there is no half-finished handler to resume, only
/// undelivered messages to retry. That is why this design needs no coroutine machinery.
pub struct Node<T: Transducer, W, I> {
    actor: T,
    inbox: I,
    wiring: W,
    /// Undelivered ports from the last step. `Some` means parked.
    outbox: Option<T::Output>,
}

impl<T, W, I> Node<T, W, I>
where
    T: Transducer,
    W: Wiring<Out = T::Output>,
    I: Inbox<Item = T::Input>,
{
    /// Wire an actor to its inbox and its output ports.
    pub fn new(actor: T, inbox: I, wiring: W) -> Self {
        Self {
            actor,
            inbox,
            wiring,
            outbox: None,
        }
    }

    /// The actor, for inspection in tests.
    #[must_use]
    pub fn actor(&self) -> &T {
        &self.actor
    }

    /// Deliver what the last step left behind, then take at most one input and step.
    ///
    /// An actor whose outbox is not empty is never stepped. That is what makes backpressure
    /// propagate: a fast producer stops until its slow consumer catches up, without spinning
    /// and without losing a message.
    ///
    /// A step whose output parks still reports [`Step::Ran`], because an input was consumed.
    /// The next poll reports [`Step::Blocked`].
    ///
    /// # Panics
    ///
    /// Panics if the step fails or an output's target is gone. Every build profile aborts on
    /// panic, so nothing could recover from either. The undelivered output stays in the outbox
    /// for a core dump to show.
    pub fn poll(&mut self) -> Step {
        if self.deliver() == Flush::Blocked {
            return Step::Blocked;
        }
        let input = match self.inbox.take() {
            Ok(input) => input,
            Err(TryRecvError::Empty) => return Step::Idle,
            Err(TryRecvError::Disconnected) => return Step::Halted,
        };
        match self.actor.step(input) {
            Ok(out) => self.outbox = Some(out),
            Err(e) => e.panic(),
        }
        self.deliver();
        Step::Ran
    }

    /// Flush the outbox, and empty it once everything in it is delivered.
    fn deliver(&mut self) -> Flush {
        let Some(out) = &mut self.outbox else {
            return Flush::Done;
        };
        let flush = self.wiring.flush(out);
        match flush {
            Flush::Blocked => {}
            Flush::Disconnected => panic!("wiring target disconnected"),
            Flush::Done => self.outbox = None,
        }
        flush
    }
}

// ────────────────────────────────────────────────────────────────────────────
// Credit: bounding a request without a new port kind
// ────────────────────────────────────────────────────────────────────────────

/// Bounds how many messages a request edge may have outstanding, without needing a droppable
/// port kind.
///
/// A request/response pair — send a request, later receive its reply — is a cycle, which
/// [`Topology`] rejects among blocking edges. A blocking reply port is safe to close that cycle
/// with anyway, *if* the ring it targets can be
/// proven never to fill — which is exactly what `Credit` gives: the sender-side discipline that
/// keeps the ring below capacity, so the port's park is unreachable rather than avoided by
/// shedding.
///
/// The requester holds one `Credit` per edge, in its own `self` — never shared, never atomic,
/// touched only during that actor's own step:
///
/// - `try_consume` before deciding whether to set the request port. Refuse to emit rather than
///   emit past budget.
/// - `release` when the step that handles the corresponding reply runs — an ordinary input, on
///   whatever lane the reply arrives on.
///
/// As long as the constructor's `max` does not exceed the reply ring's capacity, and every
/// request is gated by `try_consume`, the physical ring can never fill from this edge — a park
/// on that edge would be a backstop for a bug, not a path the well-behaved system ever takes.
/// This replaces a hand-rolled global atomic token bucket (the kind a request/response actor
/// pair reaches for today) with per-edge, non-atomic, typed state — cheaper, because nothing
/// here is shared across threads, and checked, because a `Credit` that runs dry stops the
/// sender from even trying rather than trusting a convention.
#[derive(Debug, Clone, Copy)]
pub struct Credit {
    available: u32,
    max: u32,
}

impl Credit {
    /// A fresh budget of `max` outstanding requests.
    #[must_use]
    pub fn new(max: u32) -> Self {
        Self {
            available: max,
            max,
        }
    }

    /// Consume one unit of budget. `false` means: do not emit this request.
    #[must_use]
    pub fn try_consume(&mut self) -> bool {
        if self.available > 0 {
            self.available -= 1;
            true
        } else {
            false
        }
    }

    /// Return one unit, on receiving the reply that corresponds to an earlier `try_consume`.
    ///
    /// Saturates at `max` rather than panicking on a spurious extra release — a reply that
    /// somehow arrives twice should not poison every later request on this edge.
    pub fn release(&mut self) {
        self.available = (self.available + 1).min(self.max);
    }

    /// Requests currently in flight.
    #[must_use]
    pub fn outstanding(&self) -> u32 {
        self.max - self.available
    }
}

// ────────────────────────────────────────────────────────────────────────────
// Topology: blocking edges must form a DAG
// ────────────────────────────────────────────────────────────────────────────

/// A handle to an actor in a [`Topology`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ActorId(usize);

/// A cycle among blocking edges — the deadlock, caught at bootstrap.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Cycle {
    /// The actors in the cycle, in order. The last one closes back to the first.
    pub actors: Vec<&'static str>,
}

impl std::fmt::Display for Cycle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "blocking cycle: ")?;
        for name in &self.actors {
            write!(f, "{name} → ")?;
        }
        write!(f, "{}", self.actors.first().copied().unwrap_or("?"))
    }
}

impl std::error::Error for Cycle {}

/// The declared actor graph, validated once at bootstrap.
///
/// # Why a DAG
///
/// Two actors that can each block sending to the other deadlock as surely as a self-edge
/// does: A is parked because B's inbox is full, B is parked because A's inbox is full, and
/// the only actor that can drain either inbox is the one parked on the other. Bounded
/// dataflow networks call this *artificial deadlock*, and the classical fix (Parks' 1995
/// algorithm: detect global deadlock at runtime, then grow the smallest blocked buffer) buys
/// generality at the price of a runtime deadlock detector and buffers that silently grow.
///
/// A static topology does not need to pay that. The graph is known before anything runs, so
/// the cycle can be rejected at bootstrap by a topological sort — no runtime cost, no
/// detector, no growth. The rule:
///
/// > **Blocking edges must form a DAG.**
///
/// Request/response between two actors is therefore expressible only when the reply edge is
/// credit-bounded: the requester never has more requests outstanding than the reply ring
/// holds, so a blocking reply port can never actually find it full (§3.2 — see [`Credit`]).
#[derive(Debug, Default)]
pub struct Topology {
    names: Vec<&'static str>,
    blocking: Vec<(usize, usize)>,
}

impl Topology {
    /// A new, empty topology.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Declare an actor.
    pub fn actor(&mut self, name: &'static str) -> ActorId {
        self.names.push(name);
        ActorId(self.names.len() - 1)
    }

    /// Declare an edge that parks its producer when the target is full.
    ///
    /// # Panics
    ///
    /// Panics on a self-edge: an actor parked on its own full inbox is the only one that could
    /// drain it.
    pub fn blocking_edge(&mut self, from: ActorId, to: ActorId) {
        assert!(
            from != to,
            "blocking self-edge on {}: only the actor itself could drain the inbox it waits on",
            self.names[from.0]
        );
        self.blocking.push((from.0, to.0));
    }

    /// Check the blocking edges for cycles, and return a safe polling order.
    ///
    /// The order is topological: upstream before downstream, which drains a pipeline in one
    /// sweep instead of trickling one message per pass.
    ///
    /// # Errors
    ///
    /// Returns the offending [`Cycle`] if the blocking edges are not a DAG.
    pub fn validate(&self) -> Result<Vec<ActorId>, Cycle> {
        if let Some(cycle) = self.find_cycle() {
            return Err(Cycle {
                actors: cycle.into_iter().map(|i| self.names[i]).collect(),
            });
        }

        // Kahn's algorithm: repeatedly emit an actor with no unemitted predecessor.
        let n = self.names.len();
        let mut indegree = vec![0usize; n];
        for &(_, to) in &self.blocking {
            indegree[to] += 1;
        }
        let mut ready: Vec<usize> = (0..n).filter(|&i| indegree[i] == 0).collect();
        let mut order = Vec::with_capacity(n);
        while let Some(node) = ready.pop() {
            order.push(ActorId(node));
            for &(from, to) in &self.blocking {
                if from != node {
                    continue;
                }
                indegree[to] -= 1;
                if indegree[to] == 0 {
                    ready.push(to);
                }
            }
        }

        debug_assert_eq!(order.len(), n, "acyclic graph must order every actor");
        Ok(order)
    }

    /// Depth-first search for a cycle, returning the actors on it.
    ///
    /// Iterative rather than recursive so a pathological topology cannot overflow the stack.
    fn find_cycle(&self) -> Option<Vec<usize>> {
        #[derive(Clone, Copy, PartialEq)]
        enum Mark {
            Unseen,
            OnPath,
            Done,
        }

        let n = self.names.len();
        let mut mark = vec![Mark::Unseen; n];

        for start in 0..n {
            if mark[start] != Mark::Unseen {
                continue;
            }
            let mut path = vec![start];
            let mut stack = vec![(start, 0usize)];
            mark[start] = Mark::OnPath;

            while let Some(&mut (node, ref mut next)) = stack.last_mut() {
                let successor = self
                    .blocking
                    .iter()
                    .filter(|&&(from, _)| from == node)
                    .map(|&(_, to)| to)
                    .nth(*next);
                *next += 1;

                match successor {
                    Some(to) if mark[to] == Mark::OnPath => {
                        // `to` is on the current path, so the path from it to here is a cycle.
                        let at = path.iter().position(|&p| p == to)?;
                        return Some(path[at..].to_vec());
                    }
                    Some(to) if mark[to] == Mark::Unseen => {
                        mark[to] = Mark::OnPath;
                        path.push(to);
                        stack.push((to, 0));
                    }
                    Some(_) => {} // already fully explored
                    None => {
                        mark[node] = Mark::Done;
                        path.pop();
                        stack.pop();
                    }
                }
            }
        }
        None
    }
}

// ────────────────────────────────────────────────────────────────────────────
// Tests
// ────────────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spsc::spsc_channel;

    // ── An actor that fans out to two differently-typed targets ─────────────
    //
    // The terminal's shape: one input byte both echoes to the PTY writer and updates the
    // screen. A `Vec<Msg>` output would erase the distinction between the two target types;
    // a struct of typed ports keeps both statically checked.

    #[derive(Debug, PartialEq, Eq)]
    struct Render(u8);
    #[derive(Debug, PartialEq, Eq)]
    struct Echo(u8);

    #[derive(Default)]
    struct AppOut {
        engine: Option<Render>,
        write: Option<Echo>,
    }

    struct AppWiring {
        engine: SpscSender<Render>,
        write: SpscSender<Echo>,
    }

    impl Wiring for AppWiring {
        type Out = AppOut;

        fn flush(&mut self, out: &mut AppOut) -> Flush {
            all([
                send_port(&mut out.engine, &self.engine),
                send_port(&mut out.write, &self.write),
            ])
        }
    }

    /// Echoes printable bytes to both ports; swallows NUL (the silent transition).
    struct App {
        seen: u32,
    }

    impl Transducer for App {
        type Input = u8;
        type Output = AppOut;
        fn step(&mut self, byte: u8) -> Result<AppOut, HandlerError> {
            self.seen += 1;
            if byte == 0 {
                return Ok(AppOut::default());
            }
            Ok(AppOut {
                engine: Some(Render(byte)),
                write: Some(Echo(byte)),
            })
        }
    }

    struct Sum(u8);
    impl Transducer for Sum {
        type Input = u8;
        type Output = u8;
        fn step(&mut self, value: u8) -> Result<u8, HandlerError> {
            self.0 = self
                .0
                .checked_add(value)
                .ok_or_else(|| HandlerError::new("sum overflow"))?;
            Ok(self.0)
        }
    }

    #[test]
    fn composition_preserves_state_and_stops_on_error() {
        let mut composed = Sum(1).then(Sum(2)).then(Sum(0));
        assert_eq!(composed.step(3).unwrap(), 6);
        assert!(composed.step(255).is_err());
        assert_eq!(composed.step(1).unwrap(), 17);
    }

    #[test]
    fn parked_composition_never_replays_either_step() {
        let (tx, rx) = spsc_channel(4);
        let (engine, mut received) = spsc_channel(2);
        let (write, mut echoes) = spsc_channel(4);
        let mut node = Node::new(
            Sum(0).then(App { seen: 0 }),
            rx,
            AppWiring { engine, write },
        );
        for n in 1..=3 {
            tx.try_send(n).unwrap();
        }
        assert_eq!(node.poll(), Step::Ran);
        assert_eq!(node.poll(), Step::Ran);
        assert_eq!(node.poll(), Step::Ran);
        assert_eq!(node.poll(), Step::Blocked);
        assert_eq!(received.try_recv().unwrap(), Render(1));
        assert!(matches!(node.poll(), Step::Idle | Step::Ran));
        assert_eq!(received.try_recv().unwrap(), Render(3));
        assert_eq!(received.try_recv().unwrap(), Render(6));
        for n in [1, 3, 6] {
            assert_eq!(echoes.try_recv().unwrap(), Echo(n));
        }
        assert_eq!(node.actor().second.seen, 3);
        assert_eq!(node.actor().first.0, 6);
    }

    #[test]
    fn step_is_a_pure_function_of_state_and_input() {
        // The payoff of returning output instead of sending it: an actor is table-testable
        // with no scheduler, no wiring, and no mocked senders in the loop.
        let mut app = App { seen: 0 };

        let out = app.step(b'x').unwrap();
        assert_eq!(out.engine, Some(Render(b'x')));
        assert_eq!(out.write, Some(Echo(b'x')));

        let quiet = app.step(0).unwrap();
        assert!(quiet.engine.is_none() && quiet.write.is_none());

        assert_eq!(app.seen, 2, "state advanced on both inputs");
    }

    #[test]
    fn one_step_fans_out_to_both_typed_ports() {
        let (tx_in, rx_in) = spsc_channel::<u8>(4);
        let (tx_engine, mut rx_engine) = spsc_channel::<Render>(4);
        let (tx_write, mut rx_write) = spsc_channel::<Echo>(4);

        let mut node = Node::new(
            App { seen: 0 },
            rx_in,
            AppWiring {
                engine: tx_engine,
                write: tx_write,
            },
        );

        tx_in.try_send(b'q').unwrap();
        assert_eq!(node.poll(), Step::Ran);

        assert_eq!(rx_engine.try_recv().unwrap(), Render(b'q'));
        assert_eq!(rx_write.try_recv().unwrap(), Echo(b'q'));
    }

    #[test]
    fn empty_inbox_is_idle_and_does_not_step() {
        let (tx_in, rx_in) = spsc_channel::<u8>(4);
        let (tx_engine, _rx_engine) = spsc_channel::<Render>(4);
        let (tx_write, _rx_write) = spsc_channel::<Echo>(4);

        let mut node = Node::new(
            App { seen: 0 },
            rx_in,
            AppWiring {
                engine: tx_engine,
                write: tx_write,
            },
        );

        assert_eq!(node.poll(), Step::Idle);
        assert_eq!(node.actor().seen, 0);
        drop(tx_in);
    }

    // ── Backpressure: park on a full target, resume when it drains ──────────

    #[test]
    fn parks_on_full_target_and_does_not_step_again_until_it_drains() {
        // The core proof. A slow consumer must stop the producing actor mid-stream without
        // spinning, without dropping a message, and without leaving the actor's state
        // half-updated.
        let (tx_in, rx_in) = spsc_channel::<u8>(64);
        let (tx_engine, mut rx_engine) = spsc_channel::<Render>(2);
        let (tx_write, mut rx_write) = spsc_channel::<Echo>(64);

        let mut node = Node::new(
            App { seen: 0 },
            rx_in,
            AppWiring {
                engine: tx_engine,
                write: tx_write,
            },
        );

        for byte in b'a'..=b'h' {
            tx_in.try_send(byte).unwrap();
        }

        // Poll until the small engine ring backs up. Capacity is a power-of-two rounding of
        // the request, so drive it by behavior rather than assuming an exact count.
        let mut polls = 0;
        while node.poll() == Step::Ran {
            polls += 1;
            assert!(polls < 64, "engine ring should have filled by now");
        }
        assert_eq!(node.poll(), Step::Blocked, "parked on the full engine port");

        // While parked the actor must not advance: no input consumed, no state mutated.
        let seen_when_parked = node.actor().seen;
        for _ in 0..8 {
            assert_eq!(node.poll(), Step::Blocked);
        }
        assert_eq!(
            node.actor().seen,
            seen_when_parked,
            "parked actor was stepped"
        );

        // Drain the target: the parked outbox flushes and the actor advances again.
        while rx_engine.try_recv().is_ok() {}
        assert_eq!(node.poll(), Step::Ran, "resumed once the target drained");
        assert!(node.actor().seen > seen_when_parked);

        // Nothing was lost: every byte accepted so far reached the write port in order.
        let mut echoed = Vec::new();
        while let Ok(Echo(b)) = rx_write.try_recv() {
            echoed.push(b);
        }
        let expected: Vec<u8> = (b'a'..=b'h').take(echoed.len()).collect();
        assert_eq!(
            echoed, expected,
            "messages delivered in order, none dropped"
        );
    }

    #[test]
    fn a_blocked_port_does_not_hold_up_the_ports_that_fit() {
        // Ports are independent, so a partial flush delivers what it can. The write port
        // keeps flowing while the engine port is backed up.
        let (tx_in, rx_in) = spsc_channel::<u8>(64);
        let (tx_engine, _rx_engine) = spsc_channel::<Render>(2);
        let (tx_write, mut rx_write) = spsc_channel::<Echo>(64);

        let mut node = Node::new(
            App { seen: 0 },
            rx_in,
            AppWiring {
                engine: tx_engine,
                write: tx_write,
            },
        );

        for byte in b'a'..=b'f' {
            tx_in.try_send(byte).unwrap();
        }
        while node.poll() == Step::Ran {}

        let delivered = std::iter::from_fn(|| rx_write.try_recv().ok()).count();
        assert!(
            delivered >= 3,
            "write port should have kept flowing past the engine ring's capacity, got {delivered}"
        );
    }

    #[test]
    fn a_port_to_a_dead_target_reports_it_and_keeps_the_payload() {
        // This previously asserted `Flush::Done` with the payload consumed — a dead peer was
        // indistinguishable from a successful send. For a port carrying a moved resource that
        // silently destroyed it while the sender believed it had been delivered. Retention is
        // the point of the variant; the caller can still retry, hand off, or shut down with the
        // value in hand.
        let (tx, rx) = spsc_channel::<Render>(4);
        drop(rx);

        let mut port = Some(Render(1));
        assert_eq!(
            send_port(&mut port, &tx),
            Flush::Disconnected,
            "a gone target is reported, not silently swallowed"
        );
        assert!(port.is_some(), "and the payload stays recoverable");
    }

    #[test]
    fn disconnected_outranks_blocked_when_combining_outcomes() {
        // Backpressure resolves by waiting; a dead peer does not. If both happen in one flush
        // the caller needs to hear the one that won't fix itself.
        assert_eq!(
            all([Flush::Done, Flush::Blocked, Flush::Disconnected]),
            Flush::Disconnected
        );
        assert_eq!(all([Flush::Done, Flush::Blocked]), Flush::Blocked);
        assert_eq!(all([Flush::Done, Flush::Done]), Flush::Done);
    }

    // ── Credit: a request/response edge bounded without a new port kind ─────

    #[test]
    fn credit_exhausts_and_refuses_further_requests() {
        let mut credit = Credit::new(2);
        assert!(credit.try_consume());
        assert!(credit.try_consume());
        assert!(!credit.try_consume(), "budget of 2 must refuse the third");
        assert_eq!(credit.outstanding(), 2);
    }

    #[test]
    fn releasing_credit_restores_budget() {
        let mut credit = Credit::new(1);
        assert!(credit.try_consume());
        assert!(!credit.try_consume());

        credit.release();
        assert!(credit.try_consume(), "released budget must be usable again");
    }

    #[test]
    fn credit_saturates_at_max_rather_than_overflowing_on_a_spurious_release() {
        let mut credit = Credit::new(3);
        credit.release(); // no matching consume — must not push available above max
        credit.release();
        assert_eq!(credit.outstanding(), 0);
        assert!(credit.try_consume());
        assert!(credit.try_consume());
        assert!(credit.try_consume());
        assert!(
            !credit.try_consume(),
            "a spurious release must not grant extra budget"
        );
    }

    #[test]
    fn credit_gating_keeps_a_blocking_reply_edge_from_ever_parking() {
        // The property that makes a blocking port safe to close a credit-bounded cycle with:
        // as long as every send is gated by `try_consume` and max <= ring capacity, the ring
        // can never fill, so the park path this test's sibling exercises is never actually
        // reachable — safe because the park is unreachable, not because the port sheds.
        const RING_CAPACITY: u32 = 4;
        let (tx, mut rx) = spsc_channel::<Render>(RING_CAPACITY as usize);
        let mut credit = Credit::new(RING_CAPACITY);

        let mut sent = 0;
        for i in 0..64u8 {
            if !credit.try_consume() {
                break; // well-behaved: stop rather than send past budget
            }
            let mut port = Some(Render(i));
            assert_eq!(
                send_port(&mut port, &tx),
                Flush::Done,
                "gated by credit, so the ring never fills and the port never parks"
            );
            assert!(port.is_none());
            sent += 1;
        }

        assert_eq!(
            sent, RING_CAPACITY as usize,
            "stopped exactly at the ring's capacity"
        );
        assert_eq!(
            std::iter::from_fn(|| rx.try_recv().ok()).count(),
            RING_CAPACITY as usize,
            "every gated message actually arrived — the park was never reachable"
        );
    }

    #[test]
    fn without_credit_gating_the_same_port_parks_instead_of_deadlocking() {
        // The contrast case: an ungated sender that ignores the ring's real capacity finds the
        // port `Blocked` once the ring fills. That reachable park is exactly what `Credit`
        // exists to make unreachable in the well-behaved case above.
        let (tx, _rx) = spsc_channel::<Render>(4);

        let mut parked = false;
        for i in 0..64u8 {
            let mut port = Some(Render(i));
            if send_port(&mut port, &tx) == Flush::Blocked {
                assert!(port.is_some(), "a blocked port retains its message");
                parked = true;
                break;
            }
        }
        assert!(parked, "an ungated sender must have overrun the ring");
    }

    #[test]
    fn disconnected_inbox_halts_the_node() {
        let (tx_in, rx_in) = spsc_channel::<u8>(4);
        let (tx_engine, _rx_engine) = spsc_channel::<Render>(4);
        let (tx_write, _rx_write) = spsc_channel::<Echo>(4);

        let mut node = Node::new(
            App { seen: 0 },
            rx_in,
            AppWiring {
                engine: tx_engine,
                write: tx_write,
            },
        );

        drop(tx_in);
        assert_eq!(node.poll(), Step::Halted);
    }

    #[test]
    #[should_panic(expected = "boom")]
    fn a_failed_step_panics_without_emitting() {
        struct Boom;
        struct BoomWiring {
            out: SpscSender<u8>,
        }
        impl Wiring for BoomWiring {
            type Out = Option<u8>;
            fn flush(&mut self, out: &mut Option<u8>) -> Flush {
                send_port(out, &self.out)
            }
        }
        impl Transducer for Boom {
            type Input = u8;
            type Output = Option<u8>;
            fn step(&mut self, _: u8) -> Result<Option<u8>, HandlerError> {
                Err(HandlerError::new("boom"))
            }
        }

        let (tx_in, rx_in) = spsc_channel::<u8>(4);
        let (tx_out, _rx_out) = spsc_channel::<u8>(4);
        let mut node = Node::new(Boom, rx_in, BoomWiring { out: tx_out });

        tx_in.try_send(1).unwrap();
        node.poll();
    }

    /// Consuming an input whose output parks is still a step that ran. A queue that heard
    /// `Blocked` here would rest the mailbox without counting the work it just did.
    #[test]
    fn a_blocked_flush_still_reports_ran_for_the_consumed_input() {
        let (tx_in, rx_in) = spsc_channel::<u8>(4);
        let (tx_engine, mut rx_engine) = spsc_channel::<Render>(2);
        let (tx_write, _rx_write) = spsc_channel::<Echo>(8);
        while tx_engine.try_send(Render(0)).is_ok() {}

        let mut node = Node::new(
            App { seen: 0 },
            rx_in,
            AppWiring {
                engine: tx_engine,
                write: tx_write,
            },
        );

        tx_in.try_send(7).expect("room in the lane");
        assert_eq!(node.poll(), Step::Ran, "the input was consumed");
        assert_eq!(node.poll(), Step::Blocked, "the next poll finds the park");

        while rx_engine.try_recv().is_ok() {}
        assert_eq!(node.poll(), Step::Idle, "outbox flushed, lane empty");
        assert_eq!(
            rx_engine.try_recv().unwrap(),
            Render(7),
            "the parked word was delivered, not lost"
        );
    }

    #[test]
    #[should_panic(expected = "wiring target disconnected")]
    fn a_dead_target_panics_the_node() {
        let (tx_in, rx_in) = spsc_channel::<u8>(4);
        let (tx_engine, rx_engine) = spsc_channel::<Render>(2);
        let (tx_write, _rx_write) = spsc_channel::<Echo>(8);
        let mut node = Node::new(
            App { seen: 0 },
            rx_in,
            AppWiring {
                engine: tx_engine,
                write: tx_write,
            },
        );
        drop(rx_engine);
        tx_in.try_send(7).expect("room in the lane");
        node.poll();
    }

    // ── Priority lanes: ported from ActorScheduler::handle_wake ─────────────

    /// Records which lane each step came from. `Out = ()`: these tests are about input
    /// ordering, not output, so there is nothing to wire.
    struct LaneLog {
        seen: Vec<&'static str>,
    }

    struct NoWiring;
    impl Wiring for NoWiring {
        type Out = ();
        fn flush(&mut self, (): &mut ()) -> Flush {
            Flush::Done
        }
    }

    impl Transducer for LaneLog {
        type Input = crate::mealy::Lane<(), (), ()>;
        type Output = ();
        fn step(&mut self, input: Self::Input) -> Result<Self::Output, HandlerError> {
            match input {
                crate::mealy::Lane::Control(()) => {
                    self.seen.push("C");
                    Ok(())
                }
                crate::mealy::Lane::Management(()) => {
                    self.seen.push("M");
                    Ok(())
                }
                crate::mealy::Lane::Data(()) => {
                    self.seen.push("D");
                    Ok(())
                }
            }
        }
    }

    #[test]
    fn one_message_per_lane_drains_control_then_management_then_data() {
        let (tx_c, rx_c) = spsc_channel::<()>(4);
        let (tx_m, rx_m) = spsc_channel::<()>(4);
        let (tx_d, rx_d) = spsc_channel::<()>(4);

        let mut node = Node::new(
            LaneLog { seen: Vec::new() },
            Lanes {
                control: rx_c,
                management: rx_m,
                data: rx_d,
            }
            .by_priority(SchedulerParams::DEFAULT),
            NoWiring,
        );

        tx_c.try_send(()).unwrap();
        tx_m.try_send(()).unwrap();
        tx_d.try_send(()).unwrap();

        for _ in 0..3 {
            assert_eq!(node.poll(), Step::Ran);
        }
        assert_eq!(
            node.actor().seen,
            vec!["C", "M", "D"],
            "one message per lane must drain in priority order"
        );
    }

    #[test]
    fn control_backlog_does_not_starve_data_forever() {
        // The property `ActorScheduler::handle_wake`'s half-control/mgmt/half-control/data
        // split exists for: with control_burst_limit=2 (half=1) and no management traffic,
        // control gets two turns per cycle (Control1, Control2) before data gets one — so
        // data is guaranteed a turn every cycle, however deep the control backlog runs.
        let params = SchedulerParams {
            control_mgmt_buffer_size: 1,
            control_burst_multiplier: 2, // control_burst_limit = 2, half = 1
            management_burst_multiplier: 1,
            default_data_burst_limit: 1,
            ..SchedulerParams::DEFAULT
        };

        let (tx_c, rx_c) = spsc_channel::<()>(64);
        let (_tx_m, rx_m) = spsc_channel::<()>(4);
        let (tx_d, rx_d) = spsc_channel::<()>(4);

        let mut node = Node::new(
            LaneLog { seen: Vec::new() },
            Lanes {
                control: rx_c,
                management: rx_m,
                data: rx_d,
            }
            .by_priority(params),
            NoWiring,
        );

        for _ in 0..5 {
            tx_c.try_send(()).unwrap();
        }
        tx_d.try_send(()).unwrap();

        for _ in 0..3 {
            assert_eq!(node.poll(), Step::Ran);
        }
        assert_eq!(
            node.actor().seen,
            vec!["C", "C", "D"],
            "data must be served after one cycle (2 control), not after the whole backlog"
        );
    }

    #[test]
    fn management_backlog_does_not_starve_data_forever() {
        // Mirrors control_backlog_does_not_starve_data_forever: with management_limit=1 and
        // no control traffic, a deep management backlog must still yield to data after one
        // message, not hog the node until the backlog drains.
        let params = SchedulerParams {
            control_mgmt_buffer_size: 1,
            control_burst_multiplier: 1,
            management_burst_multiplier: 1, // management_burst_limit = 1
            default_data_burst_limit: 1,
            ..SchedulerParams::DEFAULT
        };

        let (_tx_c, rx_c) = spsc_channel::<()>(4);
        let (tx_m, rx_m) = spsc_channel::<()>(64);
        let (tx_d, rx_d) = spsc_channel::<()>(4);

        let mut node = Node::new(
            LaneLog { seen: Vec::new() },
            Lanes {
                control: rx_c,
                management: rx_m,
                data: rx_d,
            }
            .by_priority(params),
            NoWiring,
        );

        for _ in 0..5 {
            tx_m.try_send(()).unwrap();
        }
        tx_d.try_send(()).unwrap();

        for _ in 0..2 {
            assert_eq!(node.poll(), Step::Ran);
        }
        assert_eq!(
            node.actor().seen,
            vec!["M", "D"],
            "data must be served right after management's one-message turn, not after the \
             whole backlog"
        );
    }

    #[test]
    fn data_backlog_does_not_starve_control_forever() {
        // The mirror image of control_backlog_does_not_starve_data_forever: data is served
        // last in the lap and has no split turn the way control does, so a deep data backlog
        // is the one most likely to silently monopolise the node if its own burst limit isn't
        // actually enforced. With data_limit=2 and a control backlog, control must reclaim the
        // node after exactly 2 data messages, not be starved for the rest of the backlog.
        let params = SchedulerParams {
            control_mgmt_buffer_size: 1,
            control_burst_multiplier: 1, // control_half_limit = 1
            management_burst_multiplier: 1,
            default_data_burst_limit: 2,
            ..SchedulerParams::DEFAULT
        };

        let (tx_c, rx_c) = spsc_channel::<()>(64);
        let (_tx_m, rx_m) = spsc_channel::<()>(4);
        let (tx_d, rx_d) = spsc_channel::<()>(64);

        let mut node = Node::new(
            LaneLog { seen: Vec::new() },
            Lanes {
                control: rx_c,
                management: rx_m,
                data: rx_d,
            }
            .by_priority(params),
            NoWiring,
        );

        for _ in 0..3 {
            tx_c.try_send(()).unwrap();
        }
        for _ in 0..5 {
            tx_d.try_send(()).unwrap();
        }

        for _ in 0..5 {
            assert_eq!(node.poll(), Step::Ran);
        }
        assert_eq!(
            node.actor().seen,
            vec!["C", "C", "D", "D", "C"],
            "control must get its next turn after data's 2-message burst limit, not be \
             starved by the rest of the data backlog"
        );
    }

    // Regression: half_control = control_burst_limit / 2 used to truncate to 0 when the
    // burst limit was 1, and a zero-limit slot could never make progress (mirrors
    // control_lane_progresses_with_burst_limit_one in lib.rs for the OS-thread scheduler).
    #[test]
    fn control_lane_progresses_with_burst_limit_one() {
        let params = SchedulerParams {
            control_mgmt_buffer_size: 1,
            control_burst_multiplier: 1, // control_burst_limit == 1
            ..SchedulerParams::DEFAULT
        };
        assert_eq!(params.control_burst_limit(), 1);

        let (tx_c, rx_c) = spsc_channel::<()>(4);
        let (_tx_m, rx_m) = spsc_channel::<()>(4);
        let (_tx_d, rx_d) = spsc_channel::<()>(4);

        let mut node = Node::new(
            LaneLog { seen: Vec::new() },
            Lanes {
                control: rx_c,
                management: rx_m,
                data: rx_d,
            }
            .by_priority(params),
            NoWiring,
        );

        tx_c.try_send(()).unwrap();
        assert_eq!(node.poll(), Step::Ran);
        assert_eq!(
            node.actor().seen,
            vec!["C"],
            "control message was never processed with control_burst_limit == 1"
        );
    }

    #[test]
    fn halts_only_once_every_lane_is_disconnected() {
        let (tx_c, rx_c) = spsc_channel::<()>(4);
        let (tx_m, rx_m) = spsc_channel::<()>(4);
        let (tx_d, rx_d) = spsc_channel::<()>(4);

        let mut node = Node::new(
            LaneLog { seen: Vec::new() },
            Lanes {
                control: rx_c,
                management: rx_m,
                data: rx_d,
            }
            .by_priority(SchedulerParams::DEFAULT),
            NoWiring,
        );

        drop(tx_c);
        drop(tx_m);
        // data's sender is still alive but has sent nothing: Empty, not Disconnected, so the
        // node must stay Idle rather than halt on a partial disconnect.
        assert_eq!(node.poll(), Step::Idle);

        drop(tx_d);
        assert_eq!(node.poll(), Step::Halted);
    }

    // Regression: a slot that finishes a poll() sitting exactly at its limit (e.g. Data,
    // after delivering the one message its budget allowed) used to advance lazily — only
    // when the *next* call found it still there. With small limits and idle control/
    // management lanes, that costs the wraparound its one spare iteration: the call that
    // should re-check Data instead spends its four iterations on Control1 (advance off the
    // exhausted slot), Management, Control2, and lands back on a *fresh* Data one iteration
    // too late to actually check it — reporting Idle with a message still queued. Caught by
    // `bench_priority.rs`'s drain loop, which (unlike the small fixed poll counts above)
    // keeps calling `poll` until every message is gone and so was long enough to wrap.
    #[test]
    fn many_data_messages_drain_steadily_with_idle_control_and_management() {
        let params = SchedulerParams {
            control_mgmt_buffer_size: 1,
            control_burst_multiplier: 2,
            management_burst_multiplier: 1,
            default_data_burst_limit: 1,
            ..SchedulerParams::DEFAULT
        };

        let (_tx_c, rx_c) = spsc_channel::<()>(4);
        let (_tx_m, rx_m) = spsc_channel::<()>(4);
        let (tx_d, rx_d) = spsc_channel::<()>(64);

        let mut node = Node::new(
            LaneLog { seen: Vec::new() },
            Lanes {
                control: rx_c,
                management: rx_m,
                data: rx_d,
            }
            .by_priority(params),
            NoWiring,
        );

        const MESSAGES: usize = 50;
        for _ in 0..MESSAGES {
            tx_d.try_send(()).unwrap();
        }

        for i in 0..MESSAGES {
            assert_eq!(
                node.poll(),
                Step::Ran,
                "message {i} of {MESSAGES}: control/management are merely empty, not \
                 disconnected, so this must never report Idle with data still queued"
            );
        }
        assert_eq!(node.actor().seen.len(), MESSAGES);
    }

    // ── Topology: cycles are a bootstrap error, not a runtime deadlock ──────

    #[test]
    fn a_pipeline_validates_and_orders_upstream_first() {
        let mut topo = Topology::new();
        let read = topo.actor("read");
        let parse = topo.actor("parse");
        let app = topo.actor("app");
        topo.blocking_edge(read, parse);
        topo.blocking_edge(parse, app);

        let order = topo.validate().expect("a pipeline is a DAG");
        let position = |id: ActorId| order.iter().position(|&o| o == id).unwrap();
        assert!(position(read) < position(parse), "upstream polls first");
        assert!(position(parse) < position(app));
    }

    #[test]
    fn a_blocking_cycle_is_rejected_with_the_cycle_named() {
        let mut topo = Topology::new();
        let app = topo.actor("app");
        let compiler = topo.actor("compiler");
        topo.blocking_edge(app, compiler); // request
        topo.blocking_edge(compiler, app); // reply — closes the cycle

        let cycle = topo
            .validate()
            .expect_err("mutual blocking must be rejected");
        assert_eq!(cycle.actors.len(), 2);
        assert!(cycle.actors.contains(&"app") && cycle.actors.contains(&"compiler"));
        assert!(
            cycle.to_string().contains("app"),
            "the message must name the cycle, got {cycle}"
        );
    }

    #[test]
    fn a_longer_cycle_is_found() {
        let mut topo = Topology::new();
        let a = topo.actor("a");
        let b = topo.actor("b");
        let c = topo.actor("c");
        let d = topo.actor("d");
        topo.blocking_edge(a, b);
        topo.blocking_edge(b, c);
        topo.blocking_edge(c, d);
        topo.blocking_edge(d, b); // b → c → d → b

        let cycle = topo
            .validate()
            .expect_err("three-actor cycle must be caught");
        assert_eq!(cycle.actors.len(), 3, "got {cycle}");
        assert!(
            !cycle.actors.contains(&"a"),
            "a is upstream, not on the cycle"
        );
    }

    #[test]
    fn a_diamond_is_acyclic() {
        let mut topo = Topology::new();
        let src = topo.actor("src");
        let left = topo.actor("left");
        let right = topo.actor("right");
        let sink = topo.actor("sink");
        topo.blocking_edge(src, left);
        topo.blocking_edge(src, right);
        topo.blocking_edge(left, sink);
        topo.blocking_edge(right, sink);

        let order = topo.validate().expect("a diamond is a DAG");
        assert_eq!(order.len(), 4);
        let position = |id: ActorId| order.iter().position(|&o| o == id).unwrap();
        assert!(position(src) < position(sink));
    }

    #[test]
    #[should_panic(expected = "blocking self-edge on solo")]
    fn a_blocking_self_edge_is_rejected_at_declaration() {
        let mut topo = Topology::new();
        let solo = topo.actor("solo");
        topo.blocking_edge(solo, solo);
    }
}
