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
//! resume, self-port yield, and Control/Management/Data priority) by hand, before the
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
//! | [`Node`] | Scheduler-side: actor + three lanes + wiring + the parked outbox |
//!
//! Splitting `Transducer` from `Wiring` is what makes the step pure: the actor produces
//! *values* and never holds a sender, so it is table-testable with no scheduler in the loop.
//!
//! # Priority
//!
//! `Node` drains its three lanes in the same Control > Management > Data order, with the same
//! burst-limit ratio, as [`ActorScheduler`](crate::ActorScheduler)'s `handle_wake` — ported,
//! not redesigned, because a queued actor that needs input responsiveness under load has
//! exactly the same starvation hazard a dedicated-thread one does. The only difference is
//! granularity: the OS-thread scheduler drains a whole burst per wake; `Node::poll` drains one
//! message per call, so a mailbox in a [`RunQueue`](crate::RunQueue) never holds a worker for
//! longer than one step while others wait.
//!
//! # Yielding
//!
//! A port addressed to the actor's own inbox is the yield. Emitting a continuation to
//! yourself and returning lets the scheduler run everyone else before feeding you your own
//! message back. No coroutine, no `async`, no program counter — just a self-edge.

use std::marker::PhantomData;

use crate::HandlerError;
use crate::SchedulerParams;
use crate::spsc::{SpscSender, TryRecvError, TrySendError};
use crate::{ActorStatus, SystemStatus};

// ────────────────────────────────────────────────────────────────────────────
// The actor
// ────────────────────────────────────────────────────────────────────────────

/// A Mealy machine on three priority lanes: one input symbol in, one output word out, state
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

/// A scheduler can expose lane identity when a consumer explicitly requests it.
#[derive(Debug)]
pub enum Lane<C, M, D> {
    /// High-priority input.
    Control(C),
    /// Management input.
    Management(M),
    /// Normal input.
    Data(D),
}

/// Map the scheduler's three independent message types into the machine's vocabulary.
pub struct Routes<C, M, D, I> {
    /// Lift a control message.
    pub control: fn(C) -> I,
    /// Lift a management message.
    pub management: fn(M) -> I,
    /// Lift a data message.
    pub data: fn(D) -> I,
}
/// Optional native event source installed on a dedicated driver.
pub type OsStep<T> =
    fn(&mut T, SystemStatus) -> Result<(<T as Transducer>::Output, ActorStatus), HandlerError>;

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
/// Stands in for a lane a [`Transducer`] does not use, so [`Node::new`] can wire a data-only
/// actor without a real control or management channel. Disconnected, not merely empty, is the
/// honest state — there is not, and will never be, a sender for this lane — and it is what
/// makes [`Node`]'s halt condition ("every lane disconnected") correct for a single-lane actor:
/// it reduces to exactly "the data lane disconnected," since control/management already report
/// disconnected unconditionally.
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

/// Which of the three lanes [`Node::poll`] is currently favoring, and for how long, before it
/// rotates to the next.
///
/// Mirrors `ActorScheduler::handle_wake`'s exact cycle — control (half budget) → management
/// (full budget) → control (half budget again) → data (full budget) — ported to run one
/// message at a time across many `poll()` calls instead of batched into one call. Control gets
/// two turns per cycle so that anything arriving while management is favored is still seen
/// promptly, without giving control the whole cycle and starving data.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Slot {
    Control1,
    Management,
    Control2,
    Data,
}

impl Slot {
    fn next(self) -> Self {
        match self {
            Slot::Control1 => Slot::Management,
            Slot::Management => Slot::Control2,
            Slot::Control2 => Slot::Data,
            Slot::Data => Slot::Control1,
        }
    }
}

/// The three inbox lanes a lane-aware [`Node`] reads from, bundled so
/// [`Node::new_with_lanes`] takes one argument instead of three.
pub struct Lanes<RC, RM, RD> {
    /// Highest priority.
    pub control: RC,
    /// Middle priority.
    pub management: RM,
    /// Lowest priority, and the only lane every actor has.
    pub data: RD,
}

/// The scheduler side of one actor: the machine, its three lanes, its wiring, and its outbox.
///
/// The outbox is the entire suspension state. Because a step runs to completion, a parked
/// actor's `self` is always consistent — there is no half-finished handler to resume, only
/// undelivered messages to retry. That is why this design needs no coroutine machinery.
///
/// `RC`/`RM` default to [`NoLane`] — a data-only actor is `Node<T, W, RD>`, exactly the call
/// shape every single-lane actor already uses. A lane-aware actor spells out all five
/// parameters (or, in practice, just calls [`Node::new_with_lanes`] and lets inference fill
/// them in).
pub struct Node<
    T: Transducer,
    W: Wiring<Out = T::Output>,
    RD: Inbox,
    RC: Inbox = NoLane<!>,
    RM: Inbox = NoLane<!>,
> {
    actor: T,
    routes: Routes<RC::Item, RM::Item, RD::Item, T::Input>,
    resume: fn(&mut T::Output) -> Option<T::Input>,
    os: Option<OsStep<T>>,
    control: RC,
    management: RM,
    data: RD,
    wiring: W,
    /// Undelivered ports from the last step. `Some` means parked.
    outbox: Option<T::Output>,
    /// The self-addressed continuation: capacity exactly one, drained before any lane.
    ///
    /// This is the whole of the deadlock argument. A step consumes at most one continuation
    /// and produces at most one (the output word has a single slot per port), and the slot is
    /// emptied immediately before the step that could refill it — so it can never be full
    /// when written, can never block, and can never park. A self-edge routed through a
    /// *queue* instead would deadlock the moment that queue filled: the only actor that can
    /// drain it is the one parked on writing to it.
    continuation: Option<T::Input>,
    /// Steps taken. Lets tests assert that a parked actor is genuinely not stepped.
    steps: u64,
    /// Current position in the control/management/control/data cycle.
    slot: Slot,
    /// Messages taken in the current `slot` visit, toward that slot's limit.
    slot_progress: usize,
    control_half_limit: usize,
    management_limit: usize,
    data_limit: usize,
}

impl<T, W, RD, RC, RM> Node<T, W, RD, RC, RM>
where
    T: Transducer,
    W: Wiring<Out = T::Output>,
    RD: Inbox,
    RC: Inbox,
    RM: Inbox,
{
    /// Extract a self-addressed input before delivering external effects.
    pub fn with_continuation(mut self, resume: fn(&mut T::Output) -> Option<T::Input>) -> Self {
        self.resume = resume;
        self
    }
    /// Install an OS bridge for dedicated execution. A `RunQueue` never polls it.
    pub fn with_os(mut self, os: OsStep<T>) -> Self {
        self.os = Some(os);
        self
    }

    /// Wire an actor to all three lanes, its output ports, and burst-limit config.
    ///
    /// Reuses [`SchedulerParams`] verbatim, including its `default_data_burst_limit` — the
    /// same config type, the same `control_burst_limit()`/`management_burst_limit()` the
    /// dedicated-thread scheduler uses — so a lane-aware green actor is tuned exactly like an
    /// OS-thread one, rather than by a second, parallel set of knobs. Override the data limit
    /// the same way any `SchedulerParams` field is overridden: `SchedulerParams { default_data_
    /// burst_limit: n, ..SchedulerParams::DEFAULT }`.
    pub fn new_with_lanes(
        actor: T,
        lanes: Lanes<RC, RM, RD>,
        wiring: W,
        params: SchedulerParams,
    ) -> Self
    where
        T: Transducer<Input = Lane<RC::Item, RM::Item, RD::Item>>,
    {
        Self::routed(
            actor,
            lanes,
            wiring,
            params,
            Routes {
                control: Lane::Control,
                management: Lane::Management,
                data: Lane::Data,
            },
        )
    }

    /// Supply the lane mapping at the scheduling boundary.
    pub fn routed(
        actor: T,
        lanes: Lanes<RC, RM, RD>,
        wiring: W,
        params: SchedulerParams,
        routes: Routes<RC::Item, RM::Item, RD::Item, T::Input>,
    ) -> Self {
        Self {
            actor,
            routes,
            resume: |_| None,
            os: None,
            control: lanes.control,
            management: lanes.management,
            data: lanes.data,
            wiring,
            outbox: None,
            continuation: None,
            steps: 0,
            slot: Slot::Control1,
            slot_progress: 0,
            control_half_limit: (params.control_burst_limit() / 2).max(1),
            management_limit: params.management_burst_limit(),
            data_limit: params.default_data_burst_limit.max(1),
        }
    }

    /// Steps taken so far.
    #[must_use]
    pub fn steps(&self) -> u64 {
        self.steps
    }

    /// The actor, for inspection in tests.
    #[must_use]
    pub fn actor(&self) -> &T {
        &self.actor
    }

    /// Drain the outbox, then take at most one input — from the continuation slot, or from
    /// whichever lane the priority cycle currently favors — and step.
    ///
    /// Ordering is the whole contract:
    ///
    /// 1. **Flush the outbox before consuming an input**, and never step an actor whose
    ///    outbox is non-empty. That is what makes backpressure propagate — a fast producer
    ///    stops advancing until its slow consumer catches up, without spinning and without
    ///    losing a message.
    /// 2. **Take the continuation before any lane**, so a machine finishes the work unit it
    ///    started before accepting new work. That bounds the number of half-finished
    ///    computations in flight at one.
    /// 3. **Consult lanes in Control > Management > Data order**, budget-limited exactly like
    ///    `ActorScheduler::handle_wake`, so control cannot starve data forever but does not
    ///    wait behind it either.
    /// 4. **Lift the continuation out of the output word before flushing**, so the self-edge
    ///    never reaches [`Wiring`] and so the slot is empty at the moment it is written.
    pub fn poll(&mut self) -> Step {
        if let Some(pending) = &mut self.outbox {
            match self.wiring.flush(pending) {
                Flush::Blocked => return Step::Blocked,
                // The retry target is gone for good and nobody is left to hand the finding to,
                // so this fails fast rather than surfacing a value. The payload stays retained
                // in `self.outbox` right up to the abort, for a core dump to show.
                Flush::Disconnected => panic!("wiring target disconnected"),
                Flush::Done => {}
            }
            self.outbox = None;
        }

        if let Some(resumed) = self.continuation.take() {
            return self.dispatch(|actor| actor.step(resumed));
        }

        // One full lap visits Control1, Management, Control2, and Data exactly once,
        // regardless of which slot the cycle happens to be sitting on when this call starts —
        // Slot::next() is a 4-cycle, so four steps always covers all four positions. This
        // relies on `advance_if_exhausted` never leaving `self.slot` pointing at an
        // already-spent slot between calls; without it, the first iteration of the *next*
        // call would be spent discovering that instead of checking a lane, and one of the
        // four real positions would go unchecked.
        let mut control_disconnected = false;
        let mut management_disconnected = false;
        let mut data_disconnected = false;

        for _ in 0..4 {
            let limit = match self.slot {
                Slot::Control1 | Slot::Control2 => self.control_half_limit,
                Slot::Management => self.management_limit,
                Slot::Data => self.data_limit,
            };

            if self.slot_progress >= limit {
                self.slot = self.slot.next();
                self.slot_progress = 0;
                continue;
            }

            match self.slot {
                Slot::Control1 | Slot::Control2 => match self.control.take() {
                    Ok(msg) => {
                        self.slot_progress += 1;
                        self.advance_if_exhausted(limit);
                        let input = (self.routes.control)(msg);
                        return self.dispatch(|actor| actor.step(input));
                    }
                    Err(TryRecvError::Empty) => {
                        self.slot = self.slot.next();
                        self.slot_progress = 0;
                    }
                    Err(TryRecvError::Disconnected) => {
                        control_disconnected = true;
                        self.slot = self.slot.next();
                        self.slot_progress = 0;
                    }
                },
                Slot::Management => match self.management.take() {
                    Ok(msg) => {
                        self.slot_progress += 1;
                        self.advance_if_exhausted(limit);
                        let input = (self.routes.management)(msg);
                        return self.dispatch(|actor| actor.step(input));
                    }
                    Err(TryRecvError::Empty) => {
                        self.slot = self.slot.next();
                        self.slot_progress = 0;
                    }
                    Err(TryRecvError::Disconnected) => {
                        management_disconnected = true;
                        self.slot = self.slot.next();
                        self.slot_progress = 0;
                    }
                },
                Slot::Data => match self.data.take() {
                    Ok(msg) => {
                        self.slot_progress += 1;
                        self.advance_if_exhausted(limit);
                        let input = (self.routes.data)(msg);
                        return self.dispatch(|actor| actor.step(input));
                    }
                    Err(TryRecvError::Empty) => {
                        self.slot = self.slot.next();
                        self.slot_progress = 0;
                    }
                    Err(TryRecvError::Disconnected) => {
                        data_disconnected = true;
                        self.slot = self.slot.next();
                        self.slot_progress = 0;
                    }
                },
            }
        }

        if control_disconnected && management_disconnected && data_disconnected {
            Step::Halted
        } else {
            Step::Idle
        }
    }

    /// Roll over to the next slot the instant the current one's budget is spent.
    ///
    /// Load-bearing for the loop in `poll`: it visits at most 4 slots per call on the
    /// assumption that whichever slot `self.slot` names when a call *begins* still has room
    /// (so checking it costs one iteration, not one to discover it's exhausted and a second
    /// to actually check the slot after it). A successful take is the only place progress
    /// grows, so it is the only place this can be left undone — advancing lazily, only when
    /// the *next* call finds the old slot still sitting at its limit, costs the extra
    /// iteration that visiting all 4 slots doesn't have room for.
    fn advance_if_exhausted(&mut self, limit: usize) {
        if self.slot_progress >= limit {
            self.slot = self.slot.next();
            self.slot_progress = 0;
        }
    }

    /// Run one step, advance the step counter, extract the continuation, and flush.
    ///
    /// The one path every lane and the continuation resume through, so "step, then flush,
    /// then maybe park" is written once rather than four times. [`Self::poll_os`] shares this
    /// same finish — the only thing that differs between a lane step and an OS-bridge step is
    /// how the output word was produced, not what happens to it afterward.
    ///
    /// A handler `Err` panics here, with the message the handler gave — every build profile
    /// sets `panic = "abort"`, so there is no recoverable outcome to translate it into.
    fn dispatch(&mut self, step: impl FnOnce(&mut T) -> Result<T::Output, HandlerError>) -> Step {
        match step(&mut self.actor) {
            Ok(out) => self.finish_step(out),
            Err(e) => e.panic(),
        }
    }

    /// The shared tail of every step: count it, lift the continuation, flush, park on
    /// backpressure, or panic on a gone peer. Never called with a non-empty outbox — the caller
    /// (lane dispatch or [`Self::poll_os`]) is the one that guarantees that by flushing first.
    ///
    /// A step whose output merely *parks* still reports [`Step::Ran`]: an input was consumed
    /// and the machine advanced, and that is what a driver's "did anything happen" question
    /// (`RunQueue`'s requeue, `DedicatedThread`'s working flag) is asking. The park
    /// surfaces on the *next* poll, when the outbox-first gate finds it — reporting it now
    /// instead would let a mailbox rest over an actor that just did work and still holds an
    /// undelivered word. A gone peer panics immediately instead: there is no later poll that
    /// improves on a target that is never coming back.
    fn finish_step(&mut self, mut out: T::Output) -> Step {
        self.steps += 1;

        // The slot was emptied before this step ran, so this write can never overflow.
        self.continuation = (self.resume)(&mut out);

        match self.wiring.flush(&mut out) {
            Flush::Blocked => {
                self.outbox = Some(out);
                Step::Ran
            }
            Flush::Disconnected => {
                // Retained, not dropped — kept in `self.outbox` right up to the abort so a core
                // dump can still show what the target never received.
                self.outbox = Some(out);
                panic!("wiring target disconnected");
            }
            Flush::Done => Step::Ran,
        }
    }

    /// Run one [`Node::with_os`] bridge through the same dispatch discipline as a lane: outbox
    /// empty first, then step, lift continuation, flush, park on backpressure or panic on a
    /// gone peer — see [`Self::dispatch`]/[`Self::finish_step`], which this shares rather than
    /// duplicates.
    ///
    /// Only a dedicated-thread driver calls this, and only when the lanes are quiet — a
    /// [`RunQueue`](crate::RunQueue) never does, because an actor there may not block and `step_os` is
    /// exactly the hook that is allowed to (design doc §5).
    ///
    /// Returns the delivery outcome (same vocabulary as [`Node::poll`]) alongside the actor's
    /// own busy hint. The hint is [`ActorStatus::Idle`] whenever this poll could not actually
    /// run `step_os` because the outbox was still parked — a parked actor has nothing new to
    /// say, so there is no fresher answer than "no". A stored continuation overrides the
    /// actor's `Idle` the other way: the continuation is runtime-owned runnable work, so the
    /// hint is `Busy` regardless of what the actor claimed — otherwise a driver would sleep on
    /// its doorbell over work that only another `poll` can resume, and nothing external is
    /// coming to ring it.
    ///
    /// A pending lane continuation does not block `step_os`'s turn — an actor that yields on
    /// every lane step would otherwise starve its own OS bridge forever — but it must survive
    /// it: the pending continuation is stashed across the OS step and restored afterward, so
    /// `finish_step`'s slot write cannot clobber it. The one thing that cannot be honored is a
    /// `step_os` that *itself* yields while a lane continuation is pending: the slot holds
    /// exactly one resume payload by design, and an OS step never needs the slot to be
    /// re-polled — returning [`ActorStatus::Busy`] already is that request. Such a yield is
    /// dropped with a `debug_assert!`/release warning; yield from a later `step_os` turn
    /// instead, once the lane work has drained.
    ///
    /// Ring-not-full waking is not wired yet (consumers don't ring producers' doorbells today),
    /// so a driver that finds this parked has no way to be woken the instant the target drains;
    /// it retries on its next inbound message.
    pub fn poll_os(&mut self, status: SystemStatus) -> (Step, ActorStatus) {
        if let Some(pending) = &mut self.outbox {
            match self.wiring.flush(pending) {
                Flush::Blocked => return (Step::Blocked, ActorStatus::Idle),
                // Retained in `self.outbox` right up to the abort; see `Node::poll`.
                Flush::Disconnected => panic!("wiring target disconnected"),
                Flush::Done => {}
            }
            self.outbox = None;
        }

        // The slot must be empty when a step runs; a stashed lane continuation is restored
        // below, after finish_step has come and gone.
        let Some(os) = self.os else {
            return (
                Step::Idle,
                if self.continuation.is_some() {
                    ActorStatus::Busy
                } else {
                    ActorStatus::Idle
                },
            );
        };
        let stashed = self.continuation.take();
        match os(&mut self.actor, status) {
            Ok((out, actor_status)) => {
                let step = self.finish_step(out);
                if let Some(lane_continuation) = stashed {
                    debug_assert!(
                        self.continuation.is_none(),
                        "step_os yielded while a lane continuation was pending; an OS step \
                         never needs the slot — return ActorStatus::Busy to be re-polled"
                    );
                    if self.continuation.is_some() {
                        eprintln!(
                            "[ActorScheduler] step_os continuation dropped: the slot still \
                             holds a lane continuation; return ActorStatus::Busy instead"
                        );
                    }
                    self.continuation = Some(lane_continuation);
                }
                // A continuation or a freshly parked outbox overrides the actor's `Idle` the
                // same way and for the same reason: both are deferred work only another poll
                // can advance, and nothing external is coming to ring the doorbell for either.
                // Without the outbox half, a driver would sleep over — or, on lane completion,
                // exit and *drop* — a word this very step produced and could not deliver.
                let hint = if self.continuation.is_some() || self.outbox.is_some() {
                    ActorStatus::Busy
                } else {
                    actor_status
                };
                (step, hint)
            }
            Err(e) => e.panic(),
        }
    }
}

impl<T, W, RD> Node<T, W, RD>
where
    T: Transducer,
    W: Wiring<Out = T::Output>,
    RD: Inbox<Item = T::Input>,
{
    /// A data-only node: no control or management lane.
    ///
    /// The common case, and the same three-argument call every single-lane actor already
    /// uses — `RC`/`RM` default to [`NoLane`], so this is `new_with_lanes` with both extra
    /// lanes disconnected and default burst parameters.
    pub fn new(actor: T, data: RD, wiring: W) -> Self {
        Self::routed(
            actor,
            Lanes {
                control: NoLane::new(),
                management: NoLane::new(),
                data,
            },
            wiring,
            SchedulerParams::DEFAULT,
            Routes {
                control: |x| x,
                management: |x| x,
                data: std::convert::identity,
            },
        )
    }
}

// ────────────────────────────────────────────────────────────────────────────
// Credit: bounding a request without a new port kind
// ────────────────────────────────────────────────────────────────────────────

/// Bounds how many messages a request edge may have outstanding, without needing a droppable
/// port kind.
///
/// A request/response pair — send a request, later receive its reply — is a cycle. [`Topology`]
/// only accepts a cycle closed by an edge that structurally cannot block: a continuation. A
/// blocking reply port is safe to close that cycle with anyway, *if* the ring it targets can be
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
/// > **Blocking edges must form a DAG. A cycle may only be closed by an edge that cannot
/// > block.**
///
/// One such edge exists: the **continuation** (a self-edge), which has a dedicated
/// one-message slot and so is structurally incapable of blocking — see [`Node::poll`].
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
    /// Panics on a self-edge: a blocking self-edge is an immediate deadlock, and a
    /// self-addressed port must instead be a continuation
    /// ([`Node::with_continuation`]), which cannot block.
    pub fn blocking_edge(&mut self, from: ActorId, to: ActorId) {
        assert!(
            from != to,
            "blocking self-edge on {}: a self-addressed port must be a continuation \
             (Node::with_continuation), which has a dedicated slot and cannot block",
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
        assert_eq!(node.steps(), 0);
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
        let steps_when_parked = node.steps();
        let seen_when_parked = node.actor().seen;
        for _ in 0..8 {
            assert_eq!(node.poll(), Step::Blocked);
        }
        assert_eq!(node.steps(), steps_when_parked, "parked actor was stepped");
        assert_eq!(node.actor().seen, seen_when_parked, "parked actor mutated");

        // Drain the target: the parked outbox flushes and the actor advances again.
        while rx_engine.try_recv().is_ok() {}
        assert_eq!(node.poll(), Step::Ran, "resumed once the target drained");
        assert!(node.steps() > steps_when_parked);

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

    // ── step_os / poll_os: the OS-bridge hook ────────────────────────────────
    //
    // `Bridge` stands in for an OS-bridge transducer (§5): its data lane is ordinary, but it
    // also has an internal queue it can only drain from `step_os`, played by a dedicated-thread
    // driver rather than a `RunQueue`.

    #[derive(Default)]
    struct BridgeOut {
        word: Option<u32>,
        again: Option<u32>,
    }

    struct BridgeWiring {
        out: SpscSender<u32>,
    }

    impl Wiring for BridgeWiring {
        type Out = BridgeOut;

        fn flush(&mut self, out: &mut BridgeOut) -> Flush {
            send_port(&mut out.word, &self.out)
        }
    }

    struct Bridge {
        queue: Vec<u32>,
        /// Counts `step_os` calls, so a test can prove it was *not* invoked while parked.
        step_os_calls: u32,
    }

    impl Transducer for Bridge {
        type Input = u32;
        type Output = BridgeOut;
        fn step(&mut self, msg: u32) -> Result<BridgeOut, HandlerError> {
            Ok(BridgeOut {
                word: Some(msg),
                again: None,
            })
        }
    }
    impl Bridge {
        fn step_os(
            &mut self,
            _status: SystemStatus,
        ) -> Result<(BridgeOut, ActorStatus), HandlerError> {
            self.step_os_calls += 1;
            let Some(next) = self.queue.pop() else {
                return Ok((BridgeOut::default(), ActorStatus::Idle));
            };
            let more = if self.queue.is_empty() {
                ActorStatus::Idle
            } else {
                ActorStatus::Busy
            };
            Ok((
                BridgeOut {
                    word: Some(next),
                    again: None,
                },
                more,
            ))
        }

        fn take_continuation(out: &mut BridgeOut) -> Option<u32> {
            out.again.take()
        }
    }

    #[test]
    fn step_os_output_flushes_through_wiring() {
        let (_tx_in, rx_in) = spsc_channel::<u32>(4);
        let (tx_out, mut rx_out) = spsc_channel::<u32>(4);

        let mut node = Node::new(
            Bridge {
                queue: vec![7],
                step_os_calls: 0,
            },
            rx_in,
            BridgeWiring { out: tx_out },
        )
        .with_os(Bridge::step_os)
        .with_continuation(Bridge::take_continuation);

        assert_eq!(
            node.poll_os(SystemStatus::Idle),
            (Step::Ran, ActorStatus::Idle),
            "one queued item, nothing left after it: Idle"
        );
        assert_eq!(
            rx_out.try_recv().unwrap(),
            7,
            "the OS-bridge output reached the wiring"
        );
    }

    #[test]
    fn busy_propagates_from_step_os() {
        let (_tx_in, rx_in) = spsc_channel::<u32>(4);
        let (tx_out, mut rx_out) = spsc_channel::<u32>(4);

        let mut node = Node::new(
            Bridge {
                queue: vec![2, 1],
                step_os_calls: 0,
            },
            rx_in,
            BridgeWiring { out: tx_out },
        )
        .with_os(Bridge::step_os)
        .with_continuation(Bridge::take_continuation);

        // Two items queued: popping the first leaves one behind, so the actor reports Busy —
        // "re-poll me without blocking" — exactly what a dedicated-thread driver needs to keep
        // draining a bursty OS source without going back to the doorbell.
        assert_eq!(
            node.poll_os(SystemStatus::Idle),
            (Step::Ran, ActorStatus::Busy),
            "one item left after this pop"
        );
        assert_eq!(rx_out.try_recv().unwrap(), 1, "queue is popped LIFO");

        assert_eq!(
            node.poll_os(SystemStatus::Idle),
            (Step::Ran, ActorStatus::Idle),
            "queue now empty: Idle"
        );
        assert_eq!(rx_out.try_recv().unwrap(), 2);
    }

    /// An OS-bridge actor whose `step_os` yields to itself, exactly the way a data-lane step
    /// can (mealy.rs: "Yielding"). Isolates the continuation claim from `Bridge`'s output-word
    /// claim above.
    struct OsYield {
        last_resumed: Option<u32>,
    }

    #[derive(Default)]
    struct OsYieldOut {
        again: Option<u32>,
    }

    struct OsYieldWiring;

    impl Wiring for OsYieldWiring {
        type Out = OsYieldOut;

        fn flush(&mut self, out: &mut OsYieldOut) -> Flush {
            debug_assert!(
                out.again.is_none(),
                "continuation must not reach the wiring"
            );
            Flush::Done
        }
    }

    impl Transducer for OsYield {
        type Input = u32;
        type Output = OsYieldOut;
        fn step(&mut self, n: u32) -> Result<OsYieldOut, HandlerError> {
            self.last_resumed = Some(n);
            Ok(OsYieldOut::default())
        }
    }
    impl OsYield {
        fn step_os(
            &mut self,
            _status: SystemStatus,
        ) -> Result<(OsYieldOut, ActorStatus), HandlerError> {
            Ok((OsYieldOut { again: Some(42) }, ActorStatus::Idle))
        }

        fn take_continuation(out: &mut OsYieldOut) -> Option<u32> {
            out.again.take()
        }
    }

    #[test]
    fn step_os_continuation_lands_in_the_slot() {
        let (_tx_in, rx_in) = spsc_channel::<u32>(4);
        let mut node = Node::new(OsYield { last_resumed: None }, rx_in, OsYieldWiring)
            .with_os(OsYield::step_os)
            .with_continuation(OsYield::take_continuation);

        // Busy despite the actor's own Idle: the stored continuation is runtime-owned
        // runnable work, and nothing external will ring the doorbell to resume it.
        assert_eq!(
            node.poll_os(SystemStatus::Idle),
            (Step::Ran, ActorStatus::Busy)
        );

        // It resumes before any lane is even consulted, exactly like a lane-produced one —
        // and the slot is drained by that resume, since a second `poll` would starve rather
        // than re-run it (the lane holds nothing else).
        assert_eq!(node.poll(), Step::Ran);
        assert_eq!(
            node.actor().last_resumed,
            Some(42),
            "step_os's continuation lands in the same slot a lane's does, and actually \
             reached step_data"
        );
    }

    #[test]
    fn a_parked_outbox_defers_step_os() {
        let (tx_in, rx_in) = spsc_channel::<u32>(64);
        let (tx_out, mut rx_out) = spsc_channel::<u32>(2);

        let mut node = Node::new(
            Bridge {
                queue: vec![99],
                step_os_calls: 0,
            },
            rx_in,
            BridgeWiring { out: tx_out },
        )
        .with_os(Bridge::step_os)
        .with_continuation(Bridge::take_continuation);

        // Drive data steps until the small target ring backs up and the outbox parks.
        // Capacity is a power-of-two rounding of the request (see `parks_on_full_target_...`
        // above), so drive it by behavior rather than assuming an exact count.
        for i in 0..8 {
            tx_in.try_send(i).unwrap();
        }
        let mut polls = 0;
        while node.poll() == Step::Ran {
            polls += 1;
            assert!(polls < 32, "target ring should have filled by now");
        }
        assert_eq!(
            node.poll(),
            Step::Blocked,
            "outbox is parked going into poll_os"
        );

        assert_eq!(
            node.poll_os(SystemStatus::Idle),
            (Step::Blocked, ActorStatus::Idle),
            "a parked outbox must be retried before step_os runs at all"
        );
        assert_eq!(
            node.actor().step_os_calls,
            0,
            "step_os must not run while parked — it has nothing new to say"
        );

        // Drain the target ring (not the node's outbox — that message is still parked, waiting
        // for room): this only frees up space for the flush `poll_os` retries next.
        while rx_out.try_recv().is_ok() {}
        assert_eq!(
            node.poll_os(SystemStatus::Idle),
            (Step::Ran, ActorStatus::Idle),
            "outbox cleared, so this call reaches step_os and drains the queued item"
        );
        assert_eq!(node.actor().step_os_calls, 1);
        let unparked = rx_out
            .try_recv()
            .expect("the previously parked word flushes first, in the same poll_os call");
        assert!(
            (0..8).contains(&unparked),
            "that is the value that was blocked"
        );
        assert_eq!(
            rx_out.try_recv().unwrap(),
            99,
            "then step_os's own output, flushed right after"
        );
    }

    /// Pins the contract `finish_step`'s doc states and `RunQueue` depends on: consuming an
    /// input whose output parks is still a step that Ran — the machine advanced. A host that
    /// heard `Blocked` here would count nothing as having run, go idle, and never retry the
    /// parked word without an unrelated external wake.
    #[test]
    fn a_blocked_flush_still_reports_ran_for_the_consumed_input() {
        let (tx_in, rx_in) = spsc_channel::<u32>(4);
        let (tx_out, mut rx_out) = spsc_channel::<u32>(2);
        while tx_out.try_send(99).is_ok() {}

        let mut node = Node::new(
            Bridge {
                queue: vec![],
                step_os_calls: 0,
            },
            rx_in,
            BridgeWiring { out: tx_out },
        )
        .with_os(Bridge::step_os)
        .with_continuation(Bridge::take_continuation);

        tx_in.try_send(7).expect("room in the lane");
        assert_eq!(
            node.poll(),
            Step::Ran,
            "the input was consumed and the machine advanced; the park is not this poll's news"
        );
        assert_eq!(
            node.poll(),
            Step::Blocked,
            "the park surfaces on the next poll's outbox-first gate"
        );

        while rx_out.try_recv().is_ok() {}
        assert_eq!(node.poll(), Step::Idle, "outbox flushed, lane empty");
        assert_eq!(
            rx_out.try_recv().unwrap(),
            7,
            "the parked word was delivered, not lost"
        );
    }

    /// A `step_os` whose output parks on a full ring must come back `Busy` no matter what the
    /// actor claimed: the freshly parked word is deferred work only another poll can retry,
    /// and a driver that believed the actor's `Idle` would sleep over it — or, with dead
    /// lanes, exit `Completed` and drop it.
    #[test]
    fn a_freshly_parked_step_os_output_reports_busy() {
        let (_tx_in, rx_in) = spsc_channel::<u32>(4);
        let (tx_out, mut rx_out) = spsc_channel::<u32>(2);
        while tx_out.try_send(99).is_ok() {}

        let mut node = Node::new(
            Bridge {
                queue: vec![7],
                step_os_calls: 0,
            },
            rx_in,
            BridgeWiring { out: tx_out },
        )
        .with_os(Bridge::step_os)
        .with_continuation(Bridge::take_continuation);

        // Bridge reports Idle after draining its one-item queue; the park must override it.
        let (step, hint) = node.poll_os(SystemStatus::Idle);
        assert_eq!(
            step,
            Step::Ran,
            "the OS step consumed its item and advanced"
        );
        assert_eq!(
            hint,
            ActorStatus::Busy,
            "a freshly parked word must keep the driver polling"
        );

        while rx_out.try_recv().is_ok() {}
        let (step, _) = node.poll_os(SystemStatus::Idle);
        assert_eq!(step, Step::Ran, "the retry flushed the parked word");
        assert_eq!(rx_out.try_recv().unwrap(), 7, "delivered, not dropped");
    }

    /// An actor that yields on every lane step must not starve its own OS bridge: `poll_os`
    /// stashes the pending continuation across the OS step and restores it after, so `step_os`
    /// gets its turn at every burst boundary and the lane's resume payload survives intact.
    #[test]
    fn an_endless_self_yielder_does_not_starve_step_os() {
        struct EndlessYield {
            step_os_calls: u32,
            resumed: u32,
        }

        impl Transducer for EndlessYield {
            type Input = u32;
            type Output = BridgeOut;
            fn step(&mut self, n: u32) -> Result<BridgeOut, HandlerError> {
                self.resumed = n;
                // Always yields: the pathological-but-legal continuously running computation.
                Ok(BridgeOut {
                    word: None,
                    again: Some(n + 1),
                })
            }
        }
        impl EndlessYield {
            fn step_os(
                &mut self,
                _status: SystemStatus,
            ) -> Result<(BridgeOut, ActorStatus), HandlerError> {
                self.step_os_calls += 1;
                Ok((BridgeOut::default(), ActorStatus::Idle))
            }

            fn take_continuation(out: &mut BridgeOut) -> Option<u32> {
                out.again.take()
            }
        }

        let (tx_in, rx_in) = spsc_channel::<u32>(4);
        let (tx_out, _rx_out) = spsc_channel::<u32>(8);
        let mut node = Node::new(
            EndlessYield {
                step_os_calls: 0,
                resumed: 0,
            },
            rx_in,
            BridgeWiring { out: tx_out },
        )
        .with_os(EndlessYield::step_os)
        .with_continuation(EndlessYield::take_continuation);

        tx_in.try_send(1).expect("room in the lane");
        // A driver's sweep: some lane polls (the chain refills the slot every step), then the
        // OS turn — which must actually happen, with the chain intact afterward.
        for round in 1..=3u32 {
            assert_eq!(node.poll(), Step::Ran);
            let before = node.actor().resumed;
            let (step, hint) = node.poll_os(SystemStatus::Busy);
            assert_eq!((step, hint), (Step::Ran, ActorStatus::Busy));
            assert_eq!(
                node.actor().step_os_calls,
                round,
                "step_os runs at every burst boundary despite the endless chain"
            );
            assert_eq!(
                node.actor().resumed,
                before,
                "the OS turn advanced no lane work"
            );
        }
        // One more poll proves round 3's continuation survived its OS turn too: the lane
        // was fed exactly one message up front, so without a surviving continuation this
        // would starve (`Step::Idle`) instead of resuming the chain.
        assert_eq!(
            node.poll(),
            Step::Ran,
            "the chain's resume payload survived the OS turn"
        );
    }

    /// A lane step that yields a continuation *and* an output that parks: the continuation
    /// must survive `poll_os` running `step_os` — `finish_step` writes the slot, and without
    /// the stash/restore the OS step's (empty) continuation would silently overwrite the
    /// lane's pending work.
    #[test]
    fn a_pending_continuation_survives_step_os() {
        struct YieldAndBlock {
            step_os_calls: u32,
            last_resumed: Option<u32>,
        }

        impl Transducer for YieldAndBlock {
            type Input = u32;
            type Output = BridgeOut;
            fn step(&mut self, n: u32) -> Result<BridgeOut, HandlerError> {
                self.last_resumed = Some(n);
                Ok(BridgeOut {
                    word: Some(n),
                    again: Some(n + 1),
                })
            }
        }
        impl YieldAndBlock {
            fn step_os(
                &mut self,
                _status: SystemStatus,
            ) -> Result<(BridgeOut, ActorStatus), HandlerError> {
                self.step_os_calls += 1;
                Ok((BridgeOut::default(), ActorStatus::Idle))
            }

            fn take_continuation(out: &mut BridgeOut) -> Option<u32> {
                out.again.take()
            }
        }

        let (tx_in, rx_in) = spsc_channel::<u32>(4);
        let (tx_out, mut rx_out) = spsc_channel::<u32>(2);
        while tx_out.try_send(99).is_ok() {}

        let mut node = Node::new(
            YieldAndBlock {
                step_os_calls: 0,
                last_resumed: None,
            },
            rx_in,
            BridgeWiring { out: tx_out },
        )
        .with_os(YieldAndBlock::step_os)
        .with_continuation(YieldAndBlock::take_continuation);

        tx_in.try_send(1).expect("room in the lane");
        assert_eq!(node.poll(), Step::Ran);

        // Free the ring so poll_os's outbox flush succeeds — the hazard is what happens next.
        while rx_out.try_recv().is_ok() {}
        assert_eq!(
            node.poll_os(SystemStatus::Idle),
            (Step::Ran, ActorStatus::Busy),
            "Busy: the surviving continuation is deferred work for the next poll"
        );
        assert_eq!(
            node.actor().step_os_calls,
            1,
            "step_os gets its turn — deferring it entirely would starve an OS bridge \
             behind an endless self-yielder"
        );

        // The continuation survived the OS turn intact: it resumes with the lane's value
        // (2), not `step_os`'s own (empty) output overwriting the slot.
        assert_eq!(node.poll(), Step::Ran);
        assert_eq!(
            node.actor().last_resumed,
            Some(2),
            "the lane continuation is what resumed — nothing was overwritten"
        );
    }

    // ── The self-port is the yield ──────────────────────────────────────────

    /// Counts down, handing itself the next value each step. The long computation is chopped
    /// into steps by a self-addressed port — which the [`Node`] routes to its continuation
    /// slot, never to a queue.
    struct Countdown {
        finished: Option<u32>,
    }

    #[derive(Default)]
    struct CountdownOut {
        again: Option<u32>,
        done: Option<u32>,
    }

    struct CountdownWiring {
        done: SpscSender<u32>,
    }

    impl Wiring for CountdownWiring {
        type Out = CountdownOut;

        fn flush(&mut self, out: &mut CountdownOut) -> Flush {
            // The self-port never reaches the wiring: `take_continuation` lifts it out first.
            debug_assert!(
                out.again.is_none(),
                "continuation must not reach the wiring"
            );
            send_port(&mut out.done, &self.done)
        }
    }

    impl Transducer for Countdown {
        type Input = u32;
        type Output = CountdownOut;
        fn step(&mut self, n: u32) -> Result<CountdownOut, HandlerError> {
            if n == 0 {
                self.finished = Some(0);
                return Ok(CountdownOut {
                    done: Some(0),
                    ..Default::default()
                });
            }
            // Yield: hand the continuation to ourselves and return.
            Ok(CountdownOut {
                again: Some(n - 1),
                ..Default::default()
            })
        }
    }
    impl Countdown {
        fn take_continuation(out: &mut CountdownOut) -> Option<u32> {
            out.again.take()
        }
    }

    #[test]
    fn a_self_addressed_port_yields_between_steps() {
        let (tx_in, rx_in) = spsc_channel::<u32>(4);
        let (tx_done, mut rx_done) = spsc_channel::<u32>(4);

        let mut node = Node::new(
            Countdown { finished: None },
            rx_in,
            CountdownWiring { done: tx_done },
        )
        .with_continuation(Countdown::take_continuation);

        tx_in.try_send(5).unwrap();

        // Each poll runs exactly one step: the loop is driven by the scheduler, not by the
        // handler. Between any two steps the worker is free to run other actors.
        let mut steps = 0;
        while node.actor().finished.is_none() {
            assert_eq!(node.poll(), Step::Ran);
            steps += 1;
            assert!(steps <= 8, "countdown should finish in 6 steps");
        }

        assert_eq!(steps, 6, "5,4,3,2,1,0 — one step each, yielding between");
        assert_eq!(rx_done.try_recv().unwrap(), 0);
    }

    #[test]
    fn the_continuation_slot_holds_at_most_one_message() {
        // The deadlock argument, asserted: the slot is emptied before the step that refills
        // it, so a self-edge has a hard bound of one and can never find its target full.
        let (tx_in, rx_in) = spsc_channel::<u32>(8);
        let (tx_done, _rx_done) = spsc_channel::<u32>(8);
        let mut node = Node::new(
            Countdown { finished: None },
            rx_in,
            CountdownWiring { done: tx_done },
        )
        .with_continuation(Countdown::take_continuation);

        tx_in.try_send(3).unwrap();
        let mut last = Step::Ran;
        while last == Step::Ran {
            last = node.poll();
        }
        assert_eq!(
            last,
            Step::Idle,
            "the slot is empty once the machine finishes — nothing left to run"
        );
    }

    #[test]
    fn a_continuation_resumes_before_new_inbox_work() {
        // Continuation-first: finish the work unit in flight before accepting new work, so
        // the number of half-finished computations stays at one.
        let (tx_in, rx_in) = spsc_channel::<u32>(8);
        let (tx_done, _rx_done) = spsc_channel::<u32>(8);
        let mut node = Node::new(
            Countdown { finished: None },
            rx_in,
            CountdownWiring { done: tx_done },
        )
        .with_continuation(Countdown::take_continuation);

        tx_in.try_send(2).unwrap();
        tx_in.try_send(9).unwrap(); // queued behind the in-flight countdown

        assert_eq!(node.poll(), Step::Ran); // 2 → continuation 1
        assert_eq!(node.poll(), Step::Ran); // resumes 1, not the queued 9
        assert_eq!(node.poll(), Step::Ran); // 0 → done
        assert_eq!(
            node.actor().finished,
            Some(0),
            "first unit finished first — three steps, not interleaved with the queued 9, \
             which needs its own nine steps to reach 0"
        );
    }

    #[test]
    fn interleaves_a_yielding_actor_with_another_actor() {
        // The point of yielding: a long computation does not monopolise the worker. Round
        // robin here stands in for the real run-queue; the semantics being proven are that
        // one poll == one step, so progress interleaves.
        let (tx_count, rx_count) = spsc_channel::<u32>(8);
        let (tx_done, _rx_done) = spsc_channel::<u32>(4);
        let mut counter = Node::new(
            Countdown { finished: None },
            rx_count,
            CountdownWiring { done: tx_done },
        )
        .with_continuation(Countdown::take_continuation);

        let (tx_in, rx_in) = spsc_channel::<u8>(8);
        let (tx_engine, _rx_engine) = spsc_channel::<Render>(8);
        let (tx_write, _rx_write) = spsc_channel::<Echo>(8);
        let mut app = Node::new(
            App { seen: 0 },
            rx_in,
            AppWiring {
                engine: tx_engine,
                write: tx_write,
            },
        );

        tx_count.try_send(4).unwrap();
        for byte in b'a'..=b'c' {
            tx_in.try_send(byte).unwrap();
        }

        // One poll each, round robin, until both are quiet.
        for _ in 0..8 {
            let a = counter.poll();
            let b = app.poll();
            if a == Step::Idle && b == Step::Idle {
                break;
            }
        }

        assert_eq!(
            counter.actor().finished,
            Some(0),
            "the yielding actor ran to completion"
        );
        assert_eq!(
            app.actor().seen,
            3,
            "the other actor made progress in between — no monopolisation"
        );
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

        let mut node = Node::new_with_lanes(
            LaneLog { seen: Vec::new() },
            Lanes {
                control: rx_c,
                management: rx_m,
                data: rx_d,
            },
            NoWiring,
            SchedulerParams::DEFAULT,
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

        let mut node = Node::new_with_lanes(
            LaneLog { seen: Vec::new() },
            Lanes {
                control: rx_c,
                management: rx_m,
                data: rx_d,
            },
            NoWiring,
            params,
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

        let mut node = Node::new_with_lanes(
            LaneLog { seen: Vec::new() },
            Lanes {
                control: rx_c,
                management: rx_m,
                data: rx_d,
            },
            NoWiring,
            params,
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

        let mut node = Node::new_with_lanes(
            LaneLog { seen: Vec::new() },
            Lanes {
                control: rx_c,
                management: rx_m,
                data: rx_d,
            },
            NoWiring,
            params,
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

        let mut node = Node::new_with_lanes(
            LaneLog { seen: Vec::new() },
            Lanes {
                control: rx_c,
                management: rx_m,
                data: rx_d,
            },
            NoWiring,
            params,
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

        let mut node = Node::new_with_lanes(
            LaneLog { seen: Vec::new() },
            Lanes {
                control: rx_c,
                management: rx_m,
                data: rx_d,
            },
            NoWiring,
            SchedulerParams::DEFAULT,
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

        let mut node = Node::new_with_lanes(
            LaneLog { seen: Vec::new() },
            Lanes {
                control: rx_c,
                management: rx_m,
                data: rx_d,
            },
            NoWiring,
            params,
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
    #[should_panic(expected = "must be a continuation")]
    fn a_blocking_self_edge_is_rejected_at_declaration() {
        let mut topo = Topology::new();
        let solo = topo.actor("solo");
        topo.blocking_edge(solo, solo);
    }
}
