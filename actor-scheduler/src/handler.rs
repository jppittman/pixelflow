//! Handlers that borrow the actor, own the message, and return one.

use std::marker::PhantomData;

use crate::HandlerError;
use crate::mealy::{Lane, Transducer};

/// An actor whose `self` is static.
///
/// A handler reads two things: `self`, which no message changes, and the message it was given.
/// Anything it would mutate arrives in that message and leaves in the one it returns, so an
/// actor with memory takes `(State, Event)` and returns `(State, Effects)`. The returned
/// message need not be the one that came in, nor of its type.
///
/// Because nothing in `self` changes, any thread may run the actor. Threads that share one ask
/// for `Sync` where they share it. The trait does not, so an actor may keep a `Cell` cache of
/// something referentially transparent. Such an actor is copied to each thread, and each copy
/// warms its own cache. What a `Cell` may not hold is anything a handler's result depends on:
/// that is state, and belongs in the message.
///
/// ```
/// use actor_scheduler::{Handler, HandlerError};
/// struct Offset { by: u8 }
/// impl Handler<(u32, u8), !, !> for Offset {
///     type Out = (u32, u8);
///     fn handle_data(&self, (seen, byte): (u32, u8)) -> Result<Self::Out, HandlerError> {
///         Ok((seen + 1, byte + self.by))
///     }
///     fn handle_control(&self, msg: !) -> Result<Self::Out, HandlerError> { msg }
///     fn handle_management(&self, msg: !) -> Result<Self::Out, HandlerError> { msg }
/// }
/// assert_eq!(Offset { by: 2 }.handle_data((0, 5)).unwrap(), (1, 7));
/// ```
pub trait Handler<D, C, M> {
    /// The message every lane returns.
    type Out;

    /// Handle a data message.
    fn handle_data(&self, msg: D) -> Result<Self::Out, HandlerError>;

    /// Handle a control message.
    fn handle_control(&self, msg: C) -> Result<Self::Out, HandlerError>;

    /// Handle a management message.
    fn handle_management(&self, msg: M) -> Result<Self::Out, HandlerError>;
}

/// A static actor and the state it is lent with each message.
///
/// The state rests here between messages. In a [`Node`](crate::mealy::Node), that is beside the
/// lanes and the outbox, so the node is one actor's whole mailbox: hand it to another thread and
/// the next message runs there. The state is one value and moves through the handler, so one
/// message runs at a time and in order, with no lock.
pub struct Stateful<A, S, D, C, M> {
    actor: A,
    /// Empty only while a handler has it. An `Err` never gives it back, and every scheduler
    /// panics on one.
    state: Option<S>,
    /// The messages pass through and are never held.
    _messages: PhantomData<fn(D, C, M)>,
}

impl<A, S, D, C, M> Stateful<A, S, D, C, M> {
    /// Seat `actor` with the state its first message will carry.
    pub fn new(actor: A, state: S) -> Self {
        Self {
            actor,
            state: Some(state),
            _messages: PhantomData,
        }
    }

    /// The state, for inspection in tests.
    #[must_use]
    pub fn state(&self) -> &S {
        self.state.as_ref().expect(KEPT_BY_A_FAILED_HANDLER)
    }

    /// The state between messages, for the thread that runs the actor and shares a resource
    /// with it, such as a connection to the window server.
    pub fn state_mut(&mut self) -> &mut S {
        self.state.as_mut().expect(KEPT_BY_A_FAILED_HANDLER)
    }
}

const KEPT_BY_A_FAILED_HANDLER: &str = "a failed handler kept the actor's state";

impl<A, S, D, C, M, Effects> Transducer for Stateful<A, S, D, C, M>
where
    A: Handler<(S, D), (S, C), (S, M), Out = (S, Effects)>,
{
    type Input = Lane<C, M, D>;
    type Output = Effects;

    fn step(&mut self, input: Self::Input) -> Result<Effects, HandlerError> {
        let state = self.state.take().expect(KEPT_BY_A_FAILED_HANDLER);
        let (state, effects) = match input {
            Lane::Control(msg) => self.actor.handle_control((state, msg)),
            Lane::Management(msg) => self.actor.handle_management((state, msg)),
            Lane::Data(msg) => self.actor.handle_data((state, msg)),
        }?;
        self.state = Some(state);
        Ok(effects)
    }
}
