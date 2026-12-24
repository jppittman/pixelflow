//! Handlers that borrow the actor, own the message, and return one.

use crate::HandlerError;

/// An actor whose `self` is static.
///
/// A handler reads two things: `self`, which no message changes, and the message it was given.
/// Anything it would mutate arrives in that message and leaves in the one it returns, so an
/// actor with memory takes `(State, Event)` and returns `(State, Effects)`. The returned
/// message need not be the one that came in, nor of its type.
///
/// Because nothing in `self` changes, any number of threads may run one actor at once, which
/// is what [`Sync`] asks for. That bound also refuses the two ways a shared borrow could still
/// act on the world, a `Cell` and an [`ActorHandle`](crate::ActorHandle):
///
/// ```compile_fail
/// use actor_scheduler::{ActorHandle, Handler, HandlerError};
/// struct Forward { peer: ActorHandle<u8, (), ()> }
/// impl Handler<u8, !, !> for Forward {
///     type Out = u8;
///     fn handle_data(&self, msg: u8) -> Result<u8, HandlerError> { Ok(msg) }
///     fn handle_control(&self, msg: !) -> Result<u8, HandlerError> { msg }
///     fn handle_management(&self, msg: !) -> Result<u8, HandlerError> { msg }
/// }
/// ```
///
/// The same actor without the handle:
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
pub trait Handler<D, C, M>: Sync {
    /// The message every lane returns.
    type Out;

    /// Handle a data message.
    fn handle_data(&self, msg: D) -> Result<Self::Out, HandlerError>;

    /// Handle a control message.
    fn handle_control(&self, msg: C) -> Result<Self::Out, HandlerError>;

    /// Handle a management message.
    fn handle_management(&self, msg: M) -> Result<Self::Out, HandlerError>;
}
