//! What the PTY's two mailboxes share: how one goes on, and how it leaves.

use super::poller::{Interest, Registration};
use actor_scheduler::mealy::{Flush, PortTarget, send_port};
use actor_scheduler::{ActorHandle, MailboxBuilder, Message, Seat, TrySendError};
use anyhow::{Context, Result};
use std::os::fd::BorrowedFd;
use std::sync::mpsc;

/// The descriptor may be ready. The poller says so, and so does a mailbox that
/// has not found out otherwise.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ready;

/// When a mailbox that has more to do wants its next [`Ready`]. It asks for
/// one at a time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Again {
    /// After everybody who is waiting for a turn now.
    Next,
    /// Once the descriptor is ready.
    WhenReady,
}

/// A mailbox's way back to itself.
pub(super) struct Resume<D, C> {
    itself: ActorHandle<D, C, Ready>,
    descriptor: Registration,
    /// Dropped last, when the mailbox has let go of everything else.
    _present: mpsc::Sender<!>,
}

impl<D: Send + 'static, C: Send + 'static> Resume<D, C> {
    /// A way back into `mailbox` that watches `fd`, and what tells when it is gone.
    pub(super) fn new(
        mailbox: &mut MailboxBuilder<D, C, Ready>,
        fd: BorrowedFd<'_>,
        interest: Interest,
    ) -> Result<(Self, mpsc::Receiver<!>)> {
        let poller = mailbox.add_producer();
        let ready = move || {
            // A mailbox that is gone has no use for the news.
            if let Err(TrySendError::Full(_)) = poller.try_deliver(Message::Management(Ready)) {
                unreachable!("a mailbox asks for one Ready at a time");
            }
        };
        let descriptor = Registration::new(fd, interest, ready)
            .context("Failed to register the PTY with the poller")?;
        let (present, gone) = mpsc::channel();
        let resume = Self {
            itself: mailbox.add_producer(),
            descriptor,
            _present: present,
        };
        Ok((resume, gone))
    }

    /// Deliver what the mailbox asked of itself.
    ///
    /// # Panics
    ///
    /// If the descriptor cannot be armed. Nothing would ever wake the mailbox.
    pub(super) fn flush(&self, again: &mut Option<Again>) -> Flush {
        match again.take() {
            None => Flush::Done,
            Some(Again::Next) => send_port(&mut Some(Message::Management(Ready)), &self.itself),
            Some(Again::WhenReady) => {
                self.descriptor.arm().expect("arm the PTY's descriptor");
                Flush::Done
            }
        }
    }
}

/// A running mailbox.
///
/// Dropping it evicts the mailbox and waits until it has left, so whatever it
/// sends to can be dropped next. That wait is for a thread: on a run queue
/// worker it could be for the turn that is waiting.
#[must_use = "dropping it stops the mailbox"]
pub struct Running {
    seat: Option<Seat>,
    gone: mpsc::Receiver<!>,
}

impl Running {
    /// `gone` disconnects when the mailbox in `seat` is dropped.
    pub(crate) fn new(seat: Seat, gone: mpsc::Receiver<!>) -> Self {
        Self {
            seat: Some(seat),
            gone,
        }
    }

    /// Whether the mailbox has left by itself.
    #[cfg(test)]
    pub(crate) fn has_left(&self) -> bool {
        self.gone.try_recv() == Err(mpsc::TryRecvError::Disconnected)
    }
}

impl Drop for Running {
    fn drop(&mut self) {
        drop(self.seat.take());
        let Err(mpsc::RecvError) = self.gone.recv();
    }
}
