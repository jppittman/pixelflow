//! A mailbox run by a thread that has an event loop of its own.
//!
//! An operating system wants its windows handled on one particular thread, so that thread runs
//! the mailbox instead of a [`RunQueue`](crate::RunQueue)'s worker. The mailbox is the same
//! [`Node`](crate::mealy::Node) fed through the same [`ActorHandle`](crate::ActorHandle)s. Only
//! the wake differs: it has to end whatever the thread is waiting in.
//!
//! The thread [`answer`](Bell::answer)s the bell, runs its mailbox until it is idle, and may then
//! wait if the bell is still quiet. A sender publishes its message before it rings. If it rings
//! before the answer, the mailbox is read after the message was published. If it rings later it
//! finds the bell quiet, so it is the one that ends the wait.

use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, OnceLock};
use std::thread::{self, Thread};
use std::time::Duration;

use crate::WakeHandler;

const RUNG: u8 = 1;
/// Never cleared, so a shutdown needs no room and cannot be missed.
const STOPPED: u8 = 2;

/// Tells a host thread that its mailbox may have a message.
///
/// Every transition is a read-modify-write on `state`. That is what publishes a message to the
/// answer that follows its ring, and the host's thread to the ring that follows its answer.
pub struct Bell {
    state: AtomicU8,
    /// Whoever answers. Tests assemble an engine on one thread and run it on another.
    host: OnceLock<Thread>,
    event_loop: Option<Arc<dyn WakeHandler>>,
}

impl Bell {
    /// A bell that ends a [`park`](Self::park), and through `event_loop` any other wait.
    #[must_use]
    pub fn new(event_loop: Option<Arc<dyn WakeHandler>>) -> Self {
        Self {
            state: AtomicU8::new(0),
            host: OnceLock::new(),
            event_loop,
        }
    }

    /// There may be something to do. Coalesces with a ring that nobody has answered.
    pub fn ring(&self) {
        self.signal(RUNG);
    }

    pub(crate) fn stop(&self) {
        self.signal(RUNG | STOPPED);
    }

    fn signal(&self, bits: u8) {
        if self.state.fetch_or(bits, Ordering::AcqRel) & RUNG != 0 {
            return;
        }
        if let Some(host) = self.host.get() {
            host.unpark();
        }
        if let Some(event_loop) = &self.event_loop {
            event_loop.wake();
        }
    }

    /// Quiet the bell before reading the mailbox. `false` once somebody sent a shutdown.
    #[must_use]
    pub fn answer(&self) -> bool {
        self.host.get_or_init(thread::current);
        self.state.fetch_and(!RUNG, Ordering::AcqRel) & STOPPED == 0
    }

    /// Whether anybody has rung since the last [`answer`](Self::answer). A host does not wait
    /// while this is true.
    #[must_use]
    pub fn is_rung(&self) -> bool {
        self.state.load(Ordering::Acquire) & RUNG != 0
    }

    /// Wait for a ring, for a host with nothing else to wait on.
    pub fn park(&self) {
        while !self.is_rung() {
            thread::park();
        }
    }

    /// Wait for a ring for about as long as `patience`.
    pub fn park_timeout(&self, patience: Duration) {
        if !self.is_rung() {
            thread::park_timeout(patience);
        }
    }
}

impl std::fmt::Debug for Bell {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Bell").finish_non_exhaustive()
    }
}
