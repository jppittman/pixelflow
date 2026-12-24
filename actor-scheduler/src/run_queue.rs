//! One queue of runnable mailboxes, shared by a set of worker threads.
//!
//! A worker takes the mailbox at the front, runs one message, and puts the mailbox at the back
//! if it has more. Every runnable mailbox therefore gets a turn before any gets a second, however
//! deep one of them is, so mailboxes need no priority among themselves. When nobody else is
//! waiting the front *is* the back, and the worker carries on with the mailbox it had.
//!
//! A mailbox is in one of three places: resting, waiting in the queue, or with one worker. It is
//! never in two, which is what keeps its messages in order and its state in one pair of hands
//! without a lock on either. An actor that wants several workers at once has several mailboxes.
//!
//! A mailbox rests when it has no message, or when the message it is sending does not fit. The
//! arrival of a message ends the first, through [`GreenSender`]. The receiver draining its ring
//! ends the second, and the ring sees to that itself (`spsc.rs`).
//!
//! Nothing here preempts. A long message holds its worker until it returns, and one that blocks
//! holds it for as long as it blocks, so an actor whose work is to block keeps its own thread.

use std::cell::RefCell;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};

use crate::mealy::{Inbox, Node, PortTarget, Step, Transducer, Wiring};
use crate::spsc::{SpscReceiver, SpscSender, TrySendError, spsc_channel};
use crate::{SchedulerParams, SendError, Waker, WorkerSpawner};

/// An actor with its mailbox: what waits in the queue and what a worker runs.
pub trait Run: Send {
    /// Take at most one message and run it.
    fn poll(&mut self) -> Step;
}

impl<T, W, RD, RC, RM> Run for Node<T, W, RD, RC, RM>
where
    T: Transducer<Input: Send, Output: Send> + Send,
    W: Wiring<Out = T::Output> + Send,
    RD: Inbox + Send,
    RC: Inbox + Send,
    RM: Inbox + Send,
{
    fn poll(&mut self) -> Step {
        Node::poll(self)
    }
}

/// The queue and its workers. Dropping it stops them: each finishes the message it is running,
/// and the last to leave drops every mailbox.
pub struct RunQueue(Arc<Shared>);

impl RunQueue {
    /// Start `workers` threads on an empty queue.
    pub fn new(workers: usize, host: impl WorkerSpawner) -> Self {
        assert!(workers > 0, "a run queue needs a worker");
        let queue = Self(Arc::default());
        queue.grow(workers, host);
        queue
    }

    /// Start `workers` more threads.
    pub fn grow(&self, workers: usize, host: impl WorkerSpawner) {
        self.0.lock().workers += workers;
        for _ in 0..workers {
            let shared = Arc::clone(&self.0);
            host.spawn(move || shared.work());
        }
    }

    /// Reserve a place for an actor whose inboxes need its [`Waker`] before it can be built.
    #[must_use]
    pub fn place(&self) -> Place {
        Place(Arc::new(Slot {
            queue: Arc::clone(&self.0),
            at: AtomicU8::new(RESTING),
            node: Mutex::new(None),
        }))
    }
}

impl Drop for RunQueue {
    fn drop(&mut self) {
        self.0.lock().closed = true;
        self.0.work.notify_all();
    }
}

impl std::fmt::Debug for RunQueue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RunQueue").finish_non_exhaustive()
    }
}

/// A reserved place in a [`RunQueue`], not yet occupied.
pub struct Place(Arc<Slot>);

impl Place {
    /// Wakes whoever comes to occupy this place.
    #[must_use]
    pub fn waker(&self) -> Waker {
        Waker::queued(Arc::clone(&self.0))
    }

    /// Occupy the place. The first turn comes without a wake, since messages may be waiting.
    pub fn start(self, node: impl Run + 'static) {
        let mut state = self.0.queue.lock();
        if state.closed {
            // Dropped after the lock: a mailbox closes its own channels, which wakes others.
            drop(state);
            return;
        }
        *self.0.node() = Some(Box::new(node));
        state.slots.push(Arc::clone(&self.0));
        drop(state);
        self.0.wake();
    }
}

#[derive(Default)]
struct Shared {
    state: Mutex<State>,
    work: Condvar,
}

#[derive(Default)]
struct State {
    ready: VecDeque<Arc<Slot>>,
    /// Every occupied place, so that closing can empty them. Senders keep a slot alive.
    slots: Vec<Arc<Slot>>,
    workers: usize,
    closed: bool,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().expect("a worker panicked")
    }

    fn push(&self, slot: Arc<Slot>) {
        let mut state = self.lock();
        if state.closed {
            return;
        }
        state.ready.push_back(slot);
        drop(state);
        self.work.notify_one();
    }

    /// Return a mailbox that has more to do, and take the one that has waited longest.
    fn next(&self, unfinished: Option<Arc<Slot>>) -> Option<Arc<Slot>> {
        let mut state = self.lock();
        state.ready.extend(unfinished);
        loop {
            if state.closed {
                return None;
            }
            if let Some(slot) = state.ready.pop_front() {
                return Some(slot);
            }
            state = self.work.wait(state).expect("a worker panicked");
        }
    }

    fn work(&self) {
        let mut unfinished = None;
        while let Some(slot) = self.next(unfinished.take()) {
            unfinished = Slot::turn(slot);
        }
        let mut state = self.lock();
        state.workers -= 1;
        if state.workers > 0 {
            return;
        }
        let ready = std::mem::take(&mut state.ready);
        let slots = std::mem::take(&mut state.slots);
        drop(state);
        drop(ready);
        for slot in slots {
            let node = slot.node().take();
            drop(node);
        }
    }

    fn retire(&self, gone: &Arc<Slot>) {
        self.lock().slots.retain(|slot| !Arc::ptr_eq(slot, gone));
    }
}

const RESTING: u8 = 0;
/// Waiting in the queue, or due to go back when its worker is done with it.
const QUEUED: u8 = 1;
/// With a worker.
const RUNNING: u8 = 2;

/// Where one mailbox lives, and which of the three places it is in.
///
/// Every transition is a read-modify-write on `at`, even a wake that changes nothing. That is
/// what publishes the message behind a wake to the worker that takes the next turn.
pub(crate) struct Slot {
    queue: Arc<Shared>,
    at: AtomicU8,
    /// Never contended: only the worker that made `at` `RUNNING` looks inside.
    node: Mutex<Option<Box<dyn Run>>>,
}

thread_local! {
    /// The mailbox whose turn this thread is running.
    static CURRENT: RefCell<Option<Arc<Slot>>> = const { RefCell::new(None) };
}

impl Slot {
    /// The mailbox this thread is running, if it is a worker in the middle of a turn.
    pub(crate) fn current() -> Option<Arc<Self>> {
        CURRENT.with_borrow(Clone::clone)
    }

    /// There may be something to do. Coalesces with a turn that has not started.
    pub(crate) fn wake(self: &Arc<Self>) {
        if self.at.fetch_or(QUEUED, Ordering::AcqRel) == RESTING {
            self.queue.push(Arc::clone(self));
        }
    }

    fn node(&self) -> MutexGuard<'_, Option<Box<dyn Run>>> {
        self.node.lock().expect("an actor panicked")
    }

    /// Run one message. Returns the slot if it should go back in the queue.
    fn turn(self: Arc<Self>) -> Option<Arc<Self>> {
        self.at.swap(RUNNING, Ordering::AcqRel);
        CURRENT.set(Some(Arc::clone(&self)));
        let mut node = self.node();
        let step = node.as_mut().map_or(Step::Idle, |node| node.poll());
        let finished = if step == Step::Halted {
            node.take()
        } else {
            None
        };
        drop(node);
        CURRENT.set(None);

        match step {
            Step::Ran => {
                self.at.swap(QUEUED, Ordering::AcqRel);
                Some(self)
            }
            // A wake that arrived during the turn left its mark for this to find.
            Step::Idle | Step::Blocked => {
                (self.at.fetch_and(QUEUED, Ordering::AcqRel) & QUEUED != 0).then_some(self)
            }
            Step::Halted => {
                self.queue.retire(&self);
                drop(finished);
                None
            }
        }
    }
}

// ────────────────────────────────────────────────────────────────────────────
// Feeding a mailbox
// ────────────────────────────────────────────────────────────────────────────

/// The sending end of one inbox, which wakes the mailbox it feeds on every delivery and once
/// more when it is dropped, so that a mailbox with no senders left can finish.
///
/// The message is pushed before the wake. Waking first could find the inbox empty and rest just
/// before the message lands.
pub struct GreenSender<T> {
    tx: SpscSender<T>,
    // Declared after `tx`, so the channel has closed by the time this wakes.
    waker: WakeOnDrop,
    params: SchedulerParams,
}

struct WakeOnDrop(Waker);

impl Drop for WakeOnDrop {
    fn drop(&mut self) {
        self.0.wake();
    }
}

impl<T> GreenSender<T> {
    /// Pair an inbox sender with the waker of the mailbox that owns the receiver.
    #[must_use]
    pub fn new(tx: SpscSender<T>, waker: Waker) -> Self {
        Self::new_with_params(tx, waker, SchedulerParams::DEFAULT)
    }

    /// [`new`](Self::new) with explicit backoff tuning for [`send`](Self::send). Tests use
    /// this to make the timeout short; production senders have no reason to deviate from
    /// [`SchedulerParams::DEFAULT`].
    #[must_use]
    pub fn new_with_params(tx: SpscSender<T>, waker: Waker, params: SchedulerParams) -> Self {
        params.validate();
        Self {
            tx,
            waker: WakeOnDrop(waker),
            params,
        }
    }

    /// Deliver a message, waiting with bounded patience when the inbox is full.
    ///
    /// For a thread of its own. An actor in a [`RunQueue`] returns its message and lets
    /// [`send_port`](crate::mealy::send_port) deliver it, because waiting here holds a worker.
    ///
    /// # Errors
    ///
    /// [`SendError::Timeout`] if the inbox stayed full past `params.max_backoff`;
    /// [`SendError::Disconnected`] if the actor is gone.
    pub fn send(&self, msg: T) -> Result<(), SendError> {
        crate::send_with_backoff(&self.tx, msg, &self.params)?;
        self.waker.0.wake();
        Ok(())
    }
}

impl<T> PortTarget<T> for GreenSender<T> {
    fn try_deliver(&self, msg: T) -> Result<(), TrySendError<T>> {
        self.tx.try_send(msg)?;
        self.waker.0.wake();
        Ok(())
    }
}

impl<T> std::fmt::Debug for GreenSender<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GreenSender").finish_non_exhaustive()
    }
}

/// An inbox whose sender wakes `waker`. The receiver goes to the mailbox at that [`Place`].
#[must_use]
pub fn green_channel<T>(capacity: usize, waker: Waker) -> (GreenSender<T>, SpscReceiver<T>) {
    let (tx, rx) = spsc_channel(capacity);
    (GreenSender::new(tx, waker), rx)
}
