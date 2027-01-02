//! One queue of runnable mailboxes, shared by a set of worker threads.
//!
//! A worker takes the mailbox at the front, runs one message, and puts the mailbox at the back
//! if it has more. Every runnable mailbox therefore gets a turn before any gets a second, however
//! deep one of them is, so mailboxes need no priority among themselves. When nobody else is
//! waiting the front *is* the back, and the worker carries on with the mailbox it had, without
//! going through the queue's lock.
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
//!
//! An actor that panics loses its own mailbox and nobody else's. The panic is reported as usual,
//! and its peers find their channels closed. A build that aborts on panic stops the process.

use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{Arc, Condvar, LazyLock, Mutex, MutexGuard, TryLockError};

use crate::cache_padded::CachePadded;
use crate::host::Bell;
use crate::mealy::{Inbox, Lane, Lanes, Node, PortTarget, Prioritized, Step, Transducer, Wiring};
use crate::sharded::{InboxBuilder, ShardedInbox};
use crate::spsc::{SpscReceiver, SpscSender, TrySendError, spsc_channel};
use crate::{ActorHandle, SchedulerParams, Waker, WorkerSpawner};

thread_local! {
    /// Whether this thread works for a [`RunQueue`], and so belongs to nobody's event loop.
    static IS_WORKER: Cell<bool> = const { Cell::new(false) };
}

/// Take a lock that is held for a few loads and stores at a time.
///
/// Anybody may wake a mailbox, and one of them is a browser's main thread, which traps when it
/// blocks. So only a worker blocks here. Any other thread polls until the holder is done.
pub(crate) fn lock_briefly<T>(lock: &Mutex<T>) -> MutexGuard<'_, T> {
    if IS_WORKER.get() {
        return lock.lock().expect("a lock's holder panicked");
    }
    loop {
        match lock.try_lock() {
            Ok(guard) => return guard,
            Err(TryLockError::WouldBlock) => std::thread::yield_now(),
            Err(TryLockError::Poisoned(_)) => panic!("a lock's holder panicked"),
        }
    }
}

/// An actor with its mailbox: what waits in the queue and what a worker runs.
pub trait Run: Send {
    /// Take at most one message and run it.
    fn poll(&mut self) -> Step;
}

impl<T, W, I> Run for Node<T, W, I>
where
    T: Transducer<Output: Send> + Send,
    W: Wiring<Out = T::Output> + Send,
    I: Inbox<Item = T::Input> + Send,
{
    fn poll(&mut self) -> Step {
        Node::poll(self)
    }
}

/// The queue and its workers. Dropping it stops them: each finishes the message it is running,
/// and the last to leave drops every mailbox.
pub struct RunQueue(Arc<Shared>);

/// Threads for [`RunQueue::shared`]. They live as long as the process.
struct Threads;

impl WorkerSpawner for Threads {
    fn spawn(&self, worker: impl FnOnce() + Send + 'static) {
        std::thread::Builder::new()
            .name("run-queue".into())
            .spawn(worker)
            .expect("start a run queue worker");
    }
}

impl RunQueue {
    /// The queue every mailbox in the process shares, with a worker for each core.
    ///
    /// It never closes. A mailbox leaves when its senders are gone or its [`Seat`] is dropped.
    #[must_use]
    pub fn shared() -> &'static Self {
        static SHARED: LazyLock<RunQueue> = LazyLock::new(|| {
            let cores = std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
            RunQueue::new(cores, Threads)
        });
        &SHARED
    }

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
            at: CachePadded::new(AtomicU8::new(RESTING)),
            evicted: AtomicBool::new(false),
            node: Mutex::new(None),
        }))
    }
}

impl Drop for RunQueue {
    fn drop(&mut self) {
        let mut state = self.0.lock();
        state.closed = true;
        self.0.wanted.store(true, Ordering::Relaxed);
        drop(state);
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
    pub fn start(self, node: impl Run + 'static) -> Seat {
        let mut state = self.0.queue.lock();
        if state.closed {
            // Dropped after the lock: a mailbox closes its own channels, which wakes others.
            drop(state);
            return Seat(None);
        }
        *self.0.node() = Some(Box::new(node));
        state.slots.push(Arc::clone(&self.0));
        drop(state);
        self.0.wake();
        Seat(Some(self.0))
    }
}

/// An occupied place. Dropping it evicts the mailbox: a turn already running finishes, then a
/// worker drops the actor and its inboxes with whatever is still in them.
#[must_use = "dropping the seat evicts the mailbox"]
pub struct Seat(Option<Arc<Slot>>);

impl Seat {
    /// Give up the right to evict. The mailbox stays until it has no senders left.
    pub fn keep(mut self) {
        self.0 = None;
    }
}

impl Drop for Seat {
    fn drop(&mut self) {
        if let Some(slot) = &self.0 {
            slot.evict();
        }
    }
}

impl std::fmt::Debug for Seat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Seat").finish_non_exhaustive()
    }
}

#[derive(Default)]
struct Shared {
    state: Mutex<State>,
    work: Condvar,
    /// Whether a worker should come back to the queue after the message it is running: another
    /// mailbox is waiting, or the queue has closed. Written under the lock and read without it.
    /// A reader that misses a change finds it after one more message.
    wanted: AtomicBool,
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
        lock_briefly(&self.state)
    }

    fn push(&self, slot: Arc<Slot>) {
        let mut state = self.lock();
        if state.closed {
            return;
        }
        state.ready.push_back(slot);
        self.wanted.store(true, Ordering::Relaxed);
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
                self.wanted
                    .store(!state.ready.is_empty(), Ordering::Relaxed);
                return Some(slot);
            }
            state = self.work.wait(state).expect("a worker panicked");
        }
    }

    fn work(&self) {
        IS_WORKER.set(true);
        let _leave = Leave(self);
        let mut unfinished = None;
        while let Some(slot) = self.next(unfinished.take()) {
            unfinished = Slot::turn(slot);
        }
    }

    /// Count a worker out. The last one drops every mailbox, which is what ends the cycle
    /// between the queue and the slots in it.
    fn leave(&self) {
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
            discard(node);
        }
    }

    fn retire(&self, gone: &Arc<Slot>) {
        self.lock().slots.retain(|slot| !Arc::ptr_eq(slot, gone));
    }
}

/// A worker's place in the count, given up however the worker ends.
struct Leave<'a>(&'a Shared);

impl Drop for Leave<'_> {
    fn drop(&mut self) {
        self.0.leave();
    }
}

/// Drop a mailbox. Its actor's destructor may panic, and the worker has others to look after.
fn discard(node: Option<Box<dyn Run>>) {
    // The panic hook has reported it, and there is nothing left of the mailbox to repair.
    let _reported = catch_unwind(AssertUnwindSafe(|| drop(node)));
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
    /// On a cache line of its own. Every sender writes it on every message, and the worker reads
    /// the rest of the slot on every message.
    at: CachePadded<AtomicU8>,
    /// Set before the wake that brings a worker to drop the mailbox.
    evicted: AtomicBool,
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

    /// Have a worker drop the mailbox instead of running it.
    pub(crate) fn evict(self: &Arc<Self>) {
        self.evicted.store(true, Ordering::Release);
        self.wake();
    }

    /// Whether the worker running this mailbox has something to do other than its next message.
    fn is_wanted_back(&self) -> bool {
        self.evicted.load(Ordering::Acquire) || self.queue.wanted.load(Ordering::Relaxed)
    }

    fn node(&self) -> MutexGuard<'_, Option<Box<dyn Run>>> {
        lock_briefly(&self.node)
    }

    /// Run one message, and the ones after it for as long as no other mailbox is waiting.
    /// Returns the slot if it should go back in the queue.
    fn turn(self: Arc<Self>) -> Option<Arc<Self>> {
        self.at.swap(RUNNING, Ordering::AcqRel);
        CURRENT.set(Some(Arc::clone(&self)));
        let mut node = self.node();
        let step = match node.as_mut() {
            None => Step::Idle,
            Some(_) if self.evicted.load(Ordering::Acquire) => Step::Halted,
            // Unwind safe because a mailbox that panicked is dropped and never polled again.
            Some(node) => catch_unwind(AssertUnwindSafe(|| {
                loop {
                    let step = node.poll();
                    if step != Step::Ran || self.is_wanted_back() {
                        return step;
                    }
                }
            }))
            .unwrap_or(Step::Halted),
        };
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
                discard(finished);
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
    waker: LastWake,
}

/// A sender's hold on the mailbox it feeds. Declared after the lanes it goes with, so that they
/// have closed by the time this wakes the mailbox to find out.
pub(crate) struct LastWake(pub(crate) Waker);

impl Drop for LastWake {
    fn drop(&mut self) {
        self.0.wake();
    }
}

impl<T> GreenSender<T> {
    /// Pair an inbox sender with the waker of the mailbox that owns the receiver.
    #[must_use]
    pub fn new(tx: SpscSender<T>, waker: Waker) -> Self {
        Self {
            tx,
            waker: LastWake(waker),
        }
    }

    /// Whether the inbox has no room for a message. A wiring that must fill several inboxes or
    /// none asks each first, as [`SpscSender::is_full`] explains.
    #[must_use]
    pub fn is_full(&self) -> bool {
        self.tx.is_full()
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

/// Registers the producers of an actor that will run in a [`RunQueue`], or on a host thread that
/// answers a [`Bell`].
///
/// The [`ActorHandle`]s are the same type, so a producer cannot tell which it is sending to.
/// `Message::Shutdown` ends the mailbox at either.
pub struct MailboxBuilder<D, C, M, P = Place> {
    place: P,
    waker: Waker,
    lanes: LaneBuilders<D, C, M>,
    params: SchedulerParams,
}

type LaneBuilders<D, C, M> = Lanes<InboxBuilder<C>, InboxBuilder<M>, InboxBuilder<D>>;

fn lane_builders<D, C, M>(data_capacity: usize, params: &SchedulerParams) -> LaneBuilders<D, C, M> {
    params.validate();
    Lanes {
        control: InboxBuilder::new(params.control_mgmt_buffer_size),
        management: InboxBuilder::new(params.control_mgmt_buffer_size),
        data: InboxBuilder::new(data_capacity),
    }
}

/// The three lanes of a mailbox, taken by priority.
pub type Mail<D, C, M> = Prioritized<ShardedInbox<C>, ShardedInbox<M>, ShardedInbox<D>>;

impl<D, C, M, P> MailboxBuilder<D, C, M, P> {
    /// Register a producer, with a ring of its own in every lane.
    pub fn add_producer(&mut self) -> ActorHandle<D, C, M> {
        ActorHandle {
            tx_data: self.lanes.data.add_producer(),
            tx_control: self.lanes.control.add_producer(),
            tx_mgmt: self.lanes.management.add_producer(),
            waker: LastWake(self.waker.clone()),
            params: self.params,
        }
    }

    fn seal(self) -> (P, Mail<D, C, M>) {
        let lanes = Lanes {
            control: self.lanes.control.build(),
            management: self.lanes.management.build(),
            data: self.lanes.data.build(),
        };
        (self.place, lanes.by_priority(self.params))
    }
}

impl<D, C, M> MailboxBuilder<D, C, M, ()> {
    /// Give each producer room for `data_capacity` data messages to whoever answers `bell`.
    #[must_use]
    pub fn hosted(bell: Arc<Bell>, data_capacity: usize, params: SchedulerParams) -> Self {
        Self {
            place: (),
            waker: Waker::hosted(bell),
            lanes: lane_builders(data_capacity, &params),
            params,
        }
    }

    /// What the host reads, usually through a [`Node`].
    #[must_use]
    pub fn mail(self) -> Mail<D, C, M> {
        self.seal().1
    }
}

impl<D, C, M> MailboxBuilder<D, C, M> {
    /// Give each producer room for `data_capacity` data messages.
    #[must_use]
    pub fn new(place: Place, data_capacity: usize, params: SchedulerParams) -> Self {
        Self {
            waker: place.waker(),
            place,
            lanes: lane_builders(data_capacity, &params),
            params,
        }
    }

    /// Start the actor. It takes its lanes by priority.
    pub fn start<T, W>(self, actor: T, wiring: W) -> Seat
    where
        T: Transducer<Input = Lane<C, M, D>, Output: Send> + Send + 'static,
        W: Wiring<Out = T::Output> + Send + 'static,
        D: Send + 'static,
        C: Send + 'static,
        M: Send + 'static,
    {
        let (place, mail) = self.seal();
        place.start(Node::new(actor, mail, wiring))
    }
}

/// An inbox whose sender wakes `waker`. The receiver goes to the mailbox at that [`Place`].
#[must_use]
pub fn green_channel<T>(capacity: usize, waker: Waker) -> (GreenSender<T>, SpscReceiver<T>) {
    let (tx, rx) = spsc_channel(capacity);
    (GreenSender::new(tx, waker), rx)
}
