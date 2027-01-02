//! Actors, their mailboxes, and the one queue that runs them.
//!
//! An actor is a [`Handler`]: its `self` is static, and state arrives with each message and leaves
//! with what the handler returns. A [`MailboxBuilder`] gives it three bounded lanes, taken
//! Control → Management → Control → Data, and a place to run: the [`RunQueue`], or a thread that
//! answers a [`Bell`] between waits on an event loop of its own.
//!
//! A turn is one message, and more only while no other actor is waiting. An actor never waits in
//! a turn. What it cannot deliver stays in its outbox and it rests until there is room, and an
//! actor with more to do sends itself a message.
//!
//! ```
//! use actor_scheduler::mealy::{Flush, Wiring, send_port};
//! use actor_scheduler::{
//!     Handler, HandlerError, MailboxBuilder, Message, RunQueue, SchedulerParams, Stateful,
//! };
//! use std::sync::mpsc::{Sender, channel};
//!
//! struct Sum(u64);
//! struct Adder;
//! impl Handler<(Sum, u64), (Sum, !), (Sum, !)> for Adder {
//!     type Out = (Sum, Option<u64>);
//!     fn handle_data(&self, (Sum(sum), n): (Sum, u64)) -> Result<Self::Out, HandlerError> {
//!         Ok((Sum(sum + n), Some(sum + n)))
//!     }
//!     fn handle_control(&self, (_, msg): (Sum, !)) -> Result<Self::Out, HandlerError> {
//!         msg
//!     }
//!     fn handle_management(&self, (_, msg): (Sum, !)) -> Result<Self::Out, HandlerError> {
//!         msg
//!     }
//! }
//!
//! struct Totals(Sender<u64>);
//! impl Wiring for Totals {
//!     type Out = Option<u64>;
//!     fn flush(&mut self, total: &mut Self::Out) -> Flush {
//!         send_port(total, &self.0)
//!     }
//! }
//!
//! let (totals, heard) = channel();
//! let mut mailbox =
//!     MailboxBuilder::new(RunQueue::shared().place(), 8, SchedulerParams::DEFAULT);
//! let adder = mailbox.add_producer();
//! let seat = mailbox.start(Stateful::new(Adder, Sum(0)), Totals(totals));
//! adder.send(Message::Data(2)).unwrap();
//! adder.send(Message::Data(3)).unwrap();
//! assert_eq!(heard.iter().take(2).collect::<Vec<_>>(), [2, 5]);
//! drop(seat);
//! ```

mod cache_padded;
mod error;
mod handler;
mod host;
pub mod mealy;
mod params;
mod run_queue;
pub mod sharded;
pub mod spsc;

pub use error::{HandlerError, HandlerResult, SendError};
pub use handler::{Handler, Stateful};
pub use host::Bell;
pub use params::SchedulerParams;
pub use run_queue::{GreenSender, Mail, MailboxBuilder, Place, Run, RunQueue, Seat, green_channel};
pub use spsc::TrySendError;

use run_queue::LastWake;
use spsc::SpscSender;
use std::sync::Arc;
use std::time::Duration;

/// A message on one of an actor's three lanes, or the signal to stop.
///
/// Among messages that are waiting, Control goes before Management and Management before Data.
/// Order is kept within a lane and never promised between lanes. No lane keeps its turn for
/// longer than its burst limit, so none starves.
#[derive(Debug)]
pub enum Message<D, C, M> {
    /// Volume: frames, output, events.
    Data(D),
    /// What cannot wait: input, resizes, close requests.
    Control(C),
    /// Lifecycle and configuration.
    Management(M),
    /// Stop. The actor never sees it: a latch that needs no room ends the mailbox before
    /// anything still waiting in it.
    Shutdown,
}

/// Starts a worker on its own execution resource. Implementations own the worker's lifetime and
/// must surface startup failures.
pub trait WorkerSpawner {
    /// Start a worker without waiting for its actor loop to finish.
    fn spawn(&self, worker: impl FnOnce() + Send + 'static);
}

impl<'scope, 'env> WorkerSpawner for &'scope std::thread::Scope<'scope, 'env> {
    fn spawn(&self, worker: impl FnOnce() + Send + 'static) {
        std::thread::Scope::spawn(self, worker);
    }
}

/// How to end a wait inside a platform's own event loop, such as by posting it an event.
///
/// The wake must outlast the call: a wait that starts just afterwards has to end too. A
/// [`Bell`] calls this once for each time the loop's thread answers it.
pub trait WakeHandler: Send + Sync {
    /// Wake the event loop. Never re-enters its actor inline.
    fn wake(&self);
}

/// Fibonacci hash constant for jitter calculation.
const JITTER_HASH_CONSTANT: u64 = 0x9e3779b97f4a7c15;

/// Mixes the attempt number into the wall-clock nanoseconds before hashing,
/// so consecutive attempts on the same thread still land in different buckets.
const ATTEMPT_MIX_CONSTANT: u64 = 0x517cc1b727220a95;

/// Calculate exponential backoff with jitter.
///
/// Uses a simple exponential backoff strategy with added jitter to prevent
/// thundering herd problems when multiple actors wake simultaneously.
fn backoff_with_jitter(attempt: u32, params: &SchedulerParams) -> Result<Duration, SendError> {
    let base_micros = params.min_backoff.as_micros() as u64;
    let max_micros = params.max_backoff.as_micros() as u64;

    let multiplier = 2u64.saturating_pow(attempt);
    let backoff_micros = base_micros.saturating_mul(multiplier);
    if backoff_micros > max_micros {
        return Err(SendError::Timeout);
    }

    // Add jitter: random value between [min_pct%, (min_pct+range_pct)%] of backoff
    // Use wall clock time for actual randomness (prevents thundering herd)
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or(Duration::from_secs(0));

    // Mix nanoseconds with attempt number for better distribution across threads
    let hash = (now.as_nanos() as u64 ^ (attempt as u64).wrapping_mul(ATTEMPT_MIX_CONSTANT))
        .wrapping_mul(JITTER_HASH_CONSTANT);

    let jitter_pct = params.jitter_min_pct + (hash % params.jitter_range_pct);
    let jittered_micros = (backoff_micros * jitter_pct) / 100;

    Ok(Duration::from_micros(jittered_micros))
}

/// One producer of a mailbox, with a ring of its own in every lane.
///
/// Not `Clone`. Every producer comes from [`MailboxBuilder::add_producer`], so no two senders
/// ever contend for a ring.
pub struct ActorHandle<D, C, M> {
    tx_data: SpscSender<D>,
    tx_control: SpscSender<C>,
    tx_mgmt: SpscSender<M>,
    // Drop after the lanes so the last wake observes their disconnection.
    waker: LastWake,
    params: SchedulerParams,
}

impl<D, C, M> std::fmt::Debug for ActorHandle<D, C, M> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ActorHandle").finish_non_exhaustive()
    }
}

/// Send with retry and exponential backoff + jitter for fairness.
///
/// Backoff strategy:
/// 1. Spin (immediate retry) for first `params.spin_attempts`
/// 2. Yield (cooperative) for next `params.yield_attempts`
/// 3. Sleep (blocking) with exponential backoff for remaining attempts
///
/// Used for control and management lanes to prevent thundering herd when
/// multiple senders compete for buffer space.
pub(crate) fn send_with_backoff<T>(
    tx: &SpscSender<T>,
    mut msg: T,
    params: &SchedulerParams,
) -> Result<(), SendError> {
    let mut attempt = 0u32;
    loop {
        match tx.try_send(msg) {
            Ok(()) => return Ok(()),
            Err(spsc::TrySendError::Full(returned_msg)) => {
                // Restore message for retry
                msg = returned_msg;

                // Backoff strategy: spin → yield → sleep
                if attempt < params.spin_attempts {
                    // Phase 1: Spin (immediate retry, hot loop)
                    // No sleep/yield - just retry immediately
                } else if attempt < params.spin_attempts + params.yield_attempts {
                    // Phase 2: Yield (cooperative, let other threads run)
                    std::thread::yield_now();
                } else {
                    // Phase 3: Sleep (exponential backoff with jitter)
                    let sleep_attempt = attempt - (params.spin_attempts + params.yield_attempts);
                    let backoff = backoff_with_jitter(sleep_attempt, params)?;
                    std::thread::sleep(backoff);
                }

                attempt = attempt.saturating_add(1);
            }
            Err(spsc::TrySendError::Disconnected(_)) => {
                return Err(SendError::Disconnected);
            }
        }
    }
}

impl<D, C, M> ActorHandle<D, C, M> {
    /// Send from a thread of its own, waiting while the lane is full.
    ///
    /// An actor returns its message and lets [`send_port`](mealy::send_port) deliver it instead,
    /// because waiting in a turn holds a worker that other mailboxes need.
    ///
    /// # Errors
    ///
    /// [`SendError::Disconnected`] if the actor is gone, and [`SendError::Timeout`] if a Control
    /// or Management lane stayed full past `params.max_backoff`. Data waits for as long as it
    /// takes.
    pub fn send(&self, msg: Message<D, C, M>) -> Result<(), SendError> {
        match msg {
            Message::Data(mut msg) => {
                while let Err(refused) = self.tx_data.try_send(msg) {
                    msg = match refused {
                        TrySendError::Full(msg) => msg,
                        TrySendError::Disconnected(_) => return Err(SendError::Disconnected),
                    };
                    std::thread::yield_now();
                }
            }
            Message::Control(msg) => send_with_backoff(&self.tx_control, msg, &self.params)?,
            Message::Management(msg) => send_with_backoff(&self.tx_mgmt, msg, &self.params)?,
            Message::Shutdown => {
                self.waker.0.stop();
                return Ok(());
            }
        }
        self.waker.0.wake();
        Ok(())
    }

    /// Wakes this actor without sending it a message.
    #[must_use]
    pub fn waker(&self) -> Waker {
        self.waker.0.clone()
    }
}

/// How a wiring reaches the actor: one try, and a refused message comes back.
impl<D, C, M> mealy::PortTarget<Message<D, C, M>> for ActorHandle<D, C, M> {
    fn try_deliver(&self, msg: Message<D, C, M>) -> Result<(), TrySendError<Message<D, C, M>>> {
        match msg {
            Message::Data(msg) => self
                .tx_data
                .try_send(msg)
                .map_err(|e| e.map(Message::Data))?,
            Message::Control(msg) => self
                .tx_control
                .try_send(msg)
                .map_err(|e| e.map(Message::Control))?,
            Message::Management(msg) => self
                .tx_mgmt
                .try_send(msg)
                .map_err(|e| e.map(Message::Management))?,
            Message::Shutdown => {
                self.waker.0.stop();
                return Ok(());
            }
        }
        self.waker.0.wake();
        Ok(())
    }
}

/// Has a mailbox look at its inbox, without sending it a message.
///
/// Wakes coalesce, never block, and do nothing once the mailbox is gone. **Make the work visible,
/// then wake.** Waking first admits a lost wakeup: the actor can look, find nothing, and rest
/// before the message lands.
#[derive(Clone)]
pub struct Waker(Wakes);

/// What runs the actor: whichever worker takes its mailbox next, or the thread that answers a bell.
#[derive(Clone)]
enum Wakes {
    Mailbox(Arc<run_queue::Slot>),
    Host(Arc<Bell>),
}

impl Waker {
    pub(crate) fn queued(slot: Arc<run_queue::Slot>) -> Self {
        Self(Wakes::Mailbox(slot))
    }

    pub(crate) fn hosted(bell: Arc<Bell>) -> Self {
        Self(Wakes::Host(bell))
    }

    /// Signal the actor that it has work.
    pub fn wake(&self) {
        match &self.0 {
            Wakes::Mailbox(slot) => slot.wake(),
            Wakes::Host(bell) => bell.ring(),
        }
    }

    /// End the mailbox.
    fn stop(&self) {
        match &self.0 {
            Wakes::Mailbox(slot) => slot.evict(),
            Wakes::Host(bell) => bell.stop(),
        }
    }
}

impl std::fmt::Debug for Waker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Waker").finish_non_exhaustive()
    }
}

#[cfg(test)]
mod delivery_tests {
    use super::*;
    use mealy::{Flush, Inbox, Lane, send_port};

    type Producer = ActorHandle<i32, i32, i32>;

    fn mailbox(capacity: usize) -> (Producer, Mail<i32, i32, i32>) {
        let bell = Arc::new(Bell::new(None));
        let mut builder = MailboxBuilder::hosted(bell, capacity, SchedulerParams::DEFAULT);
        let handle = builder.add_producer();
        (handle, builder.mail())
    }

    #[test]
    fn a_port_reaches_the_lane_it_names() {
        let (tx, mut mail) = mailbox(4);
        for msg in [
            Message::Data(3),
            Message::Management(2),
            Message::Control(1),
        ] {
            assert_eq!(send_port(&mut Some(msg), &tx), Flush::Done);
        }
        assert!(matches!(mail.take(), Ok(Lane::Control(1))));
        assert!(matches!(mail.take(), Ok(Lane::Management(2))));
        assert!(matches!(mail.take(), Ok(Lane::Data(3))));
    }

    #[test]
    fn a_port_to_a_full_lane_keeps_its_message() {
        let (tx, _mail) = mailbox(2);
        while send_port(&mut Some(Message::Data(1)), &tx) == Flush::Done {}

        let mut port = Some(Message::Data(99));
        assert_eq!(send_port(&mut port, &tx), Flush::Blocked);
        assert!(matches!(port, Some(Message::Data(99))));
    }

    #[test]
    fn a_port_to_a_dropped_mailbox_keeps_its_message() {
        let (tx, mail) = mailbox(2);
        drop(mail);

        let mut port = Some(Message::Data(5));
        assert_eq!(send_port(&mut port, &tx), Flush::Disconnected);
        assert!(matches!(port, Some(Message::Data(5))));
        assert_eq!(tx.send(Message::Data(6)), Err(SendError::Disconnected));
    }
}

// Tests targeting missed mutations in backoff_with_jitter and send_with_backoff.
// These functions are private so tests live in the same module.
#[cfg(test)]
mod backoff_unit_tests {
    use super::*;
    use std::time::Duration;

    fn params_with_bounds(min_us: u64, max_us: u64) -> SchedulerParams {
        SchedulerParams {
            min_backoff: Duration::from_micros(min_us),
            max_backoff: Duration::from_micros(max_us),
            jitter_min_pct: 50,
            jitter_range_pct: 49,
            ..SchedulerParams::DEFAULT
        }
    }

    // Kills: replace > with == (would only timeout at exact max, not above)
    // Kills: replace > with < (would timeout when still under max)
    #[test]
    fn backoff_returns_timeout_when_over_max() {
        // min=100us, max=1000us. attempt=4: backoff = 100 * 2^4 = 1600 > 1000 → Timeout
        let params = params_with_bounds(100, 1000);
        assert!(
            matches!(backoff_with_jitter(4, &params), Err(SendError::Timeout)),
            "Should return Timeout when backoff_micros > max_micros"
        );
    }

    // Kills: replace > with >= (>= fires at equality; > should NOT fire at equality)
    #[test]
    fn backoff_returns_ok_at_exact_max() {
        // min=max=100us. attempt=0: backoff = 100 * 1 = 100, max = 100.
        // `100 > 100` is false → should return Ok, not Timeout.
        let params = params_with_bounds(100, 100);
        assert!(
            backoff_with_jitter(0, &params).is_ok(),
            "backoff == max should NOT trigger timeout (> not >=)"
        );
    }

    #[test]
    fn backoff_returns_ok_when_under_max() {
        // min=100us, max=10000us. attempt=0: backoff=100 < 10000 → Ok
        let params = params_with_bounds(100, 10_000);
        assert!(
            backoff_with_jitter(0, &params).is_ok(),
            "Should return Ok when backoff_micros < max_micros"
        );
    }

    // Kills arithmetic mutations on lines 645-646:
    //   replace + with - (jitter_min + hash%range)
    //   replace % with / or + (hash % jitter_range_pct)
    //   replace * with + or / (backoff * jitter_pct)
    //   replace / with % or * (result / 100)
    //
    // Strategy: verify output duration is in [backoff*jitter_min/100, backoff*(jitter_min+range-1)/100]
    #[test]
    fn backoff_duration_within_jitter_bounds() {
        // backoff = 10000us, jitter 50-98% → duration in [5000, 9800] us
        let params = params_with_bounds(10_000, 1_000_000);
        let backoff_us = 10_000u64;
        let min_expected = Duration::from_micros(backoff_us * 50 / 100);
        let max_expected = Duration::from_micros(backoff_us * 98 / 100);

        // Run multiple times to exercise varying hash values
        for _ in 0..20 {
            let dur = backoff_with_jitter(0, &params).unwrap();
            assert!(
                dur >= min_expected,
                "Duration {}us below minimum {}us",
                dur.as_micros(),
                min_expected.as_micros()
            );
            assert!(
                dur <= max_expected,
                "Duration {}us above maximum {}us",
                dur.as_micros(),
                max_expected.as_micros()
            );
        }
    }

    // Kills: replace backoff_with_jitter with Ok(Default::default())
    #[test]
    fn backoff_duration_nonzero_for_nonzero_backoff() {
        let params = params_with_bounds(1000, 1_000_000);
        let dur = backoff_with_jitter(0, &params).unwrap();
        assert!(
            dur.as_micros() >= 500,
            "Duration should be at least 50% of 1000us"
        );
    }

    // Kills: send_with_backoff arithmetic/comparison mutations via observable behavior
    #[test]
    fn send_with_backoff_succeeds_on_empty_channel() {
        let (tx, _rx) = spsc::spsc_channel::<u32>(4);
        let params = SchedulerParams::DEFAULT;
        assert!(send_with_backoff(&tx, 42u32, &params).is_ok());
    }

    #[test]
    fn send_with_backoff_returns_disconnected_when_receiver_dropped() {
        let (tx, rx) = spsc::spsc_channel::<u32>(4);
        drop(rx);
        let params = SchedulerParams::DEFAULT;
        assert!(
            matches!(
                send_with_backoff(&tx, 42, &params),
                Err(SendError::Disconnected)
            ),
            "Should return Disconnected when receiver has dropped"
        );
    }

    // Kills: comparison mutations on attempt thresholds (< vs == vs <=)
    // With correct code: spin phase attempts 0..spin_attempts, then times out via backoff.
    // With wrong comparisons: phase transitions differ, but timeout still fires since
    // we use instant-timeout params (max_backoff barely above min_backoff).
    #[test]
    fn send_with_backoff_returns_timeout_on_permanently_full_channel() {
        // Channel of capacity 2, fill it. Use minimal backoff so timeout fires on attempt 1.
        let (tx, _rx) = spsc::spsc_channel::<u32>(2);
        tx.try_send(1u32).unwrap();
        tx.try_send(2u32).unwrap();

        let params = SchedulerParams {
            spin_attempts: 0,
            yield_attempts: 0,
            min_backoff: Duration::from_micros(1),
            max_backoff: Duration::from_micros(1),
            jitter_min_pct: 50,
            jitter_range_pct: 49,
            ..SchedulerParams::DEFAULT
        };
        // attempt=0 → sleep phase, sleep_attempt=0, backoff=1*1=1, max=1, 1>1 false → sleep
        // attempt=1 → sleep phase, sleep_attempt=1, backoff=1*2=2, max=1, 2>1 → Timeout
        assert!(
            matches!(send_with_backoff(&tx, 3, &params), Err(SendError::Timeout)),
            "Should return Timeout when channel permanently full"
        );
    }
}
