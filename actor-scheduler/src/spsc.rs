//! Wait-free SPSC ring buffer.
//!
//! Single-producer, single-consumer bounded queue. The producer owns the tail
//! (write position) and the consumer owns the head (read position). Send is a
//! single `AtomicUsize::store(Release)`, recv is a single `AtomicUsize::load(Acquire)`.
//! No CAS, no retry, no contention between producers — each producer gets its
//! own channel.
//!
//! A mailbox in a [`RunQueue`](crate::RunQueue) that finds the ring full rests,
//! and the receive that finds the ring drained wakes it. Neither costs anything
//! on a send that fits or a receive that finds a message.
//!
//! Cache-line padding on head and tail prevents false sharing between the
//! producer and consumer cores.
//!
//! # Safety
//!
//! The ring buffer uses `UnsafeCell<MaybeUninit<T>>` for the slot array.
//! Safety invariants:
//! - Only the producer writes to slots (at `tail % cap`)
//! - Only the consumer reads from slots (at `head % cap`)
//! - A slot is only written when `tail - head < cap` (not full)
//! - A slot is only read when `head != tail` (not empty)
//! - Slots are `ptr::write` / `ptr::read` (no double-drop)

use crate::cache_padded::{CACHE_LINE, CachePadded};
use crate::run_queue::Slot;
use std::cell::{Cell, UnsafeCell};
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering, fence};
use std::sync::{Arc, Mutex};

/// Errors returned by `SpscSender::try_send`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrySendError<T> {
    /// Buffer is full. Returns the message.
    Full(T),
    /// Consumer dropped. Returns the message.
    Disconnected(T),
}

/// Errors returned by `SpscReceiver::try_recv`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TryRecvError {
    /// Buffer is empty.
    Empty,
    /// Producer dropped.
    Disconnected,
}

/// Shared ring buffer backing a single SPSC channel.
///
/// `#[repr(C)]` fixes field order so read-only / teardown-only metadata stays
/// together on the first cache line of the struct, followed by `head` and
/// `tail` on their own cache lines. Because `align_of::<RingBuffer<T>>()` is
/// `CACHE_LINE`, `Arc` also pads `ArcInner`'s refcounts onto a separate line
/// ahead of the ring metadata.
#[repr(C)]
struct RingBuffer<T> {
    /// Slots. Power-of-2 length for fast modulo via bitmask.
    buffer: Box<[UnsafeCell<MaybeUninit<T>>]>,
    /// Capacity (always a power of 2).
    cap: usize,
    /// Bitmask: `cap - 1`. Index = position & mask.
    mask: usize,
    /// Set (Release) by the producer's Drop, AFTER its last `tail` publish.
    /// The consumer reads it with Acquire, so observing `true` makes every
    /// message the producer ever published visible — which is what makes
    /// "disconnected AND empty" a drain guarantee instead of a race.
    /// (`Arc::strong_count` cannot serve here: its Relaxed load orders
    /// nothing, so a consumer could see the count drop before the final
    /// tail store and abandon buffered messages.)
    producer_gone: AtomicBool,
    /// Set by the consumer's Drop, so a sender it wakes then finds it gone.
    consumer_gone: AtomicBool,
    /// Set by a mailbox that found the ring full and will rest until it has room.
    waiting: AtomicBool,
    /// Who set `waiting`. Touched only when a ring fills and when it then drains.
    sender: Mutex<Option<Arc<Slot>>>,
    /// Consumer's read position. Only the consumer stores to this.
    head: CachePadded<AtomicUsize>,
    /// Producer's write position. Only the producer stores to this.
    tail: CachePadded<AtomicUsize>,
}

const _: () = {
    assert!(align_of::<RingBuffer<u64>>() == CACHE_LINE);
    assert!(size_of::<RingBuffer<u64>>() == 3 * CACHE_LINE);
    assert!(std::mem::offset_of!(RingBuffer<u64>, head) == CACHE_LINE);
    assert!(std::mem::offset_of!(RingBuffer<u64>, tail) == 2 * CACHE_LINE);
};

// Safety: RingBuffer is shared between exactly one producer thread and one
// consumer thread. The producer only writes tail and buffer slots at tail,
// the consumer only writes head and reads buffer slots at head. AtomicUsize
// provides the cross-thread synchronization via Release/Acquire ordering.
unsafe impl<T: Send> Send for RingBuffer<T> {}
unsafe impl<T: Send> Sync for RingBuffer<T> {}

impl<T> RingBuffer<T> {
    fn new(min_capacity: usize) -> Self {
        // Round up to next power of 2, minimum 2
        let cap = min_capacity.max(2).next_power_of_two();
        let mask = cap - 1;

        let mut buffer = Vec::with_capacity(cap);
        for _ in 0..cap {
            buffer.push(UnsafeCell::new(MaybeUninit::uninit()));
        }

        Self {
            buffer: buffer.into_boxed_slice(),
            cap,
            mask,
            producer_gone: AtomicBool::new(false),
            consumer_gone: AtomicBool::new(false),
            waiting: AtomicBool::new(false),
            sender: Mutex::new(None),
            head: CachePadded::new(AtomicUsize::new(0)),
            tail: CachePadded::new(AtomicUsize::new(0)),
        }
    }

    /// Remember the mailbox this thread is running, if any, so that [`Self::has_room`] wakes it.
    ///
    /// The fence here and the one there order each side's store before its load of the other's.
    /// Either the consumer sees `waiting`, or the sender's next look at `head` sees the drain.
    fn wait_for_room(&self) {
        let Some(slot) = Slot::current() else {
            return;
        };
        *self.sender.lock().expect("ring poisoned") = Some(slot);
        self.waiting.store(true, Ordering::Relaxed);
        fence(Ordering::SeqCst);
    }

    /// Wake a mailbox that is waiting to send. Called when the ring has drained, not on every
    /// receive, so a sender comes back to a whole ring of room rather than to one slot.
    fn has_room(&self) {
        fence(Ordering::SeqCst);
        if !self.waiting.load(Ordering::Relaxed) || !self.waiting.swap(false, Ordering::AcqRel) {
            return;
        }
        let sender = self.sender.lock().expect("ring poisoned").take();
        if let Some(slot) = sender {
            slot.wake();
        }
    }
}

impl<T> Drop for RingBuffer<T> {
    fn drop(&mut self) {
        // Drop any messages still in the buffer
        let head = *self.head.get_mut();
        let tail = *self.tail.get_mut();
        for i in head..tail {
            let idx = i & self.mask;
            // Safety: slots in [head..tail) are initialized
            unsafe {
                self.buffer[idx].get_mut().assume_init_drop();
            }
        }
    }
}

/// Producer end of an SPSC channel. Not Clone — one producer per channel.
///
/// Uses `Cell<usize>` for cached indices so that `try_send` takes `&self`
/// instead of `&mut self`. This allows `ActorHandle::send(&self)` to work
/// with an immutable reference (the handle is stored in a shared Directory).
/// `Cell` is `!Sync`, which is correct — only one thread may use a sender.
pub struct SpscSender<T> {
    ring: Arc<RingBuffer<T>>,
    /// Cached copy of tail. Only this thread writes tail.
    cached_tail: Cell<usize>,
    /// Cached copy of head (may be stale — always conservative).
    cached_head: Cell<usize>,
}

// Safety: SpscSender<T> can be sent to the producer thread.
// Only one SpscSender exists per channel (not Clone).
// Note: SpscSender is !Sync (because of Cell), which is correct for SPSC.
unsafe impl<T: Send> Send for SpscSender<T> {}

/// Consumer end of an SPSC channel. Not Clone — one consumer per channel.
pub struct SpscReceiver<T> {
    ring: Arc<RingBuffer<T>>,
    /// Cached copy of head. Only this thread writes head.
    cached_head: usize,
    /// Cached copy of tail (may be stale — always conservative).
    cached_tail: usize,
    /// Whether the drain that emptied the ring has been announced to a waiting sender.
    announced: bool,
}

// Safety: SpscReceiver<T> can be sent to the consumer thread.
// Only one SpscReceiver exists per channel (not Clone).
unsafe impl<T: Send> Send for SpscReceiver<T> {}

/// Create an SPSC channel with the given minimum capacity.
///
/// Capacity is rounded up to the next power of 2 (minimum 2).
/// Returns `(sender, receiver)`.
#[must_use]
pub fn spsc_channel<T>(min_capacity: usize) -> (SpscSender<T>, SpscReceiver<T>) {
    let ring = Arc::new(RingBuffer::new(min_capacity));

    let sender = SpscSender {
        ring: Arc::clone(&ring),
        cached_tail: Cell::new(0),
        cached_head: Cell::new(0),
    };

    let receiver = SpscReceiver {
        ring,
        cached_head: 0,
        cached_tail: 0,
        announced: true,
    };

    (sender, receiver)
}

impl<T> SpscSender<T> {
    /// Try to send a message. Wait-free: at most one atomic store.
    ///
    /// Takes `&self` (not `&mut self`) thanks to `Cell` for cached indices.
    /// This allows the sender to live behind a shared reference (e.g., in a
    /// Directory struct shared across scoped threads). The `Cell` is `!Sync`,
    /// ensuring only one thread can use the sender at a time.
    ///
    /// Returns `Ok(())` on success, `Err(TrySendError::Full(msg))` if the
    /// buffer is full, or `Err(TrySendError::Disconnected(msg))` if the
    /// consumer has been dropped.
    pub fn try_send(&self, msg: T) -> Result<(), TrySendError<T>> {
        if self.is_full() {
            return Err(TrySendError::Full(msg));
        }
        // Asked second, because a ring that filled and then lost its consumer is not "full".
        if self.is_disconnected() {
            return Err(TrySendError::Disconnected(msg));
        }

        // Write the message into the slot
        let tail = self.cached_tail.get();
        let idx = tail & self.ring.mask;
        // Safety: we verified tail - head < cap, so this slot is not occupied
        // by the consumer. Only we write to slots at tail.
        unsafe {
            (*self.ring.buffer[idx].get()).write(msg);
        }

        // Publish: make the write visible to the consumer
        self.cached_tail.set(tail + 1);
        self.ring
            .tail
            .store(self.cached_tail.get(), Ordering::Release);

        Ok(())
    }

    /// Whether [`try_send`](Self::try_send) would hand a message back as [`TrySendError::Full`].
    ///
    /// Only this sender fills the ring, so room seen here is still there when it sends. A
    /// mailbox that is told the ring is full rests and is woken as if a send had been refused.
    #[must_use]
    pub fn is_full(&self) -> bool {
        let fits = || self.cached_tail.get() - self.cached_head.get() < self.ring.cap;
        let refresh = || {
            self.cached_head.set(self.ring.head.load(Ordering::Acquire));
        };
        if fits() {
            return false;
        }
        refresh();
        if fits() {
            return false;
        }
        self.ring.wait_for_room();
        refresh();
        !fits() && !self.is_disconnected()
    }

    /// Returns true if the consumer has been dropped.
    pub fn is_disconnected(&self) -> bool {
        self.ring.consumer_gone.load(Ordering::Acquire)
    }
}

impl<T> SpscReceiver<T> {
    /// Try to receive a message. Wait-free: at most one atomic store.
    ///
    /// Returns `Ok(msg)` on success, `Err(TryRecvError::Empty)` if the buffer
    /// is empty, or `Err(TryRecvError::Disconnected)` if the producer has been
    /// dropped and the buffer is empty.
    pub fn try_recv(&mut self) -> Result<T, TryRecvError> {
        let head = self.cached_head;

        // Check if buffer is empty using cached tail
        if head == self.cached_tail {
            // Refresh tail from the producer's atomic
            self.cached_tail = self.ring.tail.load(Ordering::Acquire);
            if head == self.cached_tail {
                // Empty — check if producer is gone. The Acquire load pairs
                // with the Release store in SpscSender::drop, which runs
                // after the producer's last publish; re-check the tail so a
                // disconnect never outruns messages already sent (the CI-
                // caught race: 256 of 100k lost at teardown).
                if !self.announced {
                    self.announced = true;
                    self.ring.has_room();
                }
                if self.ring.producer_gone.load(Ordering::Acquire) {
                    self.cached_tail = self.ring.tail.load(Ordering::Acquire);
                    if head == self.cached_tail {
                        return Err(TryRecvError::Disconnected);
                    }
                    // Messages landed between the checks: fall through and
                    // read them; Disconnected is only ever "gone AND drained".
                } else {
                    return Err(TryRecvError::Empty);
                }
            }
        }

        // Read the message from the slot
        let idx = head & self.ring.mask;
        // Safety: we verified head != tail, so this slot was written by the
        // producer. Only we read from slots at head.
        let msg = unsafe { (*self.ring.buffer[idx].get()).assume_init_read() };

        // Publish: free the slot for the producer
        self.cached_head = head + 1;
        self.announced = false;
        self.ring.head.store(self.cached_head, Ordering::Release);

        Ok(msg)
    }

    /// Returns true if the producer has been dropped.
    #[must_use]
    pub fn is_disconnected(&self) -> bool {
        self.ring.producer_gone.load(Ordering::Acquire)
    }

    /// Returns the number of messages currently in the buffer.
    ///
    /// This is approximate — the producer may be writing concurrently.
    #[must_use]
    pub fn len(&self) -> usize {
        let tail = self.ring.tail.load(Ordering::Acquire);
        let head = self.cached_head;
        tail.wrapping_sub(head)
    }

    /// Returns true if the buffer is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl<T> Drop for SpscSender<T> {
    fn drop(&mut self) {
        // Release-publish the disconnect AFTER every tail store this thread
        // made, so a consumer that Acquire-observes it also observes the
        // final messages. The RingBuffer's Drop handles slot cleanup.
        self.ring.producer_gone.store(true, Ordering::Release);
    }
}

impl<T> Drop for SpscReceiver<T> {
    fn drop(&mut self) {
        // A sender waiting for room learns there will never be any. The
        // RingBuffer's Drop handles slot cleanup.
        self.ring.consumer_gone.store(true, Ordering::Release);
        self.ring.has_room();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deliver_messages_in_the_order_they_were_sent() {
        let (tx, mut rx) = spsc_channel::<u32>(4);
        tx.try_send(1).unwrap();
        tx.try_send(2).unwrap();
        tx.try_send(3).unwrap();

        assert_eq!(rx.try_recv().unwrap(), 1);
        assert_eq!(rx.try_recv().unwrap(), 2);
        assert_eq!(rx.try_recv().unwrap(), 3);
        assert_eq!(rx.try_recv(), Err(TryRecvError::Empty));
    }

    #[test]
    fn refuse_a_send_when_full_and_accept_again_after_a_receive() {
        let (tx, mut rx) = spsc_channel::<u32>(2);
        // Capacity rounds up to 2
        tx.try_send(10).unwrap();
        tx.try_send(20).unwrap();

        // Should be full
        assert!(matches!(tx.try_send(30), Err(TrySendError::Full(30))));

        // Drain one
        assert_eq!(rx.try_recv().unwrap(), 10);

        // Now we can send again
        tx.try_send(30).unwrap();
        assert_eq!(rx.try_recv().unwrap(), 20);
        assert_eq!(rx.try_recv().unwrap(), 30);
    }

    #[test]
    fn is_full_until_a_receive_or_the_receiver_leaves() {
        let (tx, mut rx) = spsc_channel::<u32>(2);
        tx.try_send(1).unwrap();
        assert!(!tx.is_full());
        tx.try_send(2).unwrap();
        assert!(tx.is_full());
        rx.try_recv().unwrap();
        assert!(!tx.is_full());
        tx.try_send(3).unwrap();
        drop(rx);
        assert!(!tx.is_full(), "nobody is left to make room");
        assert!(matches!(tx.try_send(4), Err(TrySendError::Disconnected(4))));
    }

    #[test]
    fn report_disconnected_on_receive_when_the_sender_is_dropped() {
        let (tx, mut rx) = spsc_channel::<u32>(4);
        drop(tx);
        assert_eq!(rx.try_recv(), Err(TryRecvError::Disconnected));
    }

    #[test]
    fn hand_the_message_back_when_the_receiver_is_dropped() {
        let (tx, rx) = spsc_channel::<u32>(4);
        drop(rx);
        assert!(matches!(tx.try_send(1), Err(TrySendError::Disconnected(1))));
    }

    #[test]
    fn deliver_buffered_messages_before_reporting_the_sender_dropped() {
        let (tx, mut rx) = spsc_channel::<u32>(4);
        tx.try_send(1).unwrap();
        tx.try_send(2).unwrap();
        drop(tx);

        // Should still drain buffered messages
        assert_eq!(rx.try_recv().unwrap(), 1);
        assert_eq!(rx.try_recv().unwrap(), 2);
        // Then disconnected
        assert_eq!(rx.try_recv(), Err(TryRecvError::Disconnected));
    }

    #[test]
    fn deliver_every_message_in_order_across_threads() {
        let (tx, mut rx) = spsc_channel::<u64>(1024);
        let count = 100_000u64;

        let producer = std::thread::spawn(move || {
            for i in 0..count {
                loop {
                    match tx.try_send(i) {
                        Ok(()) => break,
                        Err(TrySendError::Full(_)) => std::thread::yield_now(),
                        Err(TrySendError::Disconnected(_)) => panic!("disconnected"),
                    }
                }
            }
        });

        let consumer = std::thread::spawn(move || {
            let mut received = 0u64;
            let mut expected = 0u64;
            loop {
                match rx.try_recv() {
                    Ok(v) => {
                        assert_eq!(v, expected, "out of order");
                        expected += 1;
                        received += 1;
                        if received == count {
                            break;
                        }
                    }
                    Err(TryRecvError::Empty) => std::thread::yield_now(),
                    Err(TryRecvError::Disconnected) => break,
                }
            }
            received
        });

        producer.join().unwrap();
        let received = consumer.join().unwrap();
        assert_eq!(received, count);
    }

    #[test]
    fn hold_at_least_the_requested_capacity_when_it_is_not_a_power_of_two() {
        // Capacity 3 should round up to 4
        let (tx, mut rx) = spsc_channel::<u32>(3);
        tx.try_send(1).unwrap();
        tx.try_send(2).unwrap();
        tx.try_send(3).unwrap();
        tx.try_send(4).unwrap();
        assert!(matches!(tx.try_send(5), Err(TrySendError::Full(5))));

        assert_eq!(rx.try_recv().unwrap(), 1);
        assert_eq!(rx.try_recv().unwrap(), 2);
        assert_eq!(rx.try_recv().unwrap(), 3);
        assert_eq!(rx.try_recv().unwrap(), 4);
    }

    #[test]
    fn keep_delivering_after_the_buffer_wraps_many_times() {
        // Small buffer, many messages — tests index wrapping
        let (tx, mut rx) = spsc_channel::<u32>(2);
        for i in 0..1000 {
            tx.try_send(i).unwrap();
            assert_eq!(rx.try_recv().unwrap(), i);
        }
    }

    // Kills: replace is_disconnected -> bool with true (line 232)
    // Kills: replace is_disconnected -> bool with false (line 232)
    // Kills: replace == with != in SpscSender::is_disconnected (line 232)
    #[test]
    fn sender_is_disconnected_false_while_receiver_alive() {
        let (tx, _rx) = spsc_channel::<u32>(4);
        assert!(
            !tx.is_disconnected(),
            "Sender should NOT be disconnected while receiver lives"
        );
    }

    #[test]
    fn sender_is_disconnected_true_after_receiver_dropped() {
        let (tx, rx) = spsc_channel::<u32>(4);
        drop(rx);
        assert!(
            tx.is_disconnected(),
            "Sender should be disconnected after receiver drops"
        );
    }

    // Kills: replace is_disconnected -> bool with true (line 277)
    // Kills: replace is_disconnected -> bool with false (line 277)
    // Kills: replace == with != in SpscReceiver::is_disconnected (line 277)
    #[test]
    fn receiver_is_disconnected_false_while_sender_alive() {
        let (_tx, rx) = spsc_channel::<u32>(4);
        assert!(
            !rx.is_disconnected(),
            "Receiver should NOT be disconnected while sender lives"
        );
    }

    #[test]
    fn receiver_is_disconnected_true_after_sender_dropped() {
        let (tx, rx) = spsc_channel::<u32>(4);
        drop(tx);
        assert!(
            rx.is_disconnected(),
            "Receiver should be disconnected after sender drops"
        );
    }

    // Kills: replace len -> usize with 0 (line 285)
    // Kills: replace len -> usize with 1 (line 285)
    #[test]
    fn len_reflects_message_count() {
        let (tx, rx) = spsc_channel::<u32>(8);
        assert_eq!(rx.len(), 0, "Empty buffer has len 0");

        tx.try_send(1).unwrap();
        tx.try_send(2).unwrap();
        tx.try_send(3).unwrap();
        assert_eq!(rx.len(), 3, "Buffer with 3 messages has len 3");
        assert_ne!(rx.len(), 0);
        assert_ne!(rx.len(), 1);
    }

    // Kills: replace is_empty -> bool with true (line 293)
    // Kills: replace is_empty -> bool with false (line 293)
    // Kills: replace == with != in SpscReceiver::is_empty (line 293)
    #[test]
    fn is_empty_true_when_buffer_empty() {
        let (_tx, rx) = spsc_channel::<u32>(4);
        assert!(rx.is_empty(), "Freshly created buffer should be empty");
    }

    #[test]
    fn is_empty_false_when_buffer_has_messages() {
        let (tx, rx) = spsc_channel::<u32>(4);
        tx.try_send(42).unwrap();
        assert!(!rx.is_empty(), "Buffer with a message should not be empty");
    }

    #[test]
    fn drop_cleans_up_buffered_messages() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        static DROP_COUNT: AtomicUsize = AtomicUsize::new(0);

        #[derive(Debug)]
        struct Counted(
            #[expect(dead_code, reason = "sized payload; only its drop is observed")] u32,
        );
        impl Drop for Counted {
            fn drop(&mut self) {
                DROP_COUNT.fetch_add(1, Ordering::Relaxed);
            }
        }

        DROP_COUNT.store(0, Ordering::Relaxed);

        let (tx, rx) = spsc_channel::<Counted>(4);
        tx.try_send(Counted(1)).unwrap();
        tx.try_send(Counted(2)).unwrap();
        tx.try_send(Counted(3)).unwrap();

        // Drop both ends without consuming
        drop(tx);
        drop(rx);

        assert_eq!(DROP_COUNT.load(Ordering::Relaxed), 3);
    }

    // Kills: replace & with | / ^ in RingBuffer::drop (line 115).
    //
    // `head`/`tail` are raw monotonically-growing counters, not values already
    // wrapped into [0, cap). `idx = i & mask` is what confines them to a valid
    // slot. With `head`/`tail` still small (as in `drop_cleans_up_buffered_messages`
    // above), `i | mask` happens to collapse to `mask` and `i ^ mask` stays in
    // bounds too, so a dropped-item *count* can't distinguish the operators.
    // Advancing head/tail past `cap` first means the raw counters carry bits
    // above the mask, so a wrong operator produces an out-of-bounds index and
    // panics instead of just miscounting.
    #[test]
    fn drop_cleans_up_buffered_messages_after_wraparound() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        static DROP_COUNT: AtomicUsize = AtomicUsize::new(0);

        #[derive(Debug)]
        struct Counted;
        impl Drop for Counted {
            fn drop(&mut self) {
                DROP_COUNT.fetch_add(1, Ordering::Relaxed);
            }
        }

        DROP_COUNT.store(0, Ordering::Relaxed);

        let (tx, mut rx) = spsc_channel::<Counted>(2);
        // Push head and tail well past `cap` (2) so their bit patterns exceed
        // the mask.
        for _ in 0..10 {
            tx.try_send(Counted).unwrap();
            rx.try_recv().unwrap();
        }
        // Leave 2 messages buffered at drop time.
        tx.try_send(Counted).unwrap();
        tx.try_send(Counted).unwrap();

        drop(tx);
        drop(rx);

        assert_eq!(DROP_COUNT.load(Ordering::Relaxed), 12);
    }

    #[test]
    fn ring_buffer_fields_are_cache_line_isolated() {
        let ring = Arc::new(RingBuffer::<u64>::new(4));
        let base = Arc::as_ptr(&ring) as usize;
        let head_addr = std::ptr::from_ref(&*ring.head) as usize;
        let tail_addr = std::ptr::from_ref(&*ring.tail) as usize;

        assert_eq!(base % CACHE_LINE, 0);
        assert_eq!(head_addr % CACHE_LINE, 0);
        assert_eq!(tail_addr % CACHE_LINE, 0);
        assert_eq!(head_addr - base, CACHE_LINE);
        assert_eq!(tail_addr - head_addr, CACHE_LINE);
    }
}
