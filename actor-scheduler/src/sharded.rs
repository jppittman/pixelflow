//! One inbox fed by many producers, each through a ring of its own.
//!
//! A producer that fills its ring holds up nobody but itself. The messages are taken round-robin,
//! so it cannot starve the others either. Every producer registers before
//! [`build`](InboxBuilder::build).

use crate::mealy::Inbox;
use crate::spsc::{self, SpscReceiver, SpscSender, TryRecvError};

/// Builder for a sharded inbox. Add producers, then seal with `build()`.
pub struct InboxBuilder<T> {
    receivers: Vec<SpscReceiver<T>>,
    capacity: usize,
}

impl<T> InboxBuilder<T> {
    /// Create a new builder. Each producer's SPSC channel will have
    /// at least `capacity` slots (rounded up to next power of 2).
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        Self {
            receivers: Vec::new(),
            capacity,
        }
    }

    /// Register a new producer. Returns the sender end of a dedicated SPSC channel.
    ///
    /// Call this once per producer during initialization, before `build()`.
    pub fn add_producer(&mut self) -> SpscSender<T> {
        let (tx, rx) = spsc::spsc_channel(self.capacity);
        self.receivers.push(rx);
        tx
    }

    /// Seal the registry and return the sharded inbox.
    ///
    /// No more producers can be added after this call.
    /// Panics if no producers were registered.
    #[must_use]
    pub fn build(self) -> ShardedInbox<T> {
        assert!(
            !self.receivers.is_empty(),
            "ShardedInbox requires at least one producer"
        );
        ShardedInbox {
            shards: self.receivers,
            round_robin: 0,
        }
    }
}

/// The receiving end of every producer's ring.
pub struct ShardedInbox<T> {
    shards: Vec<SpscReceiver<T>>,
    /// Where the next search starts, so that no shard always goes first.
    round_robin: usize,
}

impl<T> Inbox for ShardedInbox<T> {
    type Item = T;

    /// Disconnected only once every shard is.
    fn take(&mut self) -> Result<T, TryRecvError> {
        let n = self.shards.len();
        let mut nothing = TryRecvError::Disconnected;
        for i in 0..n {
            let idx = (self.round_robin + i) % n;
            match self.shards[idx].try_recv() {
                Ok(msg) => {
                    self.round_robin = (idx + 1) % n;
                    return Ok(msg);
                }
                Err(TryRecvError::Empty) => nothing = TryRecvError::Empty,
                Err(TryRecvError::Disconnected) => {}
            }
        }
        self.round_robin = (self.round_robin + 1) % n;
        Err(nothing)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[should_panic(expected = "at least one producer")]
    fn build_panics_when_no_producer_was_added() {
        let builder = InboxBuilder::<u32>::new(16);
        let _inbox = builder.build();
    }

    // Kills: replace % with /, and replace + with *, in the search index
    // `(self.round_robin + i) % n`. Both mutants collapse the search to always recheck
    // index 0, so a call that should skip an empty leading shard and find a later one
    // instead reports Empty.
    #[test]
    fn take_skips_empty_shards_via_wrapping_search() {
        let mut builder = InboxBuilder::<u32>::new(8);
        let _tx0 = builder.add_producer();
        let tx1 = builder.add_producer();
        let tx2 = builder.add_producer();
        let mut inbox = builder.build();

        // Shard 0 (round_robin's starting point) is empty; shards 1 and 2 have data.
        tx1.try_send(20).unwrap();
        tx2.try_send(30).unwrap();

        assert_eq!(
            inbox.take(),
            Ok(20),
            "search must wrap past the empty shard 0"
        );
    }

    // Kills: replace % with /, replace + with *, on the post-hit rotation
    // (`self.round_robin = (idx + 1) % n`), and the equivalent pair on the post-miss
    // rotation (`self.round_robin = (self.round_robin + 1) % n`). Exercises a full lap
    // across 3 shards, a refill with one shard left empty (proving the search wraps from
    // the rotated start rather than always from 0), and a total-miss round-trip (proving
    // rotation still advances when nothing was found).
    #[test]
    fn take_round_robins_across_shards_and_wraps() {
        let mut builder = InboxBuilder::<u32>::new(8);
        let tx0 = builder.add_producer();
        let tx1 = builder.add_producer();
        let tx2 = builder.add_producer();
        let mut inbox = builder.build();

        tx0.try_send(10).unwrap();
        tx1.try_send(20).unwrap();
        tx2.try_send(30).unwrap();

        // One full lap must visit every shard exactly once — in whichever order
        // round_robin happens to start (the public contract promises fairness and
        // rotation, not that shard 0 answers first).
        let lap = [
            inbox.take().unwrap(),
            inbox.take().unwrap(),
            inbox.take().unwrap(),
        ];
        let mut sorted_lap = lap;
        sorted_lap.sort_unstable();
        assert_eq!(
            sorted_lap,
            [10, 20, 30],
            "one full lap must deliver every shard's message exactly once"
        );

        // Kills the post-hit rotation's `(idx + 1) % n` -> `(idx + 1) / n`: refilling only
        // some shards lets the search's own wraparound (which tries every index regardless
        // of where round_robin starts) mask an error in round_robin's exact value — with a
        // single live shard left, `take()` finds it either way. Refilling *every* shard means
        // the very first index the search tries is guaranteed to hit immediately, so which
        // value comes back first directly reveals round_robin's post-hit value. The shard
        // that answered *last* in the lap above (identified by `lap[2]`'s producer tag, not
        // an assumed absolute index) determines the correct next shard under `%`; `/`
        // predicts a different one for every possible last-shard value.
        let idx_of = |v: u32| (v / 10 - 1) as usize;
        let producers = [&tx0, &tx1, &tx2];
        let refills = [11u32, 21, 31];
        for (i, p) in producers.iter().enumerate() {
            p.try_send(refills[i]).unwrap();
        }
        let expected_next = refills[(idx_of(lap[2]) + 1) % 3];
        assert_eq!(
            inbox.take(),
            Ok(expected_next),
            "rotation must continue from the shard after the one that answered last, \
             not from an arithmetically wrong index"
        );

        let mut rest = [inbox.take().unwrap(), inbox.take().unwrap()];
        rest.sort_unstable();
        let mut expected_rest: Vec<u32> = refills
            .iter()
            .copied()
            .filter(|&v| v != expected_next)
            .collect();
        expected_rest.sort_unstable();
        assert_eq!(
            rest,
            expected_rest.as_slice(),
            "the remaining two shards, in either order"
        );
    }

    // Kills: replace + with * on the post-miss rotation line, isolated from any lane search
    // mutation by using a total miss (every shard empty) as the rotation trigger, then
    // proving which shard answers first afterward.
    #[test]
    fn take_rotates_the_start_index_even_on_a_total_miss() {
        let mut builder = InboxBuilder::<u32>::new(8);
        let tx0 = builder.add_producer();
        let tx1 = builder.add_producer();
        let mut inbox = builder.build();

        assert_eq!(
            inbox.take(),
            Err(TryRecvError::Empty),
            "both shards start empty"
        );

        tx0.try_send(100).unwrap();
        tx1.try_send(200).unwrap();
        assert_eq!(
            inbox.take(),
            Ok(200),
            "the miss still rotated the start index past shard 0"
        );
    }
}
