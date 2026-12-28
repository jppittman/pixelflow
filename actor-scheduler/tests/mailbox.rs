//! A node is one actor's whole mailbox, state included, so any thread may run its next message.

use actor_scheduler::mealy::{Flush, Wiring};
use actor_scheduler::mealy::{Lanes, NoLane, Node, Step, send_port};
use actor_scheduler::spsc::spsc_channel;
use actor_scheduler::{Handler, HandlerError, SchedulerParams, Stateful};
use std::sync::mpsc;
use std::thread::{self, ThreadId};

/// Not `Clone`: there is one tally, and whoever runs the next message has it.
struct Tally(u64);

/// What one message found: the tally after it, and the thread it ran on.
type Seen = (u64, ThreadId);

/// Order-sensitive, so a message run early or twice changes every tally after it.
struct Fold;
impl Handler<(Tally, u64), (Tally, !), (Tally, !)> for Fold {
    type Out = (Tally, Option<Seen>);
    fn handle_data(&self, (Tally(sum), msg): (Tally, u64)) -> Result<Self::Out, HandlerError> {
        let sum = sum * 3 + msg;
        Ok((Tally(sum), Some((sum, thread::current().id()))))
    }
    fn handle_control(&self, (_, msg): (Tally, !)) -> Result<Self::Out, HandlerError> {
        msg
    }
    fn handle_management(&self, (_, msg): (Tally, !)) -> Result<Self::Out, HandlerError> {
        msg
    }
}

struct Report(mpsc::Sender<Seen>);
impl Wiring for Report {
    type Out = Option<Seen>;
    fn flush(&mut self, out: &mut Self::Out) -> Flush {
        send_port(out, &self.0)
    }
}

#[test]
fn a_mailbox_passed_between_threads_keeps_its_state_and_order() {
    const MESSAGES: u64 = 20;
    let (tx, data) = spsc_channel(64);
    let (seen_tx, seen) = mpsc::channel();
    let node = Node::new(
        Stateful::new(Fold, Tally(0)),
        Lanes {
            control: NoLane::new(),
            management: NoLane::new(),
            data,
        }
        .by_priority(SchedulerParams::DEFAULT),
        Report(seen_tx),
    );
    for msg in 0..MESSAGES {
        tx.try_send(msg).expect("the lane has room");
    }
    drop(tx);

    // Each thread runs one message, then gives the mailbox to the other.
    let (to_left, left) = mpsc::channel();
    let (to_right, right) = mpsc::channel();
    assert!(to_left.send(node).is_ok(), "left is listening");
    thread::scope(|threads| {
        for (mine, other) in [(left, to_right), (right, to_left)] {
            threads.spawn(move || {
                for mut node in mine {
                    if node.poll() != Step::Ran {
                        return;
                    }
                    // The other thread stops first only by finding the lane finished, which
                    // it can do only while it has the mailbox.
                    assert!(other.send(node).is_ok(), "the other thread is waiting");
                }
            });
        }
    });

    let seen: Vec<Seen> = seen.iter().collect();
    let mut sum = 0;
    let expected: Vec<u64> = (0..MESSAGES)
        .map(|msg| {
            sum = sum * 3 + msg;
            sum
        })
        .collect();
    assert_eq!(seen.iter().map(|s| s.0).collect::<Vec<_>>(), expected);
    for pair in seen.windows(2) {
        assert_ne!(pair[0].1, pair[1].1, "consecutive messages changed thread");
    }
}
