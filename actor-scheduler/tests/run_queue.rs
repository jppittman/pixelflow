//! Mailboxes on a shared queue: who runs, in what order, and what wakes them.

use actor_scheduler::mealy::{
    Flush, Inbox, Lane, Lanes, Node, PortTarget, Transducer, Wiring, send_port,
};
use actor_scheduler::spsc::{SpscReceiver, TryRecvError, spsc_channel};
use actor_scheduler::{
    ActorHandle, GreenSender, Handler, HandlerError, MailboxBuilder, Message, RunQueue,
    SchedulerParams, Stateful, TrySendError, WorkerSpawner, green_channel,
};
use std::sync::{Arc, Mutex, mpsc};
use std::thread;
use std::time::{Duration, Instant};

const SOON: Duration = Duration::from_secs(10);

/// Folds `(sum, message)` in an order-sensitive way and emits every sum.
struct Fold;

/// Not `Clone`: there is one, and whichever worker has the mailbox has it.
struct Sum(u64);

impl Handler<(Sum, u64), (Sum, !), (Sum, !)> for Fold {
    type Out = (Sum, Option<u64>);
    fn handle_data(&self, (Sum(sum), msg): (Sum, u64)) -> Result<Self::Out, HandlerError> {
        let sum = fold(sum, msg);
        Ok((Sum(sum), Some(sum)))
    }
    fn handle_control(&self, (_, msg): (Sum, !)) -> Result<Self::Out, HandlerError> {
        msg
    }
    fn handle_management(&self, (_, msg): (Sum, !)) -> Result<Self::Out, HandlerError> {
        msg
    }
}

fn fold(sum: u64, msg: u64) -> u64 {
    sum.wrapping_mul(31).wrapping_add(msg)
}

struct To<T>(T);
impl<T: PortTarget<u64>> Wiring for To<T> {
    type Out = Option<u64>;
    fn flush(&mut self, out: &mut Self::Out) -> Flush {
        send_port(out, &self.0)
    }
}

/// Feed a mailbox from a thread, which may wait for room.
fn feed<T>(tx: &GreenSender<T>, mut msg: T) {
    while let Err(refused) = tx.try_deliver(msg) {
        msg = match refused {
            TrySendError::Full(msg) => msg,
            TrySendError::Disconnected(_) => panic!("the mailbox is gone"),
        };
        thread::yield_now();
    }
}

/// Start a `Fold` on `queue` that sends its sums to `target`.
fn folding<T>(queue: &RunQueue, capacity: usize, target: T) -> GreenSender<u64>
where
    T: PortTarget<u64> + Send + 'static,
{
    let place = queue.place();
    let (tx, data) = green_channel(capacity, place.waker());
    place
        .start(Node::new(
            Stateful::new(Fold, Sum(0)),
            Lanes {
                control: spsc_channel(1).1,
                management: spsc_channel(1).1,
                data,
            }
            .by_priority(SchedulerParams::DEFAULT),
            To(target),
        ))
        .keep();
    tx
}

fn sums(messages: u64) -> Vec<u64> {
    (0..messages)
        .scan(0, |sum, msg| {
            *sum = fold(*sum, msg);
            Some(*sum)
        })
        .collect()
}

/// Four workers fight over eight mailboxes, and each mailbox still sees one ordered history.
#[test]
fn messages_stay_in_order_whichever_worker_runs_them() {
    const MESSAGES: u64 = 5_000;
    thread::scope(|threads| {
        let queue = RunQueue::new(4, threads);
        let feeds: Vec<_> = (0..8)
            .map(|_| {
                let (seen_tx, seen) = mpsc::channel();
                (folding(&queue, 16, seen_tx), seen)
            })
            .collect();
        let histories: Vec<_> = feeds
            .into_iter()
            .map(|(tx, seen)| {
                threads.spawn(move || {
                    for msg in 0..MESSAGES {
                        feed(&tx, msg);
                    }
                    // Ends when the mailbox halts and drops its end, which it does only
                    // because dropping its last sender wakes it.
                    drop(tx);
                    seen.iter().collect::<Vec<_>>()
                })
            })
            .collect();
        for history in histories {
            assert_eq!(history.join().expect("a feeder panicked"), sums(MESSAGES));
        }
    });
}

/// A sender that filled its target takes no worker while it waits, and comes back when there is
/// room. Nothing else rings: the only event after the drain is the drain.
#[test]
fn a_full_target_wakes_its_sender_when_it_drains() {
    const MESSAGES: u64 = 2_000;
    thread::scope(|threads| {
        let queue = RunQueue::new(1, threads);
        let (out_tx, mut out) = spsc_channel(2);
        let tx = folding(&queue, MESSAGES as usize, out_tx);
        for msg in 0..MESSAGES {
            feed(&tx, msg);
        }
        assert_eq!(receive(&mut out, MESSAGES), sums(MESSAGES));
    });
}

/// The same, with both ends on one worker: if the blocked sender held it, nothing would drain.
#[test]
fn a_blocked_sender_gives_its_worker_to_its_receiver() {
    const MESSAGES: u64 = 2_000;
    thread::scope(|threads| {
        let queue = RunQueue::new(1, threads);
        let (seen_tx, seen) = mpsc::channel();
        let second = folding(&queue, 2, seen_tx);
        let first = folding(&queue, 2, second);
        for msg in 0..MESSAGES {
            feed(&first, msg);
        }
        let expected = sums(MESSAGES).into_iter().scan(0, |sum, msg| {
            *sum = fold(*sum, msg);
            Some(*sum)
        });
        for want in expected {
            assert_eq!(seen.recv_timeout(SOON), Ok(want));
        }
    });
}

/// A mailbox with a thousand messages waiting gets at most one more turn before a newcomer, not
/// a thousand.
#[test]
fn a_deep_mailbox_does_not_hold_up_a_shallow_one() {
    /// Says its name once per message, when the test lets it.
    struct Named {
        name: &'static str,
        go: Arc<Mutex<mpsc::Receiver<()>>>,
    }
    impl Transducer for Named {
        type Input = ();
        type Output = Option<&'static str>;
        fn step(&mut self, (): ()) -> Result<Self::Output, HandlerError> {
            // Fails once the test is done, which lets the worker run free.
            let _go = self.go.lock().expect("one worker").recv();
            Ok(Some(self.name))
        }
    }
    struct Say(mpsc::Sender<&'static str>);
    impl Wiring for Say {
        type Out = Option<&'static str>;
        fn flush(&mut self, out: &mut Self::Out) -> Flush {
            send_port(out, &self.0)
        }
    }

    // Outlives the worker, which may still have a word to say when the queue closes.
    let (said_tx, said) = mpsc::channel();
    let (go_tx, go) = mpsc::channel();
    let go = Arc::new(Mutex::new(go));
    thread::scope(|threads| {
        let queue = RunQueue::new(1, threads);
        let start = |name, messages| {
            let place = queue.place();
            let (tx, data) = green_channel(1_000, place.waker());
            for _ in 0..messages {
                feed(&tx, ());
            }
            let go = Arc::clone(&go);
            place
                .start(Node::new(Named { name, go }, data, Say(said_tx.clone())))
                .keep();
            tx
        };
        let turn = || {
            go_tx.send(()).expect("the worker is listening");
            said.recv_timeout(SOON)
        };
        let _deep = start("deep", 1_000);
        assert_eq!(turn(), Ok("deep"));
        // The worker is in, or about to take, the second message. The newcomer is next either way.
        let _shallow = start("shallow", 1);
        let next = [turn(), turn()];
        assert!(next.contains(&Ok("shallow")), "{next:?}");
        drop(queue);
        drop(go_tx);
    });
}

/// Dropping the queue drops what its mailboxes own, even while someone can still send to them.
/// The runtime's shutdown is made of this: the renderer stops when its last sender goes.
#[test]
fn closing_the_queue_drops_its_mailboxes() {
    thread::scope(|threads| {
        let queue = RunQueue::new(2, threads);
        let (seen_tx, seen) = mpsc::channel();
        let tx = folding(&queue, 4, seen_tx);
        feed(&tx, 7);
        assert_eq!(seen.recv_timeout(SOON), Ok(7));
        drop(queue);
        assert_eq!(
            seen.recv_timeout(SOON),
            Err(mpsc::RecvTimeoutError::Disconnected)
        );
        assert!(tx.try_deliver(8).is_err(), "nobody is left to receive");
    });
}

/// A mailbox that always has another message still gives its worker back, to an eviction and to
/// a closing queue alike.
#[test]
fn a_mailbox_that_never_empties_can_still_be_ended() {
    struct Endless;
    impl Inbox for Endless {
        type Item = ();
        fn take(&mut self) -> Result<(), TryRecvError> {
            Ok(())
        }
    }
    /// Says when it has run, and when it is dropped by closing the channel.
    struct Busy(mpsc::Sender<()>);
    impl Transducer for Busy {
        type Input = ();
        type Output = Option<u64>;
        fn step(&mut self, (): ()) -> Result<Self::Output, HandlerError> {
            self.0.send(()).expect("the test is listening");
            Ok(None)
        }
    }
    /// Not scoped: a worker that never comes back must fail this test and not hang it.
    struct Detached;
    impl WorkerSpawner for Detached {
        fn spawn(&self, worker: impl FnOnce() + Send + 'static) {
            thread::spawn(worker);
        }
    }

    for end in ["evict", "close"] {
        let queue = RunQueue::new(1, Detached);
        let (ran_tx, ran) = mpsc::channel();
        let (sums_tx, _sums) = mpsc::channel();
        let seat = queue
            .place()
            .start(Node::new(Busy(ran_tx), Endless, To(sums_tx)));
        ran.recv_timeout(SOON).expect("the mailbox runs");
        let (_queue, _seat) = match end {
            "evict" => {
                drop(seat);
                (Some(queue), None)
            }
            _ => {
                drop(queue);
                (None, Some(seat))
            }
        };
        let deadline = Instant::now() + SOON;
        while ran.recv().is_ok() {
            assert!(Instant::now() < deadline, "{end}: still running");
        }
    }
}

/// A place reserved before the queue closed may be taken after it. The actor never runs.
#[test]
fn a_place_taken_after_closing_is_empty() {
    thread::scope(|threads| {
        let queue = RunQueue::new(1, threads);
        let place = queue.place();
        let (seen_tx, seen) = mpsc::channel();
        let (_tx, data) = green_channel(4, place.waker());
        drop(queue);
        place
            .start(Node::new(
                Stateful::new(Fold, Sum(0)),
                Lanes {
                    control: spsc_channel(1).1,
                    management: spsc_channel(1).1,
                    data,
                }
                .by_priority(SchedulerParams::DEFAULT),
                To(seen_tx),
            ))
            .keep();
        assert_eq!(seen.try_recv(), Err(mpsc::TryRecvError::Disconnected));
    });
}

/// Dropping the seat drops the actor and its wiring, although a sender is still there.
#[test]
fn a_mailbox_leaves_with_its_seat() {
    let place = RunQueue::shared().place();
    let (seen_tx, seen) = mpsc::channel();
    let mut builder = MailboxBuilder::new(place, 4, SchedulerParams::DEFAULT);
    let tx: ActorHandle<u64, !, !> = builder.add_producer();
    let seat = builder.start(Stateful::new(Fold, Sum(0)), To(seen_tx));
    tx.send(Message::Data(3)).expect("seated");
    assert_eq!(seen.recv_timeout(SOON), Ok(fold(0, 3)));
    drop(seat);
    assert_eq!(
        seen.recv_timeout(SOON),
        Err(mpsc::RecvTimeoutError::Disconnected)
    );
    assert!(tx.send(Message::Data(4)).is_err(), "nobody is there");
}

/// `Message::Shutdown` evicts, even when it comes before the actor does.
#[test]
fn a_shutdown_sent_early_still_evicts() {
    let place = RunQueue::shared().place();
    let (seen_tx, seen) = mpsc::channel();
    let mut builder = MailboxBuilder::new(place, 4, SchedulerParams::DEFAULT);
    let tx: ActorHandle<u64, !, !> = builder.add_producer();
    tx.send(Message::Shutdown).expect("a latch");
    builder
        .start(Stateful::new(Fold, Sum(0)), To(seen_tx))
        .keep();
    assert_eq!(
        seen.recv_timeout(SOON),
        Err(mpsc::RecvTimeoutError::Disconnected)
    );
}

/// The mailbox finishes once its last producer is gone, and not before.
#[test]
fn every_producer_of_a_mailbox_is_heard() {
    let place = RunQueue::shared().place();
    let (seen_tx, seen) = mpsc::channel();
    let mut builder = MailboxBuilder::new(place, 4, SchedulerParams::DEFAULT);
    let producers: [ActorHandle<u64, !, !>; 3] = std::array::from_fn(|_| builder.add_producer());
    builder
        .start(Stateful::new(Fold, Sum(0)), To(seen_tx))
        .keep();
    for tx in producers {
        tx.send(Message::Data(1)).expect("seated");
    }
    assert_eq!(seen.iter().count(), 3);
}

/// Panics on its only message, and again when it is dropped.
struct Doomed;

impl Transducer for Doomed {
    type Input = Lane<!, !, u64>;
    type Output = Option<u64>;
    fn step(&mut self, _: Self::Input) -> Result<Self::Output, HandlerError> {
        panic!("this actor always fails");
    }
}

impl Drop for Doomed {
    fn drop(&mut self) {
        panic!("and does not go quietly");
    }
}

/// An actor that panics takes its own mailbox with it and nobody else's, even on one worker.
/// Closing the queue still drops the rest.
#[test]
fn a_panicking_actor_leaves_alone() {
    thread::scope(|threads| {
        let queue = RunQueue::new(1, threads);
        let (doomed_tx, doomed_out) = mpsc::channel();
        let mut builder = MailboxBuilder::new(queue.place(), 4, SchedulerParams::DEFAULT);
        let doomed: ActorHandle<u64, !, !> = builder.add_producer();
        builder.start(Doomed, To(doomed_tx)).keep();
        let (seen_tx, seen) = mpsc::channel();
        let healthy = folding(&queue, 4, seen_tx);

        doomed.send(Message::Data(0)).expect("seated");
        assert_eq!(
            doomed_out.recv_timeout(SOON),
            Err(mpsc::RecvTimeoutError::Disconnected),
            "the failed mailbox is dropped"
        );
        feed(&healthy, 5);
        assert_eq!(seen.recv_timeout(SOON), Ok(fold(0, 5)));

        drop(queue);
        assert_eq!(
            seen.recv_timeout(SOON),
            Err(mpsc::RecvTimeoutError::Disconnected),
            "the last worker drops the healthy one"
        );
    });
}

/// A mailbox that panics while the last worker drops it does not save the ones after it.
#[test]
fn closing_drops_every_mailbox_past_a_panicking_one() {
    thread::scope(|threads| {
        let queue = RunQueue::new(1, threads);
        let mut builder = MailboxBuilder::new(queue.place(), 4, SchedulerParams::DEFAULT);
        let _doomed: ActorHandle<u64, !, !> = builder.add_producer();
        let (doomed_tx, _doomed_out) = mpsc::channel();
        builder.start(Doomed, To(doomed_tx)).keep();
        let (seen_tx, seen) = mpsc::channel();
        let _healthy = folding(&queue, 4, seen_tx);
        drop(queue);
        assert_eq!(
            seen.recv_timeout(SOON),
            Err(mpsc::RecvTimeoutError::Disconnected)
        );
    });
}

fn receive(rx: &mut SpscReceiver<u64>, count: u64) -> Vec<u64> {
    let deadline = std::time::Instant::now() + SOON;
    let mut got = Vec::new();
    while (got.len() as u64) < count {
        match rx.try_recv() {
            Ok(sum) => got.push(sum),
            Err(_) => {
                assert!(
                    std::time::Instant::now() < deadline,
                    "the sender never came back: {} of {count}",
                    got.len()
                );
                thread::yield_now();
            }
        }
    }
    got
}
