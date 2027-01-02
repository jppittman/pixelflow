//! A handler on a three-lane mailbox against a bare transducer on one ring.
//!
//! Two comparisons, both moving the same messages through the same logic:
//!
//! 1. **dispatch** — one actor, single thread, drained to completion. Isolates the cost of a
//!    step: return-a-port-struct + scheduler-side flush, against handler-calls-send behind a
//!    mailbox's three lanes.
//! 2. **pipeline** — three actors chained. With a worker thread per actor, every message pays
//!    a cross-thread ring hop and a wake. With all three polled on one thread in topological
//!    order, a message walks the whole pipeline in one sweep with no wake and no cross-core
//!    traffic.
//!
//! The second is the honest measure of the design: the dispatch delta is small either way,
//! but the thread-hop that disappears is not.

use actor_scheduler::mealy::{Flush, Node, Step, Transducer, Wiring, all, send_port};
use actor_scheduler::spsc::{SpscSender, spsc_channel};
use actor_scheduler::{
    ActorHandle, Bell, Handler, HandlerError, MailboxBuilder, Message, RunQueue, SchedulerParams,
    Stateful,
};
use criterion::{BenchmarkId, Criterion, black_box, criterion_group, criterion_main};
use std::sync::{Arc, mpsc};

const MESSAGES: [usize; 3] = [1_000, 10_000, 100_000];

/// Ring capacity large enough that nothing backs up: both paths measure work, not parking.
fn capacity(messages: usize) -> usize {
    (messages * 2).next_power_of_two()
}

// ────────────────────────────────────────────────────────────────────────────
// Shared payloads
// ────────────────────────────────────────────────────────────────────────────

/// Deliberately not `Copy`: a real payload moves, and a `Copy` payload would let the
/// optimiser elide work that a real one cannot.
#[derive(Debug)]
struct Render(#[expect(dead_code, reason = "the payload is moved, never read")] u8);
#[derive(Debug)]
struct Echo(#[expect(dead_code, reason = "the payload is moved, never read")] u8);

// ────────────────────────────────────────────────────────────────────────────
// 1. Dispatch: one actor, one thread
// ────────────────────────────────────────────────────────────────────────────

/// How many messages an actor has handled. Not `Copy`: it is the actor's one state.
struct Seen(u64);

/// Handler path: the handler holds the senders and calls them itself.
struct SendingActor {
    engine: SpscSender<Render>,
    write: SpscSender<Echo>,
}

impl Handler<(Seen, u8), (Seen, ()), (Seen, ())> for SendingActor {
    type Out = (Seen, ());
    fn handle_data(&self, (Seen(seen), byte): (Seen, u8)) -> Result<Self::Out, HandlerError> {
        // Rings are sized so neither can fill; a failure would invalidate the measurement.
        self.engine
            .try_send(Render(byte))
            .expect("engine ring sized for the run");
        self.write
            .try_send(Echo(byte))
            .expect("write ring sized for the run");
        Ok((Seen(seen + 1), ()))
    }
    fn handle_control(&self, (seen, ()): (Seen, ())) -> Result<Self::Out, HandlerError> {
        Ok((seen, ()))
    }
    fn handle_management(&self, (seen, ()): (Seen, ())) -> Result<Self::Out, HandlerError> {
        Ok((seen, ()))
    }
}

/// The wiring of an actor that returns nothing to deliver.
struct Nowhere;

impl Wiring for Nowhere {
    type Out = ();
    fn flush(&mut self, (): &mut ()) -> Flush {
        Flush::Done
    }
}

/// A mailbox whose data lane may run `messages` in a row before the other lanes are looked at.
fn data_in_one_burst(messages: usize) -> SchedulerParams {
    SchedulerParams {
        data_burst: messages.max(1),
        ..SchedulerParams::DEFAULT
    }
}

/// Transducer path: the step returns the ports; the scheduler sends them.
struct SteppingActor {
    seen: u64,
}

#[derive(Default)]
struct AppOut {
    engine: Option<Render>,
    write: Option<Echo>,
}

struct AppWiring {
    engine: SpscSender<Render>,
    write: SpscSender<Echo>,
}

impl Wiring for AppWiring {
    type Out = AppOut;
    fn flush(&mut self, out: &mut AppOut) -> Flush {
        all([
            send_port(&mut out.engine, &self.engine),
            send_port(&mut out.write, &self.write),
        ])
    }
}

impl Transducer for SteppingActor {
    type Input = u8;
    type Output = AppOut;
    fn step(&mut self, byte: u8) -> Result<AppOut, HandlerError> {
        self.seen += 1;
        Ok(AppOut {
            engine: Some(Render(byte)),
            write: Some(Echo(byte)),
        })
    }
}

fn bench_dispatch(c: &mut Criterion) {
    let mut group = c.benchmark_group("dispatch");

    for count in MESSAGES {
        group.throughput(criterion::Throughput::Elements(count as u64));
        let cap = capacity(count);

        group.bench_with_input(BenchmarkId::new("actor_sends", count), &count, |b, &n| {
            b.iter(|| {
                let (tx_engine, mut rx_engine) = spsc_channel::<Render>(cap);
                let (tx_write, mut rx_write) = spsc_channel::<Echo>(cap);
                // Hosted, so the benchmark thread is the one that runs the mailbox.
                let bell = Arc::new(Bell::new(None));
                let mut mailbox = MailboxBuilder::<u8, (), (), ()>::hosted(
                    Arc::clone(&bell),
                    cap,
                    data_in_one_burst(n),
                );
                let handle = mailbox.add_producer();
                let mut node = Node::new(
                    Stateful::new(
                        SendingActor {
                            engine: tx_engine,
                            write: tx_write,
                        },
                        Seen(0),
                    ),
                    mailbox.mail(),
                    Nowhere,
                );

                for i in 0..n {
                    handle.send(Message::Data(i as u8)).unwrap();
                }
                assert!(bell.answer(), "nobody sent a shutdown");
                while node.actor().state().0 < n as u64 {
                    if node.poll() != Step::Ran {
                        break;
                    }
                }

                // A loop that left early would time a shorter run under the same name.
                assert_eq!(node.actor().state().0, n as u64, "every message is handled");

                while rx_engine.try_recv().is_ok() {}
                while rx_write.try_recv().is_ok() {}
                black_box(node.actor().state().0)
            });
        });

        group.bench_with_input(
            BenchmarkId::new("transducer_returns", count),
            &count,
            |b, &n| {
                b.iter(|| {
                    let (tx_engine, mut rx_engine) = spsc_channel::<Render>(cap);
                    let (tx_write, mut rx_write) = spsc_channel::<Echo>(cap);
                    let (tx_in, rx_in) = spsc_channel::<u8>(cap);
                    let mut node = Node::new(
                        SteppingActor { seen: 0 },
                        rx_in,
                        AppWiring {
                            engine: tx_engine,
                            write: tx_write,
                        },
                    );

                    for i in 0..n {
                        tx_in.try_send(i as u8).unwrap();
                    }
                    while node.poll() == Step::Ran {}

                    while rx_engine.try_recv().is_ok() {}
                    while rx_write.try_recv().is_ok() {}
                    black_box(node.actor().seen)
                });
            },
        );
    }

    group.finish();
}

// ────────────────────────────────────────────────────────────────────────────
// 2. Pipeline: three actors chained
// ────────────────────────────────────────────────────────────────────────────

/// A stage's count, which it reports as it leaves: a stage is dropped by its worker once
/// everything upstream of it is gone, and the benchmark waits for that.
struct Tally {
    seen: u64,
    left: mpsc::Sender<u64>,
}

impl Drop for Tally {
    fn drop(&mut self) {
        self.left
            .send(self.seen)
            .expect("the benchmark waits for every stage");
    }
}

type Stage = ActorHandle<u8, (), ()>;
type Forwarded = Option<Message<u8, (), ()>>;

/// Mailbox path: a stage that returns a message for the next, run by a worker of its own.
struct ForwardActor;

impl Handler<(Tally, u8), (Tally, ()), (Tally, ())> for ForwardActor {
    type Out = (Tally, Forwarded);
    fn handle_data(&self, (mut tally, byte): (Tally, u8)) -> Result<Self::Out, HandlerError> {
        tally.seen += 1;
        Ok((tally, Some(Message::Data(byte.wrapping_add(1)))))
    }
    fn handle_control(&self, (tally, ()): (Tally, ())) -> Result<Self::Out, HandlerError> {
        Ok((tally, None))
    }
    fn handle_management(&self, (tally, ()): (Tally, ())) -> Result<Self::Out, HandlerError> {
        Ok((tally, None))
    }
}

/// Where a stage's message goes. The last stage has nowhere to send it.
struct Downstream(Option<Stage>);

impl Wiring for Downstream {
    type Out = Forwarded;
    fn flush(&mut self, out: &mut Forwarded) -> Flush {
        match &self.0 {
            Some(next) => send_port(out, next),
            None => {
                *out = None;
                Flush::Done
            }
        }
    }
}

/// Transducer path: a stage that returns its one downstream port.
struct ForwardStep {
    seen: u64,
}

struct ForwardWiring {
    next: SpscSender<u8>,
}

impl Wiring for ForwardWiring {
    type Out = Option<u8>;
    fn flush(&mut self, out: &mut Option<u8>) -> Flush {
        send_port(out, &self.next)
    }
}

impl Transducer for ForwardStep {
    type Input = u8;
    type Output = Option<u8>;
    fn step(&mut self, byte: u8) -> Result<Option<u8>, HandlerError> {
        self.seen += 1;
        Ok(Some(byte.wrapping_add(1)))
    }
}

fn bench_pipeline(c: &mut Criterion) {
    let mut group = c.benchmark_group("pipeline_3_stage");

    for count in MESSAGES {
        group.throughput(criterion::Throughput::Elements(count as u64));
        let cap = capacity(count);

        // Three mailboxes, each on a queue with one worker: three OS threads, two
        // cross-thread hops per message.
        group.bench_with_input(BenchmarkId::new("three_threads", count), &count, |b, &n| {
            b.iter(|| {
                std::thread::scope(|threads| {
                    let stage = |next: Option<Stage>| {
                        let queue = RunQueue::new(1, threads);
                        let (left, seen) = mpsc::channel();
                        let mut mailbox =
                            MailboxBuilder::new(queue.place(), cap, data_in_one_burst(n));
                        let handle: Stage = mailbox.add_producer();
                        mailbox
                            .start(
                                Stateful::new(ForwardActor, Tally { seen: 0, left }),
                                Downstream(next),
                            )
                            .keep();
                        (handle, seen, queue)
                    };
                    let (h3, tail, _q3) = stage(None);
                    let (h2, mid, _q2) = stage(Some(h3));
                    let (h1, head, _q1) = stage(Some(h2));

                    // Never waits: each producer's data ring holds twice the run.
                    for i in 0..n {
                        h1.send(Message::Data(i as u8)).unwrap();
                    }
                    // Dropping the head handle cascades shutdown down the chain.
                    drop(h1);
                    let seen = head.recv().unwrap();
                    let mid = mid.recv().unwrap();
                    let tail = tail.recv().unwrap();
                    // A stage that left with messages still upstream would time a shorter run.
                    assert_eq!(
                        [seen, mid, tail],
                        [n as u64; 3],
                        "every stage sees every message"
                    );
                    black_box((mid, tail));
                    black_box(seen)
                })
            });
        });

        // Three nodes, one thread, polled upstream-first.
        group.bench_with_input(BenchmarkId::new("one_thread", count), &count, |b, &n| {
            b.iter(|| {
                let (tx_in, rx_in) = spsc_channel::<u8>(cap);
                let (tx_12, rx_12) = spsc_channel::<u8>(cap);
                let (tx_23, rx_23) = spsc_channel::<u8>(cap);
                let (tx_out, mut rx_out) = spsc_channel::<u8>(cap);

                let mut n1 = Node::new(
                    ForwardStep { seen: 0 },
                    rx_in,
                    ForwardWiring { next: tx_12 },
                );
                let mut n2 = Node::new(
                    ForwardStep { seen: 0 },
                    rx_12,
                    ForwardWiring { next: tx_23 },
                );
                let mut n3 = Node::new(
                    ForwardStep { seen: 0 },
                    rx_23,
                    ForwardWiring { next: tx_out },
                );

                for i in 0..n {
                    tx_in.try_send(i as u8).unwrap();
                }

                // Topological order: each sweep pushes work all the way down the pipeline.
                loop {
                    let a = n1.poll();
                    let b = n2.poll();
                    let c = n3.poll();
                    if a != Step::Ran && b != Step::Ran && c != Step::Ran {
                        break;
                    }
                }

                while rx_out.try_recv().is_ok() {}
                black_box(n3.actor().seen)
            });
        });
    }

    group.finish();
}

criterion_group!(benches, bench_dispatch, bench_pipeline);
criterion_main!(benches);
