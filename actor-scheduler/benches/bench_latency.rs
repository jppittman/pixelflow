use actor_scheduler::mealy::{Flush, Wiring, send_port};
use actor_scheduler::{
    Handler, HandlerError, MailboxBuilder, Message, RunQueue, SchedulerParams, Seat, Stateful,
};
use criterion::{BenchmarkId, Criterion, black_box, criterion_group, criterion_main};
use std::sync::{
    Arc, Barrier,
    atomic::{AtomicBool, Ordering},
    mpsc,
};
use std::thread;
use std::time::{Duration, Instant};

/// Workers on the actor's queue. One, so the actor has a thread to itself and no round trip is
/// shortened by a second worker picking the mailbox up.
const ACTOR_WORKERS: usize = 1;

/// Data messages the steady-state and burst-wake mailboxes take in a lap of the lanes.
const DATA_BURST: usize = 1024;

/// Room for each producer's data in the mailboxes that are flooded or woken in bursts.
const DATA_CAPACITY: usize = 100;

/// The actor keeps nothing between messages.
type Turn = ((), ());

/// Answers every Control and Management message, and swallows Data.
struct LatencyActor;

impl Handler<Turn, Turn, Turn> for LatencyActor {
    type Out = ((), Option<()>);

    fn handle_data(&self, _: Turn) -> Result<Self::Out, HandlerError> {
        Ok(((), None))
    }

    fn handle_control(&self, _: Turn) -> Result<Self::Out, HandlerError> {
        Ok(((), Some(())))
    }

    fn handle_management(&self, _: Turn) -> Result<Self::Out, HandlerError> {
        Ok(((), Some(())))
    }
}

/// Delivers each answer to the benchmark thread.
struct Respond(mpsc::Sender<()>);

impl Wiring for Respond {
    type Out = Option<()>;

    fn flush(&mut self, out: &mut Self::Out) -> Flush {
        send_port(out, &self.0)
    }
}

type LatencyMailbox = MailboxBuilder<(), (), ()>;

/// A mailbox on `queue` whose producers each have room for `data_capacity` data messages.
fn mailbox(queue: &RunQueue, data_capacity: usize, params: SchedulerParams) -> LatencyMailbox {
    MailboxBuilder::new(queue.place(), data_capacity, params)
}

/// Seat the actor, which answers on `response_tx`.
fn start(mailbox: LatencyMailbox, response_tx: mpsc::Sender<()>) -> Seat {
    mailbox.start(Stateful::new(LatencyActor, ()), Respond(response_tx))
}

/// The parameters of a mailbox that takes `DATA_BURST` data messages in a lap.
fn steady_state_params() -> SchedulerParams {
    SchedulerParams {
        data_burst: DATA_BURST,
        ..SchedulerParams::DEFAULT
    }
}

fn bench_control_latency(c: &mut Criterion) {
    let mut group = c.benchmark_group("control_latency_steady_state");

    for buffer_size in [10, 32, 100] {
        group.bench_with_input(
            BenchmarkId::new("buffer", buffer_size),
            &buffer_size,
            |b, &size| {
                // The answers' channel outlives the queue: a message still waiting may be answered
                // while the workers stop, and an actor whose answer has nowhere to go panics.
                let (response_tx, response_rx) = mpsc::channel();
                // The queue and its actor start once, outside the timed loop.
                thread::scope(|threads| {
                    let queue = RunQueue::new(ACTOR_WORKERS, threads);
                    let mut mailbox = mailbox(&queue, size, steady_state_params());
                    let tx = mailbox.add_producer();
                    let _seat = start(mailbox, response_tx);

                    // Let the worker start and find the mailbox empty, so the first send has to wake it
                    thread::sleep(Duration::from_millis(1));

                    // Benchmark individual message round-trips (steady-state)
                    b.iter(|| {
                        let start = Instant::now();
                        tx.send(Message::Control(())).unwrap();
                        response_rx.recv().unwrap();
                        let latency = start.elapsed();
                        black_box(latency)
                    });

                    // Cleanup
                    tx.send(Message::Shutdown).unwrap();
                });
            },
        );
    }
    group.finish();
}

fn bench_control_latency_under_load(c: &mut Criterion) {
    c.bench_function("control_latency_under_data_flood", |b| {
        // The answers' channel outlives the queue: a message still waiting may be answered
        // while the workers stop, and an actor whose answer has nowhere to go panics.
        let (response_tx, response_rx) = mpsc::channel();
        // The queue and its actor start once, outside the timed loop.
        thread::scope(|threads| {
            let queue = RunQueue::new(ACTOR_WORKERS, threads);
            let mut mailbox = mailbox(&queue, DATA_CAPACITY, SchedulerParams::DEFAULT);
            let tx = mailbox.add_producer();
            let tx_data = mailbox.add_producer();
            let _seat = start(mailbox, response_tx);

            thread::sleep(Duration::from_millis(1));

            // Start continuous data flooder
            let stop = Arc::new(AtomicBool::new(false));
            let stop_clone = stop.clone();
            let flooder = thread::spawn(move || {
                while !stop_clone.load(Ordering::Relaxed) {
                    tx_data
                        .send(Message::Data(()))
                        .expect("benchmark message delivery failed");
                }
            });

            // Let flood establish
            thread::sleep(Duration::from_millis(10));

            // Benchmark control latency while data is continuously flooding
            b.iter(|| {
                let start = Instant::now();
                tx.send(Message::Control(())).unwrap();
                response_rx.recv().unwrap();
                let latency = start.elapsed();
                black_box(latency)
            });

            // Cleanup
            stop.store(true, Ordering::Relaxed);
            flooder.join().unwrap();
            tx.send(Message::Shutdown).unwrap();
        });
    });
}

fn bench_management_latency(c: &mut Criterion) {
    let mut group = c.benchmark_group("management_latency_steady_state");

    for buffer_size in [10, 32, 100] {
        group.bench_with_input(
            BenchmarkId::new("buffer", buffer_size),
            &buffer_size,
            |b, &size| {
                // The answers' channel outlives the queue: a message still waiting may be answered
                // while the workers stop, and an actor whose answer has nowhere to go panics.
                let (response_tx, response_rx) = mpsc::channel();
                // The queue and its actor start once, outside the timed loop.
                thread::scope(|threads| {
                    let queue = RunQueue::new(ACTOR_WORKERS, threads);
                    let mut mailbox = mailbox(&queue, size, steady_state_params());
                    let tx = mailbox.add_producer();
                    let _seat = start(mailbox, response_tx);

                    thread::sleep(Duration::from_millis(1));

                    // Benchmark individual management message round-trips
                    b.iter(|| {
                        let start = Instant::now();
                        tx.send(Message::Management(())).unwrap();
                        response_rx.recv().unwrap();
                        let latency = start.elapsed();
                        black_box(latency)
                    });

                    // Cleanup
                    tx.send(Message::Shutdown).unwrap();
                });
            },
        );
    }
    group.finish();
}

fn bench_management_latency_under_load(c: &mut Criterion) {
    c.bench_function("management_latency_under_control_flood", |b| {
        // The answers' channel outlives the queue: a message still waiting may be answered
        // while the workers stop, and an actor whose answer has nowhere to go panics.
        let (response_tx, response_rx) = mpsc::channel();
        // The queue and its actor start once, outside the timed loop.
        thread::scope(|threads| {
            let queue = RunQueue::new(ACTOR_WORKERS, threads);
            let mut mailbox = mailbox(&queue, DATA_CAPACITY, SchedulerParams::DEFAULT);
            let tx = mailbox.add_producer();
            let tx_control = mailbox.add_producer();
            let _seat = start(mailbox, response_tx);

            thread::sleep(Duration::from_millis(1));

            // Start continuous control flooder
            let stop = Arc::new(AtomicBool::new(false));
            let stop_clone = stop.clone();
            let flooder = thread::spawn(move || {
                while !stop_clone.load(Ordering::Relaxed) {
                    tx_control
                        .send(Message::Control(()))
                        .expect("benchmark message delivery failed");
                }
            });

            // Let flood establish
            thread::sleep(Duration::from_millis(10));

            // Benchmark management latency while control is continuously flooding
            b.iter(|| {
                let start = Instant::now();
                tx.send(Message::Management(())).unwrap();
                response_rx.recv().unwrap();
                let latency = start.elapsed();
                black_box(latency)
            });

            // Cleanup
            stop.store(true, Ordering::Relaxed);
            flooder.join().unwrap();
            tx.send(Message::Shutdown).unwrap();
        });
    });
}

fn bench_multi_producer_burst_wake(c: &mut Criterion) {
    const PRODUCERS: usize = 5;
    const WAKES_PER_PRODUCER: usize = 32;

    c.bench_function("multi_producer_burst_wake_5x32", |b| {
        // The answers' channel outlives the queue: a message still waiting may be answered
        // while the workers stop, and an actor whose answer has nowhere to go panics.
        let (response_tx, response_rx) = mpsc::channel();
        // The queue and its actor start once, outside the timed loop.
        thread::scope(|threads| {
            let queue = RunQueue::new(ACTOR_WORKERS, threads);
            let mut mailbox = mailbox(&queue, DATA_CAPACITY, steady_state_params());
            let tx = mailbox.add_producer();
            let waker = tx.waker();
            let _seat = start(mailbox, response_tx);

            thread::sleep(Duration::from_millis(1));

            let start_barrier = Arc::new(Barrier::new(PRODUCERS + 1));
            let done_barrier = Arc::new(Barrier::new(PRODUCERS + 1));
            let stop = Arc::new(AtomicBool::new(false));

            let mut producer_handles = Vec::with_capacity(PRODUCERS);
            for _ in 0..PRODUCERS {
                let w = waker.clone();
                let sb = Arc::clone(&start_barrier);
                let db = Arc::clone(&done_barrier);
                let st = Arc::clone(&stop);
                producer_handles.push(thread::spawn(move || {
                    loop {
                        sb.wait();
                        if st.load(Ordering::Acquire) {
                            break;
                        }
                        for _ in 0..WAKES_PER_PRODUCER {
                            w.wake();
                        }
                        db.wait();
                    }
                }));
            }

            b.iter(|| {
                start_barrier.wait();
                done_barrier.wait();
                tx.send(Message::Control(())).unwrap();
                response_rx.recv().unwrap();
                black_box(())
            });

            stop.store(true, Ordering::Release);
            start_barrier.wait();
            for h in producer_handles {
                h.join().unwrap();
            }
            tx.send(Message::Shutdown).unwrap();
        });
    });
}

criterion_group!(
    benches,
    bench_control_latency,
    bench_control_latency_under_load,
    bench_management_latency,
    bench_management_latency_under_load,
    bench_multi_producer_burst_wake
);
criterion_main!(benches);
