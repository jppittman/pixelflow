//! Hostile senders against one mailbox: control floods, burst limits and a slow receiver.
//!
//! Every producer here is a thread outside the queue, so `ActorHandle::send` may wait for room:
//! it yields on a full Data ring and backs off on a full Control ring.
//!
//! Each iteration runs its actor on a queue of one worker inside a thread scope. Closing the
//! queue and leaving the scope joins the worker, so the counts are read after its last turn.

use actor_scheduler::mealy::{Flush, Lane, Transducer, Wiring};
use actor_scheduler::{HandlerError, MailboxBuilder, Message, RunQueue, SchedulerParams};
use criterion::{Criterion, black_box, criterion_group, criterion_main};
use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};
use std::thread;
use std::time::Duration;

/// The counters are the benchmark's probes, read from its own thread once the actor is gone.
struct CountingActor {
    data_count: Arc<AtomicUsize>,
    control_count: Arc<AtomicUsize>,
}

impl Transducer for CountingActor {
    type Input = Lane<(), (), i32>;
    type Output = ();

    fn step(&mut self, input: Self::Input) -> Result<(), HandlerError> {
        match input {
            Lane::Data(_) => self.data_count.fetch_add(1, Ordering::Relaxed),
            Lane::Control(()) => self.control_count.fetch_add(1, Ordering::Relaxed),
            Lane::Management(()) => 0,
        };
        Ok(())
    }
}

/// Sleeps on each data message, on the one worker of a queue that serves nobody else.
struct SlowActor {
    data_count: Arc<AtomicUsize>,
    control_count: Arc<AtomicUsize>,
}

impl Transducer for SlowActor {
    type Input = Lane<(), (), i32>;
    type Output = ();

    fn step(&mut self, input: Self::Input) -> Result<(), HandlerError> {
        match input {
            Lane::Data(_) => {
                thread::sleep(Duration::from_micros(100));
                self.data_count.fetch_add(1, Ordering::Relaxed)
            }
            Lane::Control(()) => self.control_count.fetch_add(1, Ordering::Relaxed),
            Lane::Management(()) => 0,
        };
        Ok(())
    }
}

/// These actors send nothing.
struct NoOutput;

impl Wiring for NoOutput {
    type Out = ();

    fn flush(&mut self, (): &mut ()) -> Flush {
        Flush::Done
    }
}

fn bench_control_flood_impact(c: &mut Criterion) {
    c.bench_function("data_throughput_under_control_flood", |b| {
        b.iter(|| {
            let data_count = Arc::new(AtomicUsize::new(0));
            let control_count = Arc::new(AtomicUsize::new(0));

            let control_sent = thread::scope(|threads| {
                let queue = RunQueue::new(1, threads);

                let mut builder = MailboxBuilder::<i32, (), ()>::new(
                    queue.place(),
                    1000,
                    SchedulerParams::DEFAULT,
                );
                let tx = builder.add_producer();
                let tx_control = builder.add_producer();
                let tx_data = builder.add_producer();

                let actor_data = data_count.clone();
                let actor_control = control_count.clone();

                let seat = builder.start(
                    CountingActor {
                        data_count: actor_data,
                        control_count: actor_control,
                    },
                    NoOutput,
                );

                // Start continuous control flooder
                let stop_flooding = Arc::new(AtomicBool::new(false));
                let stop_flag = stop_flooding.clone();
                let control_flooder = threads.spawn(move || {
                    let mut sent = 0;
                    while !stop_flag.load(Ordering::Relaxed) {
                        if tx_control.send(Message::Control(())).is_ok() {
                            sent += 1;
                        }
                    }
                    sent
                });

                // Let flooder establish
                thread::sleep(Duration::from_millis(10));

                // Now send data messages while control is flooding
                let data_sender = threads.spawn(move || {
                    for i in 0..1000 {
                        tx_data
                            .send(Message::Data(i))
                            .expect("benchmark message delivery failed");
                    }
                });

                data_sender.join().unwrap();

                // Give time for processing
                thread::sleep(Duration::from_millis(50));

                // Stop flooder
                stop_flooding.store(true, Ordering::Relaxed);
                let control_sent: usize = control_flooder.join().unwrap();

                tx.send(Message::Shutdown).unwrap();
                seat.keep();
                drop(queue);
                control_sent
            });

            let data_processed = data_count.load(Ordering::Relaxed);
            black_box((data_processed, control_sent))
        });
    });
}

fn bench_burst_limiting_effectiveness(c: &mut Criterion) {
    c.bench_function("burst_limit_vs_unlimited", |b| {
        b.iter(|| {
            let data_count = Arc::new(AtomicUsize::new(0));
            let control_count = Arc::new(AtomicUsize::new(0));

            thread::scope(|threads| {
                let queue = RunQueue::new(1, threads);

                let params = SchedulerParams {
                    data_burst: 1024,
                    ..SchedulerParams::DEFAULT
                };
                let mut builder = MailboxBuilder::<i32, (), ()>::new(queue.place(), 100, params);
                let tx = builder.add_producer();

                let actor_data = data_count.clone();
                let actor_control = control_count.clone();

                let seat = builder.start(
                    CountingActor {
                        data_count: actor_data,
                        control_count: actor_control,
                    },
                    NoOutput,
                );

                // Send large batch of control then data
                for _ in 0..1000 {
                    tx.send(Message::Control(()))
                        .expect("benchmark message delivery failed");
                }
                for i in 0..100 {
                    tx.send(Message::Data(i))
                        .expect("benchmark message delivery failed");
                }

                thread::sleep(Duration::from_millis(50));

                tx.send(Message::Shutdown).unwrap();
                seat.keep();
                drop(queue);
            });

            let data_processed = data_count.load(Ordering::Relaxed);
            let control_processed = control_count.load(Ordering::Relaxed);
            black_box((data_processed, control_processed))
        });
    });
}

fn bench_multiple_control_flooders(c: &mut Criterion) {
    c.bench_function("four_control_flooders_vs_data", |b| {
        b.iter(|| {
            let data_count = Arc::new(AtomicUsize::new(0));
            let control_count = Arc::new(AtomicUsize::new(0));

            let total_control_sent = thread::scope(|threads| {
                let queue = RunQueue::new(1, threads);

                let mut builder = MailboxBuilder::<i32, (), ()>::new(
                    queue.place(),
                    1000,
                    SchedulerParams::DEFAULT,
                );
                let tx = builder.add_producer();
                let flooder_txs: Vec<_> = (0..4).map(|_| builder.add_producer()).collect();
                let tx_data = builder.add_producer();

                let actor_data = data_count.clone();
                let actor_control = control_count.clone();

                let seat = builder.start(
                    CountingActor {
                        data_count: actor_data,
                        control_count: actor_control,
                    },
                    NoOutput,
                );

                // Start 4 continuous control flooders
                let stop_flooding = Arc::new(AtomicBool::new(false));
                let mut flooders = vec![];

                for tx_control in flooder_txs {
                    let stop_flag = stop_flooding.clone();
                    let flooder = threads.spawn(move || {
                        let mut sent = 0;
                        while !stop_flag.load(Ordering::Relaxed) {
                            if tx_control.send(Message::Control(())).is_ok() {
                                sent += 1;
                            }
                        }
                        sent
                    });
                    flooders.push(flooder);
                }

                // Let flooders establish
                thread::sleep(Duration::from_millis(10));

                // Send data while control is being flooded by 4 threads
                let data_sender = threads.spawn(move || {
                    for i in 0..500 {
                        tx_data
                            .send(Message::Data(i))
                            .expect("benchmark message delivery failed");
                    }
                });

                data_sender.join().unwrap();

                // Give time for processing
                thread::sleep(Duration::from_millis(50));

                // Stop all flooders
                stop_flooding.store(true, Ordering::Relaxed);
                let total_control_sent: usize =
                    flooders.into_iter().map(|f| f.join().unwrap()).sum();

                tx.send(Message::Shutdown).unwrap();
                seat.keep();
                drop(queue);
                total_control_sent
            });

            let data_processed = data_count.load(Ordering::Relaxed);
            black_box((data_processed, total_control_sent))
        });
    });
}

fn bench_slow_receiver_backpressure(c: &mut Criterion) {
    c.bench_function("slow_receiver_backpressure", |b| {
        b.iter(|| {
            let data_count = Arc::new(AtomicUsize::new(0));
            let control_count = Arc::new(AtomicUsize::new(0));

            let sent = thread::scope(|threads| {
                let queue = RunQueue::new(1, threads);

                let params = SchedulerParams {
                    data_burst: 10,
                    ..SchedulerParams::DEFAULT
                };
                let mut builder = MailboxBuilder::<i32, (), ()>::new(queue.place(), 10, params);
                let tx = builder.add_producer();

                let actor_data = data_count.clone();
                let actor_control = control_count.clone();

                let seat = builder.start(
                    SlowActor {
                        data_count: actor_data,
                        control_count: actor_control,
                    },
                    NoOutput,
                );

                // Try to send 100 data messages - should hit backpressure
                let mut sent = 0;
                for i in 0..100 {
                    if tx.send(Message::Data(i)).is_ok() {
                        sent += 1;
                    }
                }

                thread::sleep(Duration::from_millis(50));

                tx.send(Message::Shutdown).unwrap();
                seat.keep();
                drop(queue);
                sent
            });

            let processed = data_count.load(Ordering::Relaxed);
            black_box((sent, processed))
        });
    });
}

criterion_group!(
    benches,
    bench_control_flood_impact,
    bench_burst_limiting_effectiveness,
    bench_multiple_control_flooders,
    bench_slow_receiver_backpressure
);
criterion_main!(benches);
