use actor_scheduler::mealy::{Flush, Lane, Transducer, Wiring};
use actor_scheduler::{HandlerError, MailboxBuilder, Message, RunQueue, SchedulerParams};
use criterion::{BenchmarkId, Criterion, black_box, criterion_group, criterion_main};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};
use std::thread;

/// Data messages the actor takes before it looks at the lanes above again.
const DATA_BURST: usize = 1024;

const PARAMS: SchedulerParams = SchedulerParams {
    data_burst: DATA_BURST,
    ..SchedulerParams::DEFAULT
};

#[derive(Default)]
struct Counts {
    data: AtomicUsize,
    control: AtomicUsize,
    management: AtomicUsize,
}

impl Counts {
    fn total(&self) -> usize {
        self.data.load(Ordering::Relaxed)
            + self.control.load(Ordering::Relaxed)
            + self.management.load(Ordering::Relaxed)
    }
}

struct CountingActor(Arc<Counts>);

impl Transducer for CountingActor {
    type Input = Lane<(), (), i32>;
    type Output = ();

    fn step(&mut self, input: Self::Input) -> Result<(), HandlerError> {
        let lane = match input {
            Lane::Data(_) => &self.0.data,
            Lane::Control(()) => &self.0.control,
            Lane::Management(()) => &self.0.management,
        };
        lane.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
}

struct Nowhere;

impl Wiring for Nowhere {
    type Out = ();

    fn flush(&mut self, (): &mut ()) -> Flush {
        Flush::Done
    }
}

/// One iteration: start a counting actor on a worker of its own, send it `messages` and then a
/// shutdown, and wait for the worker to leave.
///
/// The send is the handle's own: it yields while the data lane is full and backs off while a
/// lane above it is, so the producer here waits for room exactly as the mailbox's senders do.
/// A shutdown evicts the mailbox with whatever is still in its lanes, so the counts say how far
/// the actor got and not how much was sent.
fn run_to_shutdown(
    data_capacity: usize,
    messages: impl IntoIterator<Item = Message<i32, (), ()>>,
) -> Arc<Counts> {
    let counts = Arc::new(Counts::default());
    thread::scope(|threads| {
        let queue = RunQueue::new(1, threads);
        let mut mailbox = MailboxBuilder::new(queue.place(), data_capacity, PARAMS);
        let tx = mailbox.add_producer();
        let seat = mailbox.start(CountingActor(Arc::clone(&counts)), Nowhere);

        for message in messages {
            tx.send(message).unwrap();
        }
        tx.send(Message::Shutdown).unwrap();

        // Closing the queue is what lets its worker return, and the scope joins it.
        drop(queue);
        drop(seat);
    });
    counts
}

fn bench_data_throughput(c: &mut Criterion) {
    let mut group = c.benchmark_group("data_throughput");

    for message_count in [1_000, 10_000, 100_000] {
        group.bench_with_input(
            BenchmarkId::new("messages", message_count),
            &message_count,
            |b, &count| {
                b.iter(|| {
                    let counts = run_to_shutdown(1000, (0..count).map(Message::Data));
                    black_box(counts.data.load(Ordering::Relaxed))
                });
            },
        );
    }
    group.finish();
}

fn bench_control_throughput(c: &mut Criterion) {
    let mut group = c.benchmark_group("control_throughput");

    for message_count in [100, 1_000, 10_000] {
        group.bench_with_input(
            BenchmarkId::new("messages", message_count),
            &message_count,
            |b, &count| {
                b.iter(|| {
                    let counts = run_to_shutdown(100, (0..count).map(|_| Message::Control(())));
                    black_box(counts.control.load(Ordering::Relaxed))
                });
            },
        );
    }
    group.finish();
}

fn bench_mixed_throughput(c: &mut Criterion) {
    c.bench_function("mixed_lanes_10k_each", |b| {
        b.iter(|| {
            let interleaved = (0..10_000).flat_map(|i| {
                [
                    Message::Data(i),
                    Message::Control(()),
                    Message::Management(()),
                ]
            });
            black_box(run_to_shutdown(1000, interleaved).total())
        });
    });
}

criterion_group!(
    benches,
    bench_data_throughput,
    bench_control_throughput,
    bench_mixed_throughput
);
criterion_main!(benches);
