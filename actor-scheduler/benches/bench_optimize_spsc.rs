//! Bayesian optimization of scheduler parameters for a mailbox behind a bell.
//!
//! Same optimization pipeline as bench_optimize.rs, but every measurement runs
//! through a hosted mailbox: one SPSC ring per producer in each lane, read by a
//! dedicated thread that waits on a [`Bell`] between laps. Finds the optimal
//! `SchedulerParams` for that topology, starting from the shipped defaults.
//!
//! Run with: `cargo bench -p actor-scheduler --bench bench_optimize_spsc`

use actor_scheduler::mealy::{Flush, Node, PortTarget, Step, Wiring, send_port};
use actor_scheduler::{
    ActorHandle, Bell, Handler, HandlerError, Mail, MailboxBuilder, Message, SchedulerParams,
    SendError, Stateful, TrySendError,
};
use std::io::Write;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

fn flush() {
    std::io::stdout().flush().unwrap();
}

// ═══════════════════════════════════════════════════════════════════════════
// The mailbox under test: sharded SPSC lanes, a bell, and a thread of its own.
// ═══════════════════════════════════════════════════════════════════════════

/// Which lane a message came in on. The handler reports it and the wiring acts on it, so
/// every effect a scenario observes happens in the wiring.
#[derive(Debug, Clone, Copy)]
enum Seen {
    Data,
    Control,
    Management,
}

/// Reports the lane of each message. It has nothing to remember.
struct Observe;

impl<D> Handler<((), D), ((), ()), ((), ())> for Observe {
    type Out = ((), Seen);
    fn handle_data(&self, _: ((), D)) -> Result<Self::Out, HandlerError> {
        Ok(((), Seen::Data))
    }
    fn handle_control(&self, _: ((), ())) -> Result<Self::Out, HandlerError> {
        Ok(((), Seen::Control))
    }
    fn handle_management(&self, _: ((), ())) -> Result<Self::Out, HandlerError> {
        Ok(((), Seen::Management))
    }
}

type Observer<D> = Stateful<Observe, (), D, (), ()>;

/// A mailbox whose producers are still being registered.
struct Mailbox<D> {
    builder: MailboxBuilder<D, (), (), ()>,
    bell: Arc<Bell>,
    /// Polls between two looks at the bell: one lap of the lanes at their burst limits.
    lap: usize,
    spin_attempts: u32,
}

/// Producer side: a ring of its own in every lane, and the bell.
struct Producer<D> {
    handle: ActorHandle<D, (), ()>,
    spin_attempts: u32,
}

impl<D: Send + 'static> Mailbox<D> {
    fn new(params: &SchedulerParams, data_capacity: usize) -> Self {
        let bell = Arc::new(Bell::new(None));
        Self {
            builder: MailboxBuilder::hosted(Arc::clone(&bell), data_capacity, *params),
            bell,
            lap: params.control_burst + params.management_burst + params.data_burst,
            spin_attempts: params.spin_attempts,
        }
    }

    fn producer(&mut self) -> Producer<D> {
        Producer {
            handle: self.builder.add_producer(),
            spin_attempts: self.spin_attempts,
        }
    }

    /// Run the mailbox on a thread of its own until a shutdown or its last producer leaves.
    fn run<W>(self, wiring: W) -> JoinHandle<()>
    where
        W: Wiring<Out = Seen> + Send + 'static,
    {
        let Self {
            builder, bell, lap, ..
        } = self;
        let observer: Observer<D> = Stateful::new(Observe, ());
        let mut node: Node<Observer<D>, W, Mail<D, (), ()>> =
            Node::new(observer, builder.mail(), wiring);
        thread::spawn(move || {
            // A shutdown is seen at the next answer, so it waits for at most one lap.
            while bell.answer() {
                let mut step = Step::Ran;
                for _ in 0..lap {
                    step = node.poll();
                    if step != Step::Ran {
                        break;
                    }
                }
                match step {
                    Step::Ran => {}
                    Step::Idle | Step::Blocked => bell.park(),
                    Step::Halted => return,
                }
            }
        })
    }
}

impl<D> Producer<D> {
    /// Send, waiting for room: spin for `spin_attempts`, then yield until the lane drains.
    ///
    /// `ActorHandle::send` would sleep and can time out on Control and Management. These
    /// scenarios measure a producer that never sleeps on any lane, so this retries a single
    /// delivery attempt itself.
    fn send(&self, msg: Message<D, (), ()>) -> Result<(), SendError> {
        let mut attempt = 0u32;
        let mut msg = msg;
        loop {
            match self.handle.try_deliver(msg) {
                Ok(()) => return Ok(()),
                Err(TrySendError::Full(returned)) => {
                    msg = returned;
                    if attempt >= self.spin_attempts {
                        thread::yield_now();
                    }
                    attempt = attempt.saturating_add(1);
                }
                Err(TrySendError::Disconnected(_)) => return Err(SendError::Disconnected),
            }
        }
    }

    fn send_shutdown(&self) {
        self.handle
            .send(Message::Shutdown)
            .expect("a shutdown needs no room");
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// The search space: `SchedulerParams` as a point in `NDIM` dimensions
// ═══════════════════════════════════════════════════════════════════════════

const NDIM: usize = 10;

/// Human-readable parameter names (parallel to `to_vec` indices).
const NAMES: [&str; NDIM] = [
    "ctrl_mgmt_buf",
    "ctrl_burst_mul",
    "mgmt_burst_mul",
    "data_burst",
    "spin_attempts",
    "yield_attempts",
    "min_backoff_us",
    "max_backoff_us",
    "jitter_min_pct",
    "jitter_range_pct",
];

/// Bounds for each dimension `(lower, upper)`, informed by the domain constraints below.
///
/// The two burst dimensions are multiples of the buffer size, so a burst limit scales with
/// the ring it drains instead of being searched independently of it.
const BOUNDS: [(f64, f64); NDIM] = [
    (4.0, 128.0),              // control_mgmt_buffer_size
    (1.0, 50.0),               // control_burst / control_mgmt_buffer_size
    (1.0, 10.0),               // management_burst / control_mgmt_buffer_size
    (16.0, 8192.0),            // data_burst
    (0.0, 500.0),              // spin_attempts
    (0.0, 200.0),              // yield_attempts
    (10.0, 6_450.0),           // min_backoff (us) — at most one frame
    (100_000.0, 10_000_000.0), // max_backoff (us) — 0.1s to 10s
    (5.0, 80.0),               // jitter_min_pct
    (20.0, 50.0),              // jitter_range_pct — at least 20% spread
];

fn to_vec(params: &SchedulerParams) -> [f64; NDIM] {
    let buffer = params.control_mgmt_buffer_size as f64;
    [
        buffer,
        params.control_burst as f64 / buffer,
        params.management_burst as f64 / buffer,
        params.data_burst as f64,
        params.spin_attempts as f64,
        params.yield_attempts as f64,
        params.min_backoff.as_micros() as f64,
        params.max_backoff.as_micros() as f64,
        params.jitter_min_pct as f64,
        params.jitter_range_pct as f64,
    ]
}

/// Inverse of `to_vec`. Values are clamped and rounded to valid ranges.
fn from_vec(v: &[f64; NDIM]) -> SchedulerParams {
    let jitter_min = (v[8].round().clamp(5.0, 90.0)) as u64;
    let jitter_range = (v[9].round().max(1.0).min((100 - jitter_min) as f64)) as u64;
    let buffer = v[0].round().max(2.0) as usize;

    SchedulerParams {
        control_mgmt_buffer_size: buffer,
        control_burst: buffer * (v[1].round().max(1.0) as usize),
        management_burst: buffer * (v[2].round().max(1.0) as usize),
        data_burst: v[3].round().max(1.0) as usize,
        spin_attempts: v[4].round().max(0.0) as u32,
        yield_attempts: v[5].round().max(0.0) as u32,
        min_backoff: Duration::from_micros(v[6].round().max(1.0) as u64),
        max_backoff: Duration::from_micros(v[7].round().max(100.0) as u64),
        jitter_min_pct: jitter_min,
        jitter_range_pct: jitter_range,
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Domain constraints (identical to bench_optimize.rs)
// ═══════════════════════════════════════════════════════════════════════════

fn frame_budget_penalty(params: &SchedulerParams) -> f64 {
    const FRAME_BUDGET_US: f64 = 6_450.0;
    let min_backoff_us = params.min_backoff.as_micros() as f64;
    let ratio = min_backoff_us / FRAME_BUDGET_US;
    if ratio <= 1.0 { 0.0 } else { ratio - 1.0 }
}

fn degradation_window_penalty(params: &SchedulerParams) -> f64 {
    const MAX_ACCEPTABLE_DEGRADATION_S: f64 = 12.0;
    let min_us = params.min_backoff.as_micros() as f64;
    let max_us = params.max_backoff.as_micros() as f64;
    if min_us <= 0.0 || max_us <= 0.0 {
        return 5.0;
    }
    let n_doublings = (max_us / min_us).log2().ceil();
    let total_us = min_us * (2.0f64.powf(n_doublings + 1.0) - 1.0);
    let total_s = total_us / 1_000_000.0;
    let ratio = total_s / MAX_ACCEPTABLE_DEGRADATION_S;
    if ratio <= 1.0 { 0.0 } else { ratio - 1.0 }
}

fn jitter_effectiveness_penalty(params: &SchedulerParams) -> f64 {
    const MIN_EFFECTIVE_RANGE_PCT: f64 = 20.0;
    let range = params.jitter_range_pct as f64;
    if range >= MIN_EFFECTIVE_RANGE_PCT {
        0.0
    } else {
        (MIN_EFFECTIVE_RANGE_PCT - range) / MIN_EFFECTIVE_RANGE_PCT
    }
}

fn backpressure_delay_penalty(params: &SchedulerParams) -> f64 {
    const BUFFER_SOFT_LIMIT: f64 = 128.0;
    let size = params.control_mgmt_buffer_size as f64;
    if size <= BUFFER_SOFT_LIMIT {
        0.0
    } else {
        (size - BUFFER_SOFT_LIMIT) / BUFFER_SOFT_LIMIT
    }
}

fn domain_penalty_multiplier(params: &SchedulerParams) -> f64 {
    1.0 + 2.0 * frame_budget_penalty(params)
        + 1.5 * degradation_window_penalty(params)
        + 0.5 * jitter_effectiveness_penalty(params)
        + 0.3 * backpressure_delay_penalty(params)
}

// ═══════════════════════════════════════════════════════════════════════════
// Cost function (same weights as bench_optimize.rs)
// ═══════════════════════════════════════════════════════════════════════════

struct CostWeights {
    control_latency: f64,
    management_latency: f64,
    data_throughput: f64,
    control_throughput: f64,
    mixed_throughput: f64,
    fairness: f64,
    latency_under_load: f64,
    burst_recovery: f64,
}

const WEIGHTS: CostWeights = CostWeights {
    control_latency: 0.15,
    management_latency: 0.05,
    data_throughput: 0.15,
    control_throughput: 0.10,
    mixed_throughput: 0.10,
    fairness: 0.15,
    latency_under_load: 0.20,
    burst_recovery: 0.10,
};

#[derive(Debug, Clone)]
struct Measurements {
    control_latency_ns: f64,
    management_latency_ns: f64,
    data_throughput_msgs_per_sec: f64,
    control_throughput_msgs_per_sec: f64,
    mixed_throughput_msgs_per_sec: f64,
    fairness_ratio: f64,
    latency_under_load_ns: f64,
    burst_recovery_ns: f64,
}

fn evaluate(params: &SchedulerParams) -> Measurements {
    Measurements {
        control_latency_ns: measure_control_latency(params),
        management_latency_ns: measure_management_latency(params),
        data_throughput_msgs_per_sec: measure_data_throughput(params),
        control_throughput_msgs_per_sec: measure_control_throughput(params),
        mixed_throughput_msgs_per_sec: measure_mixed_throughput(params),
        fairness_ratio: measure_fairness_under_flood(params),
        latency_under_load_ns: measure_latency_under_load(params),
        burst_recovery_ns: measure_burst_recovery(params),
    }
}

fn cost(m: &Measurements, b: &Measurements, params: &SchedulerParams) -> f64 {
    let ctrl_lat = m.control_latency_ns / b.control_latency_ns;
    let mgmt_lat = m.management_latency_ns / b.management_latency_ns;
    let data_tput = b.data_throughput_msgs_per_sec / m.data_throughput_msgs_per_sec.max(1.0);
    let ctrl_tput = b.control_throughput_msgs_per_sec / m.control_throughput_msgs_per_sec.max(1.0);
    let mixed_tput = b.mixed_throughput_msgs_per_sec / m.mixed_throughput_msgs_per_sec.max(1.0);
    let fairness = b.fairness_ratio / m.fairness_ratio.max(0.01);
    let lat_load = m.latency_under_load_ns / b.latency_under_load_ns.max(1.0);
    let burst_rec = m.burst_recovery_ns / b.burst_recovery_ns.max(1.0);

    let raw = WEIGHTS.control_latency * ctrl_lat
        + WEIGHTS.management_latency * mgmt_lat
        + WEIGHTS.data_throughput * data_tput
        + WEIGHTS.control_throughput * ctrl_tput
        + WEIGHTS.mixed_throughput * mixed_tput
        + WEIGHTS.fairness * fairness
        + WEIGHTS.latency_under_load * lat_load
        + WEIGHTS.burst_recovery * burst_rec;

    raw * domain_penalty_multiplier(params)
}

// ═══════════════════════════════════════════════════════════════════════════
// Measurement scenarios — SPSC-backed
// ═══════════════════════════════════════════════════════════════════════════

/// Answers every control and management message.
struct Reply(mpsc::Sender<()>);

impl Wiring for Reply {
    type Out = Seen;
    fn flush(&mut self, seen: &mut Seen) -> Flush {
        match seen {
            Seen::Data => Flush::Done,
            Seen::Control | Seen::Management => send_port(&mut Some(()), &self.0),
        }
    }
}

fn measure_control_latency(params: &SchedulerParams) -> f64 {
    let (response_tx, response_rx) = mpsc::channel();
    let mut mailbox = Mailbox::<()>::new(params, 64);
    let tx = mailbox.producer();
    let h = mailbox.run(Reply(response_tx));
    thread::sleep(Duration::from_millis(1));

    for _ in 0..10 {
        tx.send(Message::Control(())).unwrap();
        response_rx.recv().unwrap();
    }

    let rounds = 50;
    let mut lats = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let t = Instant::now();
        tx.send(Message::Control(())).unwrap();
        response_rx.recv().unwrap();
        lats.push(t.elapsed().as_nanos() as f64);
    }
    tx.send_shutdown();
    h.join().unwrap();
    lats.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap());
    lats[lats.len() / 2]
}

fn measure_management_latency(params: &SchedulerParams) -> f64 {
    let (response_tx, response_rx) = mpsc::channel();
    let mut mailbox = Mailbox::<()>::new(params, 64);
    let tx = mailbox.producer();
    let h = mailbox.run(Reply(response_tx));
    thread::sleep(Duration::from_millis(1));

    for _ in 0..10 {
        tx.send(Message::Management(())).unwrap();
        response_rx.recv().unwrap();
    }

    let rounds = 50;
    let mut lats = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let t = Instant::now();
        tx.send(Message::Management(())).unwrap();
        response_rx.recv().unwrap();
        lats.push(t.elapsed().as_nanos() as f64);
    }
    tx.send_shutdown();
    h.join().unwrap();
    lats.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap());
    lats[lats.len() / 2]
}

/// Counts the messages of each lane.
#[derive(Clone, Default)]
struct Tally {
    data: Arc<AtomicUsize>,
    control: Arc<AtomicUsize>,
    management: Arc<AtomicUsize>,
}

impl Wiring for Tally {
    type Out = Seen;
    fn flush(&mut self, seen: &mut Seen) -> Flush {
        let count = match seen {
            Seen::Data => &self.data,
            Seen::Control => &self.control,
            Seen::Management => &self.management,
        };
        count.fetch_add(1, Ordering::Relaxed);
        Flush::Done
    }
}

fn measure_data_throughput(params: &SchedulerParams) -> f64 {
    let n = 5_000;
    let tally = Tally::default();
    let mut mailbox = Mailbox::<i32>::new(params, 512);
    let tx = mailbox.producer();
    let h = mailbox.run(tally.clone());
    let t = Instant::now();
    for i in 0..n {
        tx.send(Message::Data(i)).unwrap();
    }
    tx.send_shutdown();
    h.join().unwrap();
    tally.data.load(Ordering::Relaxed) as f64 / t.elapsed().as_secs_f64()
}

fn measure_control_throughput(params: &SchedulerParams) -> f64 {
    let n = 2_000;
    let tally = Tally::default();
    let mut mailbox = Mailbox::<i32>::new(params, 64);
    let tx = mailbox.producer();
    let h = mailbox.run(tally.clone());
    let t = Instant::now();
    for _ in 0..n {
        tx.send(Message::Control(())).unwrap();
    }
    tx.send_shutdown();
    h.join().unwrap();
    tally.control.load(Ordering::Relaxed) as f64 / t.elapsed().as_secs_f64()
}

fn measure_mixed_throughput(params: &SchedulerParams) -> f64 {
    let per = 1_500;
    let tally = Tally::default();
    let mut mailbox = Mailbox::<i32>::new(params, 512);
    let tx = mailbox.producer();
    let h = mailbox.run(tally.clone());
    let t = Instant::now();
    for i in 0..per {
        tx.send(Message::Data(i)).unwrap();
        tx.send(Message::Control(())).unwrap();
        tx.send(Message::Management(())).unwrap();
    }
    tx.send_shutdown();
    h.join().unwrap();
    let total = tally.data.load(Ordering::Relaxed)
        + tally.control.load(Ordering::Relaxed)
        + tally.management.load(Ordering::Relaxed);
    total as f64 / t.elapsed().as_secs_f64()
}

fn measure_fairness_under_flood(params: &SchedulerParams) -> f64 {
    let data_target = 100i32;
    let tally = Tally::default();
    let stop = Arc::new(AtomicBool::new(false));

    // Use multi-producer: one flooder + one data sender
    let mut mailbox = Mailbox::<i32>::new(params, 128);
    let flood_handle = mailbox.producer();
    let data_handle = mailbox.producer();

    let h = mailbox.run(tally.clone());

    let sf = stop.clone();
    let flooder = thread::spawn(move || {
        while !sf.load(Ordering::Relaxed) {
            flood_handle
                .send(Message::Control(()))
                .expect("benchmark message delivery failed");
        }
    });

    thread::sleep(Duration::from_millis(2));
    for i in 0..data_target {
        data_handle
            .send(Message::Data(i))
            .expect("benchmark message delivery failed");
    }
    thread::sleep(Duration::from_millis(15));

    stop.store(true, Ordering::Relaxed);
    flooder.join().unwrap();
    thread::sleep(Duration::from_millis(5));
    let processed = tally.data.load(Ordering::Relaxed);
    data_handle.send_shutdown();
    h.join().unwrap();
    processed as f64 / data_target as f64
}

/// Counts data and answers every control message.
struct ReplyUnderLoad {
    response_tx: mpsc::Sender<()>,
    data_count: Arc<AtomicUsize>,
}

impl Wiring for ReplyUnderLoad {
    type Out = Seen;
    fn flush(&mut self, seen: &mut Seen) -> Flush {
        match seen {
            Seen::Data => {
                self.data_count.fetch_add(1, Ordering::Relaxed);
                Flush::Done
            }
            Seen::Control => send_port(&mut Some(()), &self.response_tx),
            Seen::Management => Flush::Done,
        }
    }
}

fn measure_latency_under_load(params: &SchedulerParams) -> f64 {
    let (response_tx, response_rx) = mpsc::channel();
    let data_count = Arc::new(AtomicUsize::new(0));
    let stop = Arc::new(AtomicBool::new(false));

    // Two producers: data flooder + control prober
    let mut mailbox = Mailbox::<i32>::new(params, 256);
    let data_handle = mailbox.producer();
    let ctrl_handle = mailbox.producer();

    let h = mailbox.run(ReplyUnderLoad {
        response_tx,
        data_count,
    });

    let sf = stop.clone();
    let data_sender = thread::spawn(move || {
        let mut i = 0i32;
        while !sf.load(Ordering::Relaxed) {
            data_handle
                .send(Message::Data(i))
                .expect("benchmark message delivery failed");
            i = i.wrapping_add(1);
        }
    });

    thread::sleep(Duration::from_millis(5));

    // Warmup
    for _ in 0..5 {
        ctrl_handle.send(Message::Control(())).unwrap();
        response_rx.recv().unwrap();
    }

    let rounds = 30;
    let mut lats = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let t = Instant::now();
        ctrl_handle.send(Message::Control(())).unwrap();
        response_rx.recv().unwrap();
        lats.push(t.elapsed().as_nanos() as f64);
        thread::sleep(Duration::from_micros(100));
    }

    stop.store(true, Ordering::Relaxed);
    data_sender.join().unwrap();
    ctrl_handle.send_shutdown();
    h.join().unwrap();

    lats.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap());
    lats[lats.len() / 2]
}

fn measure_burst_recovery(params: &SchedulerParams) -> f64 {
    let (response_tx, response_rx) = mpsc::channel();

    let mut mailbox = Mailbox::<i32>::new(params, 512);
    let tx = mailbox.producer();
    let h = mailbox.run(Reply(response_tx));
    thread::sleep(Duration::from_millis(1));

    for _ in 0..10 {
        tx.send(Message::Control(())).unwrap();
        response_rx.recv().unwrap();
    }

    let trials = 10;
    let mut lats = Vec::with_capacity(trials);
    for trial in 0..trials {
        for i in 0..2000 {
            tx.send(Message::Data(i)).unwrap();
        }
        let t = Instant::now();
        tx.send(Message::Control(())).unwrap();
        response_rx.recv().unwrap();
        lats.push(t.elapsed().as_nanos() as f64);

        if trial < trials - 1 {
            thread::sleep(Duration::from_millis(10));
        }
    }

    tx.send_shutdown();
    h.join().unwrap();

    lats.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap());
    lats[lats.len() / 2]
}

// ═══════════════════════════════════════════════════════════════════════════
// Gaussian Process (same as bench_optimize.rs)
// ═══════════════════════════════════════════════════════════════════════════

struct GaussianProcess {
    xs: Vec<[f64; NDIM]>,
    ys: Vec<f64>,
    length_scales: [f64; NDIM],
    signal_var: f64,
    noise_var: f64,
    chol: Vec<f64>,
    alpha: Vec<f64>,
}

impl GaussianProcess {
    fn new() -> Self {
        let bounds = BOUNDS;
        let mut ls = [0.0; NDIM];
        for (i, (lo, hi)) in bounds.iter().enumerate() {
            ls[i] = (hi - lo) / 3.0;
        }
        Self {
            xs: Vec::new(),
            ys: Vec::new(),
            length_scales: ls,
            signal_var: 1.0,
            noise_var: 0.01,
            chol: Vec::new(),
            alpha: Vec::new(),
        }
    }

    fn kernel(&self, a: &[f64; NDIM], b: &[f64; NDIM]) -> f64 {
        let mut d = 0.0;
        for i in 0..NDIM {
            let x = (a[i] - b[i]) / self.length_scales[i];
            d += x * x;
        }
        self.signal_var * (-0.5 * d).exp()
    }

    fn observe(&mut self, x: [f64; NDIM], y: f64) {
        self.xs.push(x);
        self.ys.push(y);
        self.refit();
    }

    fn refit(&mut self) {
        let n = self.xs.len();
        let mut k = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..=i {
                let v = self.kernel(&self.xs[i], &self.xs[j]);
                k[i * n + j] = v;
                k[j * n + i] = v;
            }
            k[i * n + i] += self.noise_var;
        }

        let mut l = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..=i {
                let mut s = 0.0;
                for kk in 0..j {
                    s += l[i * n + kk] * l[j * n + kk];
                }
                l[i * n + j] = if i == j {
                    let d = k[i * n + i] - s;
                    if d > 0.0 { d.sqrt() } else { 1e-10 }
                } else {
                    (k[i * n + j] - s) / l[j * n + j]
                };
            }
        }

        let mut z = vec![0.0; n];
        for i in 0..n {
            let mut s = 0.0;
            for j in 0..i {
                s += l[i * n + j] * z[j];
            }
            z[i] = (self.ys[i] - s) / l[i * n + i];
        }

        let mut alpha_out = vec![0.0; n];
        for i in (0..n).rev() {
            let mut s = 0.0;
            for j in (i + 1)..n {
                s += l[j * n + i] * alpha_out[j];
            }
            alpha_out[i] = (z[i] - s) / l[i * n + i];
        }

        self.chol = l;
        self.alpha = alpha_out;
    }

    fn predict(&self, x: &[f64; NDIM]) -> (f64, f64) {
        let n = self.xs.len();
        if n == 0 {
            return (0.0, self.signal_var);
        }

        let mut ks = vec![0.0; n];
        for (k, xi) in ks.iter_mut().zip(self.xs.iter()) {
            *k = self.kernel(x, xi);
        }

        let mean: f64 = ks.iter().zip(self.alpha.iter()).map(|(a, b)| a * b).sum();

        let mut v = vec![0.0; n];
        for i in 0..n {
            let s: f64 = self.chol[i * n..i * n + i]
                .iter()
                .zip(v.iter())
                .map(|(c, vj)| c * vj)
                .sum();
            v[i] = (ks[i] - s) / self.chol[i * n + i];
        }
        let vsq: f64 = v.iter().map(|vi| vi * vi).sum();
        (mean, (self.signal_var - vsq).max(1e-10))
    }
}

fn expected_improvement(mean: f64, var: f64, f_best: f64) -> f64 {
    let sigma = var.sqrt();
    if sigma < 1e-12 {
        return 0.0;
    }
    let z = (f_best - mean) / sigma;
    let phi = (-0.5 * z * z).exp() / (2.0 * std::f64::consts::PI).sqrt();
    let big_phi = 0.5 * (1.0 + erf(z / std::f64::consts::SQRT_2));
    (f_best - mean) * big_phi + sigma * phi
}

fn erf(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * x);
    let poly = t
        * (0.254829592
            + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    sign * (1.0 - poly * (-x * x).exp())
}

// ═══════════════════════════════════════════════════════════════════════════
// PRNG + Latin Hypercube
// ═══════════════════════════════════════════════════════════════════════════

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn uniform_range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.uniform()
    }
}

fn latin_hypercube(n: usize, rng: &mut Rng) -> Vec<[f64; NDIM]> {
    let bounds = BOUNDS;
    let mut result = vec![[0.0; NDIM]; n];
    for dim in 0..NDIM {
        let (lo, hi) = bounds[dim];
        let mut perm: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            let j = (rng.next_u64() as usize) % (i + 1);
            perm.swap(i, j);
        }
        let step = (hi - lo) / n as f64;
        for (i, &pi) in perm.iter().enumerate() {
            result[i][dim] = lo + step * (pi as f64 + rng.uniform());
        }
    }
    result
}

// ═══════════════════════════════════════════════════════════════════════════
// Optimizer + comparison
// ═══════════════════════════════════════════════════════════════════════════

fn run_optimization() {
    let initial_samples = 15;
    let bo_iterations = 25;
    let acq_candidates = 300;

    println!("=== Bayesian Scheduler Optimization: SPSC-Sharded Backend ===\n");
    flush();

    // 1. Baseline: the shipped defaults through this mailbox
    println!("Measuring baseline (current defaults via SPSC channels)...");
    flush();
    let bp = SchedulerParams::default();
    let baseline = evaluate(&bp);
    let bc = cost(&baseline, &baseline, &bp);
    let bp_penalty = domain_penalty_multiplier(&bp);
    println!("Baseline measurements (SPSC):");
    print_measurements(&baseline);
    println!("Baseline domain penalty: {:.3}x", bp_penalty);
    println!("Baseline cost: {:.4}\n", bc);
    flush();

    let mut gp = GaussianProcess::new();
    let mut rng = Rng::new(42);
    let mut best_cost = bc;
    let mut best_params = bp;
    let mut best_meas = baseline.clone();

    gp.observe(to_vec(&bp), bc);

    // 2. LHS exploration
    println!("Phase 1: Latin Hypercube exploration ({initial_samples} samples)...");
    flush();
    let lhs = latin_hypercube(initial_samples, &mut rng);

    for (i, pt) in lhs.iter().enumerate() {
        let p = from_vec(pt);
        if p.min_backoff > p.max_backoff || p.jitter_min_pct + p.jitter_range_pct > 100 {
            continue;
        }
        let m = evaluate(&p);
        let c = cost(&m, &baseline, &p);
        let pen = domain_penalty_multiplier(&p);
        let tag = if c < best_cost { " *BEST*" } else { "" };
        println!(
            "  [{:2}/{initial_samples}] cost={c:.4} (penalty={pen:.2}x){tag}",
            i + 1
        );
        flush();
        if c < best_cost {
            best_cost = c;
            best_params = p;
            best_meas = m;
        }
        gp.observe(*pt, c);
    }

    println!("\nAfter exploration: best cost = {best_cost:.4}\n");
    flush();

    // 3. BO loop
    println!("Phase 2: Bayesian optimization ({bo_iterations} iterations)...");
    flush();
    let bounds = BOUNDS;

    for iter in 0..bo_iterations {
        let f_best = *gp
            .ys
            .iter()
            .min_by(|a, b| a.partial_cmp(b).unwrap())
            .unwrap();
        let mut best_ei = -1.0f64;
        let mut best_cand = [0.0; NDIM];

        for _ in 0..acq_candidates {
            let mut cand = [0.0; NDIM];
            for d in 0..NDIM {
                cand[d] = rng.uniform_range(bounds[d].0, bounds[d].1);
            }
            let (mu, var) = gp.predict(&cand);
            let ei = expected_improvement(mu, var, f_best);
            if ei > best_ei {
                best_ei = ei;
                best_cand = cand;
            }
        }

        let p = from_vec(&best_cand);
        if p.min_backoff > p.max_backoff || p.jitter_min_pct + p.jitter_range_pct > 100 {
            gp.observe(best_cand, best_cost * 2.0);
            continue;
        }

        let m = evaluate(&p);
        let c = cost(&m, &baseline, &p);
        let pen = domain_penalty_multiplier(&p);
        let tag = if c < best_cost { " *BEST*" } else { "" };
        println!(
            "  BO [{:2}/{bo_iterations}] cost={c:.4} (penalty={pen:.2}x) EI={best_ei:.6}{tag}",
            iter + 1
        );
        flush();
        if c < best_cost {
            best_cost = c;
            best_params = p;
            best_meas = m;
        }
        gp.observe(best_cand, c);
    }

    // 4. Report
    println!("\n{}", "=".repeat(60));
    println!("            SPSC OPTIMIZATION RESULTS");
    println!("{}\n", "=".repeat(60));

    println!("Baseline cost (defaults via SPSC):  {bc:.4}");
    println!("Optimized cost:                     {best_cost:.4}");
    println!(
        "Improvement:                        {:.1}%\n",
        (1.0 - best_cost / bc) * 100.0
    );

    println!("--- Baseline measurements (SPSC) ---");
    print_measurements(&baseline);
    println!("\n--- Optimized measurements (SPSC) ---");
    print_measurements(&best_meas);

    println!("\n--- Domain constraint analysis (optimized) ---");
    print_domain_analysis(&best_params);

    println!("\n--- Optimized parameters (for SPSC backend) ---");
    let v = to_vec(&best_params);
    let dv = to_vec(&bp);
    for (i, name) in NAMES.iter().enumerate() {
        let pct = if dv[i] > 0.0 {
            ((v[i] - dv[i]) / dv[i]) * 100.0
        } else {
            0.0
        };
        println!(
            "  {name:20} = {:>12.1}  (was {:>10.1}, {pct:+.1}%)",
            v[i], dv[i]
        );
    }

    println!("\n--- Copy-paste for SchedulerParams (SPSC) ---");
    println!("pub const SPSC_DEFAULT: Self = Self {{");
    println!(
        "    control_mgmt_buffer_size: {},",
        best_params.control_mgmt_buffer_size
    );
    println!("    control_burst: {},", best_params.control_burst);
    println!("    management_burst: {},", best_params.management_burst);
    println!("    data_burst: {},", best_params.data_burst);
    println!("    spin_attempts: {},", best_params.spin_attempts);
    println!("    yield_attempts: {},", best_params.yield_attempts);
    println!(
        "    min_backoff: Duration::from_micros({}),",
        best_params.min_backoff.as_micros()
    );
    println!(
        "    max_backoff: Duration::from_micros({}),",
        best_params.max_backoff.as_micros()
    );
    println!("    jitter_min_pct: {},", best_params.jitter_min_pct);
    println!("    jitter_range_pct: {},", best_params.jitter_range_pct);
    println!("}};");
    flush();
}

fn print_measurements(m: &Measurements) {
    println!("  Control latency:       {:>10.0} ns", m.control_latency_ns);
    println!(
        "  Management latency:    {:>10.0} ns",
        m.management_latency_ns
    );
    println!(
        "  Latency under load:    {:>10.0} ns",
        m.latency_under_load_ns
    );
    println!("  Burst recovery:        {:>10.0} ns", m.burst_recovery_ns);
    println!(
        "  Data throughput:       {:>10.0} msg/s",
        m.data_throughput_msgs_per_sec
    );
    println!(
        "  Control throughput:    {:>10.0} msg/s",
        m.control_throughput_msgs_per_sec
    );
    println!(
        "  Mixed throughput:      {:>10.0} msg/s",
        m.mixed_throughput_msgs_per_sec
    );
    println!(
        "  Fairness ratio:        {:>9.2}%",
        m.fairness_ratio * 100.0
    );
}

fn print_domain_analysis(params: &SchedulerParams) {
    let min_us = params.min_backoff.as_micros() as f64;
    let max_us = params.max_backoff.as_micros() as f64;

    let n_doublings = if min_us > 0.0 {
        (max_us / min_us).log2().ceil() as u32
    } else {
        0
    };
    let total_degradation_us = if min_us > 0.0 {
        min_us * (2.0f64.powi(n_doublings as i32 + 1) - 1.0)
    } else {
        0.0
    };
    let total_degradation_s = total_degradation_us / 1_000_000.0;

    println!("  Backoff cascade:");
    println!(
        "    min_backoff:           {:>10.0} us ({:.1} ms)",
        min_us,
        min_us / 1000.0
    );
    println!(
        "    max_backoff:           {:>10.0} us ({:.1} s)",
        max_us,
        max_us / 1_000_000.0
    );
    println!("    doublings to timeout:  {:>10}", n_doublings);
    println!("    total degradation:     {:>10.1} s", total_degradation_s);
    println!("    frames lost on 1st backoff: {:>5.1}", min_us / 6_450.0);

    let jitter_lo = params.jitter_min_pct;
    let jitter_hi = params.jitter_min_pct + params.jitter_range_pct;
    println!(
        "  Jitter window:           {}%-{}% of backoff",
        jitter_lo, jitter_hi
    );

    let ctrl_burst = params.control_burst;
    let mgmt_burst = params.management_burst;
    println!(
        "  Control buffer:          {} slots, {} msgs/wake",
        params.control_mgmt_buffer_size, ctrl_burst
    );
    println!("  Management burst:        {} msgs/wake", mgmt_burst);
    println!("  Data burst:              {} msgs/wake", params.data_burst);

    println!("  Penalties:");
    println!(
        "    frame_budget:          {:.3}",
        frame_budget_penalty(params)
    );
    println!(
        "    degradation_window:    {:.3}",
        degradation_window_penalty(params)
    );
    println!(
        "    jitter_effectiveness:  {:.3}",
        jitter_effectiveness_penalty(params)
    );
    println!(
        "    backpressure_delay:    {:.3}",
        backpressure_delay_penalty(params)
    );
    println!(
        "    TOTAL multiplier:      {:.3}x",
        domain_penalty_multiplier(params)
    );
}

fn main() {
    run_optimization();
}
