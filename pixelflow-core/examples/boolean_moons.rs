//! Packed GF(2) training for the pairwise head in "Rewrite rules are kernels".
//!
//! From the workspace root, with only Python's standard library for fixtures:
//! ```text
//! python3 -B scripts/boolean_moons_reference.py | cargo run --locked --release -p pixelflow-core --example boolean_moons
//! ```
//! The reference provides raw coordinates, labels and independent expected
//! outputs. Fits start at zero and use no reference weights or choices.
//! Each address in the resulting trace toggles one model bit. Replaying its
//! ordered XORs is the sparse model's forward pass on a fresh set of points.

use pixelflow_core::{
    Cost, DiscreteArgument, IndexRange, Int, Kernel, Lattice, Manifold, Word, WordParam, WordValues,
};
use std::hint::black_box;
use std::time::Instant;

const N: usize = 512;
const W: usize = N / 32;
const D: usize = 31;
const FLAG_ROWS: usize = 7; // loss + two planes of three key blocks
const INVALID: u32 = u32::MAX;
const BIAS: i32 = 2048; // signed projection magnitude <= 3 * N
type Move = [usize; 3]; // plane, row, column

fn k(i: usize) -> Kernel {
    Kernel::constant(i as f32)
}
fn table(x: usize, y: usize) -> WordParam {
    WordParam::new([x as u32, y as u32])
}
fn compile(b: Kernel<Word>, x: usize, y: usize) -> Manifold {
    pixelflow_core::Lattice::new([x as u32, y as u32]).compile(&b.into_kernel())
}
fn run<const LEN: usize>(m: &Manifold, inputs: &[DiscreteArgument], width: usize) -> [u32; LEN] {
    assert_eq!(LEN % width, 0);
    let mut result = [0; LEN];
    Lattice::from_buffer(IndexRange::new(0, 0, width, LEN / width), &mut result)
        .collapse(&m.with_inputs(inputs));
    result
}
fn at(p: WordParam, i: usize, j: usize) -> Kernel<Word> {
    p.at(&k(i), &k(j))
}
fn index(bits: Kernel<Word>) -> Kernel {
    bits.int().to_real()
}
fn inv(a: &Kernel<Word>) -> Kernel<Word> {
    a.xor(&Kernel::<Word>::word(u32::MAX))
}

// A byte packs X in the low nibble and Y in the high nibble. Each
// interval's table maps a nibble to its indicator. Pack eight such
// results per byte so one output word spans 32 examples.
fn interval_table() -> Vec<u32> {
    (1..=D)
        .flat_map(|node| {
            (0..4).map(move |w| {
                let members = std::array::from_fn(|b| {
                    let mut leaf = 16 + 4 * w + b;
                    while leaf > node {
                        leaf >>= 1;
                    }
                    u8::from(leaf == node)
                });
                u32::from_le_bytes(members)
            })
        })
        .collect()
}
fn encoder(points: WordParam) -> Manifold {
    let split = table(4, D);
    let y = Kernel::y();
    let upper = y.ge(&k(D));
    let row = upper.select(y.sub(&k(D)), y.clone());
    let word = (0..8)
        .map(|shift| {
            let xy = points.at(&Kernel::x(), &k(shift));
            let nibble = upper.select(&xy.shr(4), &xy);
            split.lookup(&row, &nibble).shl(shift as u32)
        })
        .reduce(|a, b| a.or(&b))
        .unwrap();
    pixelflow_core::Lattice::new([W as u32, (D * 2) as u32]).compile(&split.capture(word.into_kernel(), &interval_table()))
}

// Forward evaluation is incremental. Scores are four bit planes.
// Since a trained entry is toggled, its change is q_i AND k_j.
fn forward(features: WordParam, state: WordParam, edit: WordParam) -> Manifold {
    let x = Kernel::x();
    let y = Kernel::y();
    let q = features.at(&x, &index(at(edit, 0, 0)));
    let key = features.at(&x, &index(at(edit, 1, 0)));
    let enabled = edit.at(&y.add(&k(2)), &k(0));
    let changed = q.and(&key).and(&enabled);
    compile(state.at(&x, &y).xor(&changed), W, 4)
}

// The two candidates exchange roles under label one. Compute the
// joint response as packed masks. Rows are error, then exclusive 0,
// exclusive 1 and shared for each score plane. For the high plane the
// lower comparison is tail. For the low plane the higher bits must tie.
fn backward(state: WordParam, labels: WordParam) -> Manifold {
    let x = Kernel::x();
    let y = Kernel::y();
    let label = labels.at(&x, &k(0));
    let ordered = |p| {
        let a = state.at(&x, &k(2 * p));
        let b = state.at(&x, &k(2 * p + 1));
        let swap = label.and(&a.xor(&b));
        (a.xor(&swap), b.xor(&swap))
    };
    let (al, bl) = ordered(0usize);
    let (ah, bh) = ordered(1usize);
    let tied = inv(&ah.xor(&bh));
    let tail = inv(&al).and(&bl);
    let err = inv(&inv(&ah).and(&bh).xor(&tied.and(&tail)));
    let high = y.ge(&k(4));
    let h = high.select(&Kernel::<Word>::word(u32::MAX), &tied);
    let u = high.select(&bh.xor(&tail), &bl).and(&h);
    let v = high.select(&inv(&ah.xor(&tail)), &inv(&al)).and(&h);
    let delta = u.xor(&v);
    let swap = label.and(&delta);
    let block = high.select(y.sub(&k(3)), y.clone());
    let exclusive = Kernel::select(&block.lt(&k(2)), &u.xor(&swap), &v.xor(&swap));
    let response = Kernel::select(&block.lt(&k(3)), &exclusive, &delta.xor(&h));
    compile(Kernel::select(&y.lt(&k(1)), &err, &response), W, FLAG_ROWS)
}

// One column of a projection for a single score plane and key block.
// The second call conditions on the first call's winning intervals.
// Pack (number fixed, number affected) in fields of 12 bits. Adding
// across all three blocks cannot carry into the next field.
fn tally(mask: &Kernel<Word>, error: &Kernel<Word>) -> Int {
    mask.popcount()
        .add(&mask.and(error).popcount().bits().shl(12).int())
}
fn votes(
    features: WordParam,
    transposed: WordParam,
    flags: WordParam,
    route: WordParam,
) -> Manifold {
    let x = Kernel::x();
    let y = Kernel::y();
    let axis = index(route.at(&k(0), &y));
    let flag = index(route.at(&k(1), &y));
    let condition = index(route.at(&k(2), &y));
    let total = Int::sum_over(0..W as u32, |i| {
        let subset = features.at(i, &condition).and(&flags.at(i, &flag));
        let support = transposed.at(&x, &i.add(&axis)).and(&subset);
        tally(&support, &flags.at(i, &k(0)))
    });
    compile(total.bits(), D, 12)
}
fn rank(t: Kernel<Word>, id: &Kernel<Word>) -> Cost {
    let n = t.and(&Kernel::<Word>::word(4095)).int();
    let missing = n.sub(&Int::constant(1)).sar(31).bits();
    let cost = Int::constant(BIAS).add(&n).sub(&t.shr(12).shl(1).int());
    cost.bits().shl(8).or(id).or(&missing).cost()
}
// Two row maxima (summed over the three key blocks) and six column
// maxima, each tie-broken by the lowest feature index.
fn peaks(totals: WordParam) -> Manifold {
    let x = Kernel::x().floor();
    let base = x.mul(&k(3));
    let best = Cost::min_over(0..D as u32, |i| {
        let all = totals
            .at(i, &base)
            .int()
            .add(&totals.at(i, &base.add(&k(1))).int())
            .add(&totals.at(i, &base.add(&k(2))).int());
        let sole = totals.at(i, &x.add(&k(4)));
        rank(
            Kernel::select(&x.lt(&k(2)), &all.bits(), &sole),
            &i.trunc_to_int(),
        )
    });
    compile(best.bits(), 8, 1)
}
fn correction(features: WordParam, flags: WordParam, edit: WordParam) -> Manifold {
    let q = index(at(edit, 0, 0));
    let krow = index(at(edit, 1, 0));
    let flag = index(at(edit, 2, 0));
    let total = Int::sum_over(0..W as u32, |i| {
        let mask = features
            .at(i, &q)
            .and(&features.at(i, &krow))
            .and(&flags.at(i, &flag));
        tally(&mask, &flags.at(i, &k(0)))
    });
    compile(rank(total.bits(), &Kernel::<Word>::word(0)).bits(), 1, 1)
}

struct Engine {
    points: WordParam,
    features: WordParam,
    transposed: WordParam,
    labels: WordParam,
    state: WordParam,
    flags: WordParam,
    edit: WordParam,
    route: WordParam,
    totals: WordParam,
    encode: Manifold,
    advance: Manifold,
    reverse: Manifold,
    counts: Manifold,
    reduce: Manifold,
    single: Manifold,
    open: WordValues,
    loss: Manifold,
    accuracy: Manifold,
}
struct Data {
    input: [u8; N],
    labels: WordValues,
    masks: WordValues,
    by_interval: WordValues,
}

fn routes(selected: Option<&[u32; 8]>) -> WordValues {
    let mut routing = [0; 36];
    for j in 0..12 {
        let flag = j % 6;
        let p = flag / 3;
        let gate = match selected {
            None => 0,
            Some(w) if j < 6 => {
                let (id, b) = column(w, p);
                if id == INVALID || b != flag % 3 {
                    2 * D
                } else {
                    D + (id as usize & 255)
                }
            }
            Some(w) => {
                if w[p] == INVALID {
                    2 * D
                } else {
                    w[p] as usize & 255
                }
            }
        };
        routing[j * 3..j * 3 + 3].copy_from_slice(&[
            if j < 6 { 0 } else { W as u32 },
            1 + flag as u32,
            gate as u32,
        ]);
    }
    WordValues::new(&routing)
}
fn column(w: &[u32; 8], p: usize) -> (u32, usize) {
    (0..3)
        .map(|b| (w[2 + p * 3 + b], b))
        .min_by_key(|&(v, b)| (v >> 8, b))
        .unwrap()
}

impl Engine {
    fn compile() -> Self {
        let points = table(W, 8);
        let features = table(W, 2 * D + 1);
        let transposed = table(D, 2 * W);
        let labels = table(W, 1);
        let state = table(W, 4);
        let flags = table(W, FLAG_ROWS);
        let edit = table(6, 1);
        let route = table(3, 12);
        let totals = table(D, 12);
        Self {
            points,
            features,
            transposed,
            labels,
            state,
            flags,
            edit,
            route,
            totals,
            encode: encoder(points),
            advance: forward(features, state, edit),
            reverse: backward(state, labels),
            counts: votes(features, transposed, flags, route),
            reduce: peaks(totals),
            single: correction(features, flags, edit),
            open: routes(None),
            loss: compile(
                Int::sum_over(0..W as u32, |i| flags.at(i, &k(0)).popcount()).bits(),
                1,
                1,
            ),
            accuracy: compile(
                Int::sum_over(0..W as u32, |i| {
                    let a = state.at(i, &k(2));
                    let b = state.at(i, &k(3));
                    let hi = a.and(&inv(&b));
                    let lo = state.at(i, &k(0)).and(&inv(&state.at(i, &k(1))));
                    let class = hi.xor(&inv(&a.xor(&b)).and(&lo));
                    inv(&class.xor(&labels.at(i, &k(0)))).popcount()
                })
                .bits(),
                1,
                1,
            ),
        }
    }

    fn prepare(&self, points: &Points) -> Data {
        let mut gold = [0; W];
        let input = std::array::from_fn(|i| {
            let [x, y, label] = points[i];
            assert!(
                (-150..250).contains(&x) && (-110..160).contains(&y) && (0..2).contains(&label)
            );
            gold[i / 32] |= (label as u32) << (i % 32);
            let u = (x + 150) * 16 / 400;
            let v = (y + 110) * 16 / 270;
            (u + 16 * v) as u8
        });
        let bytes: [u32; 8 * W] = std::array::from_fn(|i| {
            u32::from_le_bytes(std::array::from_fn(|lane| {
                input[(i % W) * 32 + lane * 8 + i / W]
            }))
        });
        let masks = run::<{ 2 * D * W }>(
            &self.encode,
            &[self.points.snapshot(&WordValues::new(&bytes))],
            W,
        );
        let mut padded = [0; (2 * D + 1) * W];
        padded[..2 * D * W].copy_from_slice(&masks);
        // The same masks are indexed by example packet for the
        // forward update and by feature index for the vote reduction.
        let by_interval: [u32; 2 * W * D] = std::array::from_fn(|i| {
            let axis = i / (D * W);
            masks[(axis * D + i % D) * W + (i / D) % W]
        });
        Data {
            input,
            labels: WordValues::new(&gold),
            masks: WordValues::new(&padded),
            by_interval: WordValues::new(&by_interval),
        }
    }

    fn apply(&self, data: &Data, state: &WordValues, [p, i, j]: Move) -> [u32; 4 * W] {
        let mut edit = [0; 6];
        edit[0] = i as u32;
        edit[1] = (D + j % D) as u32;
        for class in 0..2 {
            if j / D == class || j / D == 2 {
                edit[2 + 2 * p + class] = u32::MAX;
            }
        }
        run::<{ 4 * W }>(
            &self.advance,
            &[
                self.features.snapshot(&data.masks),
                self.state.snapshot(state),
                self.edit.snapshot(&WordValues::new(&edit)),
            ],
            W,
        )
    }

    fn project(&self, data: &Data, flags: &WordValues, route: &WordValues) -> [u32; 8] {
        let counts = run::<{ 12 * D }>(
            &self.counts,
            &[
                self.features.snapshot(&data.masks),
                self.transposed.snapshot(&data.by_interval),
                self.flags.snapshot(flags),
                self.route.snapshot(route),
            ],
            D,
        );
        run::<8>(
            &self.reduce,
            &[self.totals.snapshot(&WordValues::new(&counts))],
            8,
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Step {
    loss: u32,
    gain: u32,
    address: Move,
    source: &'static str,
}
impl Step {
    fn consider(&mut self, key: u32, address: Move, source: &'static str) {
        let gain = (BIAS as u32).saturating_sub(key >> 8);
        if gain > self.gain {
            self.gain = gain;
            self.address = address;
            self.source = source;
        }
    }
}

impl Engine {
    fn decide(&self, d: &Data, state: &WordValues) -> Step {
        let masks = run::<{ FLAG_ROWS * W }>(
            &self.reverse,
            &[self.state.snapshot(state), self.labels.snapshot(&d.labels)],
            W,
        );
        let flags = WordValues::new(&masks);
        let [loss] = run::<1>(&self.loss, &[self.flags.snapshot(&flags)], 1);
        let mut best = Step {
            loss,
            gain: 0,
            address: [0; 3],
            source: "stop",
        };
        if loss == 0 {
            return best;
        }
        let first = self.project(d, &flags, &self.open);
        let second = self.project(d, &flags, &routes(Some(&first)));
        for p in 0..2 {
            let (col, b) = column(&second, p);
            best.consider(
                col,
                [p, first[p] as usize & 255, D * b + (col as usize & 255)],
                "projection",
            );
            let (prior, group) = column(&first, p);
            best.consider(
                second[p],
                [
                    p,
                    second[p] as usize & 255,
                    D * group + (prior as usize & 255),
                ],
                "projection",
            );
        }
        if best.gain > 0 {
            return best;
        }
        // Resolve the first sensitive error in the same order as the
        // reference. Deepest memberships are the two leaves.
        for p in 0..2 {
            for w in 0..W {
                let group = |j: usize| masks[(1 + 3 * p + j) * W + w];
                let remaining = masks[w] & (group(0) | group(1) | group(2));
                if remaining != 0 {
                    let b = remaining.trailing_zeros();
                    let key = (0..3)
                        .rev()
                        .find(|&j| group(j) & (1 << b) != 0)
                        .expect("sensitive key");
                    let xy = d.input[w * 32 + b as usize];
                    let i = 15 + usize::from(xy & 15);
                    let j = 15 + usize::from(xy >> 4);
                    let selector = [i as u32, (D + j) as u32, (1 + p * 3 + key) as u32, 0, 0, 0];
                    let [rank] = run::<1>(
                        &self.single,
                        &[
                            self.features.snapshot(&d.masks),
                            self.flags.snapshot(&flags),
                            self.edit.snapshot(&WordValues::new(&selector)),
                        ],
                        1,
                    );
                    best.consider(rank, [p, i, key * D + j], "mistake");
                    return best;
                }
            }
        }
        best
    }
    fn fit(&self, d: &Data) -> Vec<Step> {
        let mut state = WordValues::new(&[0; W * 4]);
        let mut trace = Vec::with_capacity(24);
        let mut expected = N as u32;
        loop {
            let step = self.decide(d, &state);
            assert_eq!(
                step.loss,
                expected,
                "incorrect projected gain at step {}",
                trace.len()
            );
            trace.push(step);
            if step.gain == 0 {
                return trace;
            }
            expected = step
                .loss
                .checked_sub(step.gain)
                .expect("gain exceeds errors");
            state = WordValues::new(&self.apply(d, &state, step.address));
        }
    }
}

type Points = [[i32; 3]; N];
struct Trial {
    split: String,
    seed: usize,
    reference: Vec<Step>,
    train: Points,
    test: [Points; 2],
    scores: [[u32; 4 * W]; 2],
}
fn fixtures(raw: &str) -> Vec<Trial> {
    let mut it = raw.split_whitespace();
    let mut trials = Vec::new();
    macro_rules! number {
        ($t:ty) => {
            it.next()
                .expect("truncated reference")
                .parse::<$t>()
                .expect("malformed number")
        };
    }
    while let Some(split) = it.next() {
        assert!(matches!(split, "points" | "cells"));
        let seed = number!(usize);
        let reference = (0..number!(usize))
            .map(|_| Step {
                loss: number!(u32),
                gain: number!(u32),
                address: std::array::from_fn(|_| number!(usize)),
                source: match it.next().expect("missing source") {
                    "stop" => "stop",
                    "projection" => "projection",
                    "mistake" => "mistake",
                    other => panic!("unknown source {other}"),
                },
            })
            .collect();
        let mut points = || std::array::from_fn(|_| std::array::from_fn(|_| number!(i32)));
        let train = points();
        let test = std::array::from_fn(|_| points());
        let scores = std::array::from_fn(|_| {
            let mut planes = [0; 4 * W];
            for i in 0..N {
                for c in 0..2 {
                    let z = number!(u32);
                    assert!(z < 4);
                    for p in 0..2 {
                        planes[(p * 2 + c) * W + i / 32] |= ((z >> p) & 1) << (i % 32);
                    }
                }
            }
            planes
        });
        trials.push(Trial {
            split: split.to_owned(),
            seed,
            reference,
            train,
            test,
            scores,
        });
    }
    assert_eq!(
        trials.len(),
        10,
        "pipe scripts/boolean_moons_reference.py to this example"
    );
    trials
}

fn verify(e: &Engine, t: &Trial, fit: &[Step]) -> u32 {
    assert_eq!(fit, t.reference, "{} seed {}", t.split, t.seed);
    let mut hits = 0;
    for (points, expected) in t.test.iter().zip(&t.scores) {
        let data = e.prepare(points);
        let mut state = [0; 4 * W];
        for step in fit.iter().filter(|s| s.gain > 0) {
            state = e.apply(&data, &WordValues::new(&state), step.address);
        }
        assert_eq!(
            &state, expected,
            "held-out score mismatch, {} {}",
            t.split, t.seed
        );
        hits += run::<1>(
            &e.accuracy,
            &[
                e.state.snapshot(&WordValues::new(&state)),
                e.labels.snapshot(&data.labels),
            ],
            1,
        )[0];
    }
    hits
}

// All two-bit score pairs and both label orders fit in a single word.
// Perturb comparator ports here, never candidate weights.
fn check_response(e: &Engine) {
    let state: [u32; 4 * W] = std::array::from_fn(|i| {
        let bit = [0, 2, 1, 3][i / W];
        (0..32).fold(0, |v, n| v | (((n >> bit) & 1) << n))
    });
    let labels = WordValues::new(&[0xffff0000; W]);
    let actual = run::<{ FLAG_ROWS * W }>(
        &e.reverse,
        &[
            e.state.snapshot(&WordValues::new(&state)),
            e.labels.snapshot(&labels),
        ],
        W,
    );
    for n in 0..32 {
        let error = |a: u32, b: u32| u32::from(if n < 16 { a >= b } else { b >= a });
        let (a, b) = (n & 3, (n >> 2) & 3);
        let old = error(a, b);
        assert_eq!((actual[0] >> n) & 1, old);
        for p in 0..2 {
            for (c, (left, right)) in [(1, 0), (0, 1), (1, 1)].into_iter().enumerate() {
                let new = error(a ^ (left << p), b ^ (right << p));
                assert_eq!(
                    (actual[(1 + p * 3 + c) * W] >> n) & 1,
                    old ^ new,
                    "pair {n} plane {p} block {c}"
                );
            }
        }
    }
}

fn report(name: &str, samples: &mut [u64]) {
    samples.sort_unstable();
    let percentile = |p: usize| samples[(p * samples.len()).div_ceil(100) - 1];
    println!(
        "{name} n={} p50_ns={} p95_ns={}",
        samples.len(),
        percentile(50),
        percentile(95)
    );
}

fn main() {
    let raw = std::io::read_to_string(std::io::stdin()).expect("read reference");
    let trials = fixtures(&raw);
    let start = Instant::now();
    let e = Engine::compile();
    println!("compile_ns={}", start.elapsed().as_nanos());
    check_response(&e);
    let mut dataset = Vec::new();
    for t in &trials {
        let d = e.prepare(&t.train);
        let trace = e.fit(&d);
        let hits = verify(&e, t, &trace);
        println!(
            "{} {}: {} updates, {hits}/1024",
            t.split,
            t.seed,
            trace.len() - 1
        );
        dataset.push(d);
    }

    // Interleave the two conditions. Every measurement is a fresh
    // zero-to-stop fit. Validation is outside both timed sections.
    const ROUNDS: usize = 201;
    let mut fits = vec![vec![Vec::with_capacity(ROUNDS); trials.len()]; 2];
    for turn in 0..ROUNDS {
        for offset in 0..trials.len() {
            let i = (turn + offset) % trials.len();
            for mode in [turn % 2, 1 - turn % 2] {
                let start = Instant::now();
                let trace = if mode == 0 {
                    e.fit(black_box(&dataset[i]))
                } else {
                    e.fit(&e.prepare(black_box(&trials[i].train)))
                };
                let elapsed = start.elapsed().as_nanos() as u64;
                assert_eq!(black_box(&trace), &trials[i].reference);
                fits[mode][i].push(elapsed);
            }
        }
    }
    for (name, by_trial) in ["prepared", "with_encoding"]
        .into_iter()
        .zip(fits.iter_mut())
    {
        for ((trial, measurements), i) in trials.iter().zip(by_trial.iter_mut()).zip(0..) {
            report(
                &format!("{name} {} {} run={i}", trial.split, trial.seed),
                measurements,
            );
        }
        report(name, &mut by_trial.concat());
    }
}
