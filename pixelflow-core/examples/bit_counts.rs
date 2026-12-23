//! What a bit count costs. Each kernel is checked against scalar Rust before
//! it is timed.
//!
//! The target is the process's, so one form of the count is compared with
//! another by running this once under each:
//!
//! ```text
//! for t in avx2 avx512 avx512+vpopcntdq; do
//!   PIXELFLOW_ISA=$t cargo run --release -p pixelflow-core --example bit_counts
//! done
//! ```

use std::hint::black_box;
use std::time::Instant;

use pixelflow_core::{Bits, Int, Kernel, Manifold, PlaneRegion, WordParam};

const WIDTH: usize = 512;
const HEIGHT: usize = 8;
/// Counts each lane sums outside a fold: enough that they, and not the call
/// and the copy out, are the time.
const SUMMED: u32 = 16;
/// Terms of the fold: past what the optimizer unrolls.
const TERMS: u32 = 64;
const SAMPLES: usize = 41;
/// Collapses in one sample: about a tenth of a millisecond or more.
const CALLS: u32 = 16;

const SPREAD: u32 = 0x9e37_79b1;

/// A kernel, with the scalar answer at `(x, y)`.
struct Case<'a> {
    name: &'static str,
    /// Counts in each lane.
    counts: u32,
    kernel: Int,
    expected: &'a dyn Fn(u32, u32) -> u32,
}

fn main() {
    // An operand made of the coordinates, so no read of an input is timed.
    let odd = Int::constant(SPREAD as i32);
    let x = Kernel::x().trunc_to_int().int().mul(&odd).bits();
    let x = x.xor(&Kernel::y().trunc_to_int());
    let x_at = |x: u32, y: u32| x.wrapping_mul(SPREAD) ^ y;

    let words: Vec<u32> = (1..=TERMS).map(|i| i.wrapping_mul(SPREAD)).collect();
    let table = WordParam::new([TERMS, 1]);
    let word = |k: &Kernel| table.at(k, &Kernel::constant(0.0));

    let summed =
        |term: fn(&Bits) -> Int| (1..SUMMED).fold(term(&x), |sum, i| sum.add(&term(&x.shr(i))));
    let scalar = |x: u32, term: fn(u32) -> u32| {
        (0..SUMMED).fold(0u32, |sum, i| sum.wrapping_add(term(x >> i)))
    };

    println!("target {}", pixelflow_codegen::isa::target_name());
    println!("kernel          ns per 1000 lane counts");
    for case in [
        Case {
            name: "none",
            counts: SUMMED,
            kernel: summed(|x| x.clone().int()),
            expected: &|i, y| scalar(x_at(i, y), |x| x),
        },
        Case {
            name: "summed",
            counts: SUMMED,
            kernel: summed(Bits::popcount),
            expected: &|i, y| scalar(x_at(i, y), u32::count_ones),
        },
        Case {
            name: "fold, none",
            counts: TERMS,
            kernel: Int::sum_over(0..TERMS, |k| word(k).xor(&x).int()),
            expected: &|i, y| {
                let sum = |sum: u32, w: &u32| sum.wrapping_add(w ^ x_at(i, y));
                words.iter().fold(0, sum)
            },
        },
        Case {
            name: "fold, distance",
            counts: TERMS,
            kernel: Int::sum_over(0..TERMS, |k| word(k).xor(&x).popcount()),
            expected: &|i, y| words.iter().map(|w| (w ^ x_at(i, y)).count_ones()).sum(),
        },
    ] {
        let kernel = table.capture(case.kernel.bits().into_kernel(), &words);
        let manifold = Manifold::compile(&kernel, [WIDTH as u32, HEIGHT as u32]);
        let mut out = vec![0u32; WIDTH * HEIGHT];
        let collapse = |out: &mut Vec<u32>| {
            manifold.collapse_int_rows(PlaneRegion::rows(WIDTH, 0, HEIGHT), out, WIDTH);
        };
        collapse(&mut out);
        for (i, &got) in out.iter().enumerate() {
            let (i, y) = ((i % WIDTH) as u32, (i / WIDTH) as u32);
            assert_eq!(got, (case.expected)(i, y), "{}, ({i}, {y})", case.name);
        }
        let mut samples: Vec<f64> = (0..SAMPLES)
            .map(|_| {
                let start = Instant::now();
                for _ in 0..CALLS {
                    collapse(black_box(&mut out));
                }
                start.elapsed().as_secs_f64() * 1e9
            })
            .collect();
        samples.sort_by(f64::total_cmp);
        let counts = f64::from(CALLS * case.counts) * (WIDTH * HEIGHT) as f64;
        println!(
            "{:<15} {:8.1}",
            case.name,
            1000.0 * samples[SAMPLES / 2] / counts
        );
    }
}
