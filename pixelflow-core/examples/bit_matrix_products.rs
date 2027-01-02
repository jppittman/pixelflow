//! What a bit matrix product costs, by rule and by how often the matrix
//! changes. Each kernel is checked against scalar Rust before it is timed.
//!
//! The target is the process's, so one form of the product is compared with
//! another by running this once under each:
//!
//! ```text
//! for t in avx2 avx2+gfni avx512 avx512+gfni; do
//!   PIXELFLOW_ISA=$t cargo run --release -p pixelflow-core --example bit_matrix_products
//! done
//! ```

use std::hint::black_box;
use std::time::Instant;

use pixelflow_core::{BitMatrix, IndexRange, Int, Kernel, Lattice, Word, WordParam};

const WIDTH: usize = 512;
const HEIGHT: usize = 8;
/// Terms of the fold whose matrix changes with its index: past what the
/// optimizer unrolls, so the matrix is made ready inside the loop.
const TERMS: u32 = 64;
/// Products each lane joins where the matrix does not change with a fold's
/// index: enough that they, and not the call and the copy out, are the time.
const JOINED: u32 = 16;
const SAMPLES: usize = 41;
/// Collapses in one sample: about a tenth of a millisecond or more.
const CALLS: u32 = 16;

type Rule = (
    fn(&BitMatrix, &Kernel<Word>) -> Kernel<Word>,
    fn(std::ops::Range<u32>, &dyn Fn(&Kernel) -> Kernel<Word>) -> Kernel<Word>,
    fn(u32, u32) -> u32,
);

const RULES: [(&str, Rule); 2] = [
    (
        "xor",
        (
            BitMatrix::xor_of_ands,
            |range, body| Kernel::<Word>::xor_over(range, body),
            |a, b| a ^ b,
        ),
    ),
    (
        "or",
        (
            BitMatrix::or_of_ands,
            |range, body| Kernel::<Word>::or_over(range, body),
            |a, b| a | b,
        ),
    ),
];

const SPREAD: u32 = 0x9e37_79b1;
const FLIP: u32 = 0x5bd1_e995;

/// Each byte of `x` through the matrix `m`, a bit at a time.
fn through(m: [u32; 2], x: u32, join: fn(u32, u32) -> u32) -> u32 {
    (0..32).fold(0, |y, column| {
        let (byte, c) = (column / 8, column % 8);
        let picked = (x >> column & 1) * (m[c / 4] >> (8 * (c % 4)) & 0xff);
        join(y, picked << (8 * byte))
    })
}

/// How the kernel at `(x, y)` gets its matrix, with the scalar answer.
struct Case {
    name: &'static str,
    /// Products in each lane.
    products: u32,
    kernel: Kernel<Word>,
    expected: Box<dyn Fn(u32, u32) -> u32>,
}

fn main() {
    let words: Vec<u32> = (1..=2 * TERMS)
        .map(|i| i.wrapping_mul(SPREAD).rotate_left(i % 31) ^ FLIP)
        .collect();
    let table = WordParam::new([2, TERMS]);
    let row =
        |k: &Kernel| BitMatrix::from_words([0.0, 1.0].map(|w| table.at(&Kernel::constant(w), k)));

    // An operand made of the coordinates, so no read of an input is timed.
    let odd = Int::constant(SPREAD as i32);
    let x = Kernel::x().trunc_to_int().int().mul(&odd).bits();
    let x = x.xor(&Kernel::y().trunc_to_int());
    let x_at = |x: u32, y: u32| x.wrapping_mul(SPREAD) ^ y;

    println!("rule  matrix          ns per 1000 lane products");
    for (rule, (product, over, join)) in RULES {
        let at = {
            let words = words.clone();
            move |k: u32| [words[2 * k as usize], words[2 * k as usize + 1]]
        };
        let (by_row, by_term, fixed) = (at.clone(), at.clone(), at);
        // The operand shifted by each count, through `term`, joined.
        let joined = |term: &dyn Fn(Kernel<Word>) -> Kernel<Word>| {
            (1..JOINED).fold(term(x.clone()), |sum, i| {
                let next = term(x.shr(i));
                if rule == "xor" {
                    sum.xor(&next)
                } else {
                    sum.or(&next)
                }
            })
        };
        let scalar = move |x: u32, term: &dyn Fn(u32) -> u32| {
            (0..JOINED).map(|i| term(x >> i)).fold(0, join)
        };
        let cases = [
            Case {
                name: "none",
                products: JOINED,
                kernel: joined(&|x| x),
                expected: Box::new(move |i, y| scalar(x_at(i, y), &|x| x)),
            },
            Case {
                name: "one per call",
                products: JOINED,
                kernel: joined(&|x| product(&row(&Kernel::constant(3.0)), &x)),
                expected: Box::new(move |i, y| scalar(x_at(i, y), &|x| through(fixed(3), x, join))),
            },
            Case {
                name: "one per row",
                products: JOINED,
                kernel: joined(&|x| product(&row(&Kernel::y()), &x)),
                expected: Box::new(move |i, y| {
                    scalar(x_at(i, y), &|x| through(by_row(y), x, join))
                }),
            },
            Case {
                name: "one per term",
                products: TERMS,
                kernel: over(0..TERMS, &|k| product(&row(k), &x)),
                expected: Box::new(move |i, y| {
                    (0..TERMS)
                        .map(|k| through(by_term(k), x_at(i, y), join))
                        .fold(0, join)
                }),
            },
            Case {
                name: "one per lane",
                products: JOINED,
                kernel: joined(&|x| {
                    let own =
                        BitMatrix::from_words([x.clone(), x.xor(&Kernel::<Word>::word(FLIP))]);
                    product(&own, &x)
                }),
                expected: Box::new(move |i, y| {
                    scalar(x_at(i, y), &|x| through([x, x ^ FLIP], x, join))
                }),
            },
        ];
        for case in cases {
            let kernel = table.capture(case.kernel.into_kernel(), &words);
            let manifold = pixelflow_core::Lattice::new([WIDTH as u32, HEIGHT as u32]).compile(&kernel);
            let mut out = vec![0u32; WIDTH * HEIGHT];
            let collapse = |out: &mut Vec<u32>| {
                Lattice::from_buffer(IndexRange::new(0, 0, WIDTH, HEIGHT), out).collapse(&manifold);
            };
            collapse(&mut out);
            for (i, &got) in out.iter().enumerate() {
                let (i, y) = ((i % WIDTH) as u32, (i / WIDTH) as u32);
                assert_eq!(
                    got,
                    (case.expected)(i, y),
                    "{rule}, {}, ({i}, {y})",
                    case.name
                );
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
            let products = f64::from(CALLS * case.products) * (WIDTH * HEIGHT) as f64;
            println!(
                "{rule:<5} {:<15} {:8.1}",
                case.name,
                1000.0 * samples[SAMPLES / 2] / products
            );
        }
    }
}
