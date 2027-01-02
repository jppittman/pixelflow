//! Words, tables of words, the word folds and bit matrices, against scalar Rust.
//!
//! Every test states its answer as the scalar computation a reader would
//! write by hand, and compares every bit: the word domain is exact on every
//! target, so there is no tolerance anywhere in this file.

use pixelflow_core::{
    BitMatrix, Cost, IndexRange, Int, Kernel, Lattice, Manifold, Word, WordParam, WordValues,
};

/// A small deterministic generator: xorshift32.
struct Words(u32);

impl Words {
    fn next(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.0 = x;
        x
    }

    fn take(&mut self, n: usize) -> Vec<u32> {
        (0..n).map(|_| self.next()).collect()
    }
}

/// `kernel`'s words over a `[width, rows]` lattice, row-major.
fn words_of(manifold: &Manifold) -> Vec<u32> {
    let [width, rows] = manifold.extent().map(|e| e as usize);
    let mut out = vec![0; width * rows];
    Lattice::from_buffer(IndexRange::new(0, 0, width, rows), &mut out).collapse(manifold);
    out
}

/// Byte `j` of a lookup row of four words, as `Kernel::<Word>::lookup` defines it.
fn row_byte(row: &[u32], j: u32) -> u32 {
    row[(j / 4) as usize] >> (8 * (j % 4)) & 0xff
}

/// `Kernel::<Word>::lookup`'s meaning, written out: each byte of `x` through row
/// `row` (floored and clamped) of `table`.
fn lookup(table: &[u32], row: f32, x: u32) -> u32 {
    let rows = table.len() / 4;
    let r = (row.floor().max(0.0) as usize).min(rows - 1);
    let row = &table[4 * r..4 * r + 4];
    (0..4).fold(0, |acc, k| {
        let nibble = x >> (8 * k) & 0x0f;
        acc | row_byte(row, nibble) << (8 * k)
    })
}

/// The column, `X` read as an index.
fn column() -> Kernel {
    Kernel::x().floor()
}

fn row() -> Kernel {
    Kernel::y().floor()
}

/// Every byte value, through every row of a random table, with the row the
/// same across a lattice row: the form a target with a byte shuffle keeps.
#[test]
fn a_lookup_maps_every_byte_through_its_row() {
    let mut words = Words(0x2545_f491);
    let table_words = words.take(4 * 5);
    let table = WordParam::new([4, 5]);
    let input = WordParam::new([64, 1]);
    // The 256 byte values, four to a word, in every byte position.
    let inputs: Vec<u32> = (0..64u32)
        .map(|i| (4 * i) | (4 * i + 1) << 8 | (4 * i + 2) << 16 | (4 * i + 3) << 24)
        .collect();
    let x = input.at(&column(), &Kernel::constant(0.0));
    let kernel = table.lookup(&row(), &x).into_kernel();
    let kernel = input.capture(table.capture(kernel, &table_words), &inputs);
    let got = words_of(&pixelflow_core::Lattice::new([64, 5]).compile(&kernel));
    for r in 0..5 {
        for (i, &word) in inputs.iter().enumerate() {
            assert_eq!(
                got[64 * r + i],
                lookup(&table_words, r as f32, word),
                "row {r}, word {word:#010x}"
            );
        }
    }
}

/// A row that differs lane to lane, and rows past either end, which clamp.
/// No byte shuffle reads two rows at once, so this is the word expansion on
/// every target, and it must agree with the shuffle's meaning.
#[test]
fn a_lookup_row_may_vary_by_lane_and_clamps() {
    let mut words = Words(0x9e37_79b9);
    let table_words = words.take(4 * 3);
    let inputs = words.take(64);
    let rows: [f32; 8] = [0.0, 1.0, 2.0, 2.9, -3.0, 1000.0, 1.5, -0.5];
    let table = WordParam::new([4, 3]);
    let input = WordParam::new([64, 1]);
    let row_index = Kernel::x().floor().sub(
        &Kernel::x()
            .floor()
            .mul(&Kernel::constant(0.125))
            .floor()
            .mul(&Kernel::constant(8.0)),
    );
    // The row for column i is rows[i % 8], chosen with selects so it is a
    // real the lanes disagree on.
    let lane_row = rows
        .iter()
        .enumerate()
        .fold(Kernel::constant(0.0), |acc, (i, &r)| {
            row_index
                .lt(&Kernel::constant(i as f32 + 0.5))
                .and(&row_index.gt(&Kernel::constant(i as f32 - 0.5)))
                .select(Kernel::constant(r), acc)
        });
    let x = input.at(&column(), &Kernel::constant(0.0));
    let kernel = table.lookup(&lane_row, &x).into_kernel();
    let kernel = input.capture(table.capture(kernel, &table_words), &inputs);
    let got = words_of(&pixelflow_core::Lattice::new([64, 1]).compile(&kernel));
    for (i, &word) in inputs.iter().enumerate() {
        assert_eq!(
            got[i],
            lookup(&table_words, rows[i % 8], word),
            "column {i}"
        );
    }
}

/// `a·b` in GF(2⁸) under the AES polynomial, by shift and add.
fn gf_mul(mut a: u8, mut b: u8) -> u8 {
    let mut product = 0;
    while b != 0 {
        if b & 1 != 0 {
            product ^= a;
        }
        let carry = a & 0x80 != 0;
        a <<= 1;
        if carry {
            a ^= 0x1b;
        }
        b >>= 1;
    }
    product
}

/// Four words holding `f(n)` for nibble `n`, as one lookup row.
fn nibble_row(f: impl Fn(u8) -> u8) -> [u32; 4] {
    let mut row = [0; 4];
    for n in 0..16u8 {
        row[usize::from(n / 4)] |= u32::from(f(n)) << (8 * (n % 4));
    }
    row
}

/// The split-nibble product `c·x = T_lo[x & 15] ⊕ T_hi[x >> 4]` in GF(2⁸),
/// for every coefficient `c` (a lattice row) and every byte `x` (four to a
/// lane): all 65,536 pairs, against the shift-and-add product.
#[test]
fn the_split_nibble_product_is_the_field_product_for_every_pair() {
    let mut tables = Vec::with_capacity(4 * 512);
    for c in 0..=255u8 {
        tables.extend(nibble_row(|n| gf_mul(c, n)));
        tables.extend(nibble_row(|n| gf_mul(c, n << 4)));
    }
    let table = WordParam::new([4, 512]);
    let input = WordParam::new([64, 1]);
    let inputs: Vec<u32> = (0..64u32)
        .map(|i| (4 * i) | (4 * i + 1) << 8 | (4 * i + 2) << 16 | (4 * i + 3) << 24)
        .collect();
    let x = input.at(&column(), &Kernel::constant(0.0));
    let low = row().mul(&Kernel::constant(2.0));
    let high = low.add(&Kernel::constant(1.0));
    let product = table.lookup(&low, &x).xor(&table.lookup(&high, &x.shr(4)));
    let kernel = input.capture(table.capture(product.into_kernel(), &tables), &inputs);
    let got = words_of(&pixelflow_core::Lattice::new([64, 256]).compile(&kernel));
    for c in 0..=255u8 {
        for x in 0..=255u8 {
            let word = got[64 * usize::from(c) + usize::from(x / 4)];
            let byte = (word >> (8 * (x % 4))) as u8;
            assert_eq!(byte, gf_mul(c, x), "{c:#04x}·{x:#04x}");
        }
    }
}

/// A permutation of the nibbles and its inverse, applied in turn: every
/// nibble comes back.
#[test]
fn a_table_and_its_inverse_round_trip() {
    let permutation: [u8; 16] = [7, 12, 0, 3, 15, 9, 1, 14, 4, 11, 6, 2, 13, 8, 10, 5];
    let mut inverse = [0u8; 16];
    for (n, &p) in permutation.iter().enumerate() {
        inverse[usize::from(p)] = n as u8;
    }
    let mut tables = nibble_row(|n| permutation[usize::from(n)]).to_vec();
    tables.extend(nibble_row(|n| inverse[usize::from(n)]));
    let inputs = Words(0x1234_5678).take(64);
    let table = WordParam::new([4, 2]);
    let input = WordParam::new([64, 1]);
    let x = input.at(&column(), &Kernel::constant(0.0));
    let there = table.lookup(&Kernel::constant(0.0), &x);
    let back = table.lookup(&Kernel::constant(1.0), &there);
    let kernel = input.capture(table.capture(back.into_kernel(), &tables), &inputs);
    let got = words_of(&pixelflow_core::Lattice::new([64, 1]).compile(&kernel));
    for (i, &word) in inputs.iter().enumerate() {
        assert_eq!(got[i], word & 0x0f0f_0f0f, "{word:#010x}");
    }
}

#[test]
#[should_panic(expected = "a snapshot still shares these words")]
fn a_table_is_not_rewritten_under_a_snapshot() {
    let table = WordParam::new([4, 1]);
    let mut values = WordValues::new(&[0; 4]);
    let snapshot = table.snapshot(&values);
    values.set(0, 1);
    drop(snapshot);
}

/// Words that are not numbers pass through untouched: a signalling NaN, the
/// all-ones mask, an infinity and a denormal, and their bit counts.
#[test]
fn every_bit_pattern_passes_through_and_counts() {
    let edges: [u32; 8] = [
        0x7f80_0001,
        0xffff_ffff,
        0x7f80_0000,
        0x0000_0001,
        0x8000_0000,
        0x0000_0000,
        0x5555_5555,
        0xdead_beef,
    ];
    let param = WordParam::new([8, 1]);
    let read = param.at(&column(), &Kernel::constant(0.0));
    let identity = param.capture(read.clone().into_kernel(), &edges);
    assert_eq!(words_of(&pixelflow_core::Lattice::new([8, 1]).compile(&identity)), edges);

    let counts = param.capture(read.popcount().bits().into_kernel(), &edges);
    let expected: Vec<u32> = edges.iter().map(|w| w.count_ones()).collect();
    assert_eq!(words_of(&pixelflow_core::Lattice::new([8, 1]).compile(&counts)), expected);
}

/// The three word folds over a table: wrapping sum, exclusive or and or, for
/// an empty range, one term, a range short enough to unroll and one long
/// enough to stay a loop.
#[test]
fn the_word_folds_agree_with_scalar_folds() {
    let table_words = Words(0xc0ff_ee11).take(1000);
    let table = WordParam::new([1000, 1]);
    let term = |i: &Kernel| table.at(i, &Kernel::constant(0.0));
    for end in [0u32, 1, 4, 1000] {
        let terms = &table_words[..end as usize];
        let folds = [
            (
                "sum",
                Int::sum_over(0..end, |i| term(i).int()).bits(),
                terms.iter().fold(0u32, |a, &w| a.wrapping_add(w)),
            ),
            (
                "xor",
                Kernel::<Word>::xor_over(0..end, term),
                terms.iter().fold(0, |a, &w| a ^ w),
            ),
            (
                "or",
                Kernel::<Word>::or_over(0..end, term),
                terms.iter().fold(0, |a, &w| a | w),
            ),
        ];
        for (name, fold, expected) in folds {
            let kernel = table.capture(fold.into_kernel(), &table_words);
            let got = words_of(&pixelflow_core::Lattice::new([4, 1]).compile(&kernel));
            assert!(
                got.iter().all(|&w| w == expected),
                "{name} over 0..{end}: {got:x?} against {expected:#x}"
            );
        }
    }
}

/// Costs that reach every part of the range: small ones, ones past `2³¹` that
/// a signed reading calls negative, and ones whose sums pass the top.
fn costs(generator: &mut Words, n: usize) -> Vec<u32> {
    (0..n)
        .map(|_| {
            let word = generator.next();
            match word % 5 {
                0 => word >> 24,
                1 => word >> 4,
                2 => word | 0x8000_0000,
                3 => u32::MAX - (word >> 20),
                _ => u32::MAX,
            }
        })
        .collect()
}

/// The min-plus matrix product, `C[i][j] = min_k (A[i][k] + B[k][j])`, the
/// sum saturating: against scalar Rust, for one middle index, for a few, and
/// for enough that a loop survives.
#[test]
fn a_min_plus_product_agrees_with_scalar_rust() {
    const ROWS: usize = 9;
    const COLUMNS: usize = 21;
    let mut generator = Words(0x3171_c057);
    let mut every_answer = Vec::new();
    for middle in [1usize, 3, 40] {
        let left = costs(&mut generator, ROWS * middle);
        let right = costs(&mut generator, middle * COLUMNS);
        let a = WordParam::new([middle as u32, ROWS as u32]);
        let b = WordParam::new([COLUMNS as u32, middle as u32]);
        let product = Cost::min_over(0..middle as u32, |k| {
            a.at(k, &row()).cost().add(&b.at(&column(), k).cost())
        });
        let kernel = b.capture(a.capture(product.bits().into_kernel(), &left), &right);
        let got = words_of(&pixelflow_core::Lattice::new([COLUMNS as u32, ROWS as u32]).compile(&kernel));

        let expected: Vec<u32> = (0..ROWS)
            .flat_map(|i| (0..COLUMNS).map(move |j| (i, j)))
            .map(|(i, j)| {
                (0..middle)
                    .map(|k| left[middle * i + k].saturating_add(right[COLUMNS * k + j]))
                    .min()
                    .expect("a middle index")
            })
            .collect();
        assert_eq!(got, expected, "{middle} middle indices");
        every_answer.extend(expected);
    }
    // The inputs did reach the cases a signed or a wrapping algebra gets wrong.
    assert!(every_answer.contains(&u32::MAX));
    assert!(every_answer.iter().any(|&c| c > 1 << 31 && c < u32::MAX));
    assert!(every_answer.iter().any(|&c| c < 1 << 31));
}

/// Score each schedule and take the cheapest: a row of prices per schedule,
/// summed, then the least of the sums. The prices are a bound table, so new
/// ones are scored by the same code. The second table's schedules pass the top
/// but for one, which a wrapping sum would not have chosen.
#[test]
fn the_cheapest_schedule_is_the_least_saturating_sum() {
    const SCHEDULES: usize = 12;
    const LOOPS: usize = 16;
    let prices = WordParam::new([LOOPS as u32, SCHEDULES as u32]);
    let score = |s: &Kernel| Cost::sum_over(0..LOOPS as u32, |l| prices.at(l, s).cost());
    let scores = pixelflow_core::Lattice::new([1, SCHEDULES as u32]).compile(&score(&row()).bits().into_kernel());
    let cheapest = Cost::min_over(0..SCHEDULES as u32, score);
    let cheapest = pixelflow_core::Lattice::new([1, 1]).compile(&cheapest.bits().into_kernel());

    let mut generator = Words(0x00dd_ba11);
    let small: Vec<u32> = (0..SCHEDULES * LOOPS)
        .map(|_| generator.next() >> 8)
        .collect();
    let dear: Vec<u32> = (0..SCHEDULES * LOOPS)
        .map(|i| {
            if i / LOOPS == 7 {
                0x0a00_0000
            } else {
                0x1000_0001
            }
        })
        .collect();
    for table in [small, dear] {
        let sums = |add: fn(u32, u32) -> u32| -> Vec<u32> {
            table
                .chunks(LOOPS)
                .map(|row| row.iter().copied().fold(0, add))
                .collect()
        };
        let expected = sums(u32::saturating_add);
        let values = WordValues::new(&table);
        let bound = [prices.snapshot(&values)];
        assert_eq!(words_of(&scores.with_inputs(&bound)), expected);
        let least = expected.iter().copied().min().expect("a schedule");
        assert_eq!(words_of(&cheapest.with_inputs(&bound)), [least]);
        if expected.contains(&u32::MAX) {
            assert_eq!(least, 0xa000_0000);
            assert_eq!(sums(u32::wrapping_add).into_iter().min(), Some(16));
        }
    }
}

/// An empty fold of costs is its identity: nothing to pay, and nothing to
/// choose from.
#[test]
fn an_empty_cost_fold_is_free_or_unaffordable() {
    let nothing = |_: &Kernel| Cost::constant(3);
    for (fold, expected) in [
        (Cost::sum_over(0..0, nothing), 0),
        (Cost::min_over(0..0, nothing), u32::MAX),
    ] {
        let manifold = pixelflow_core::Lattice::new([4, 1]).compile(&fold.bits().into_kernel());
        assert_eq!(words_of(&manifold), [expected; 4]);
    }
}

/// Two-step reachability over a graph, as packed Boolean rows: row `i`'s
/// successors-of-successors are the or, over `k`, of row `k` wherever `i`
/// reaches `k`. Where two paths lead to the same vertex, an exclusive or
/// cancels them, so the or is the product this needs and the exclusive or is
/// not.
#[test]
fn reachability_is_an_or_of_ands_and_not_an_exclusive_or() {
    const N: usize = 32;
    let mut adjacency = [0u32; N];
    let mut generator = Words(0x0bad_cafe);
    for row in &mut adjacency {
        *row = generator.next() & generator.next() & generator.next();
    }
    // Two paths from 0 to 9: through 1 and through 2.
    adjacency[0] = 1 << 1 | 1 << 2;
    adjacency[1] = 1 << 9;
    adjacency[2] = 1 << 9;
    // The edges unpacked: `edge[i][k]` is all ones where `i` reaches `k`.
    let edges: Vec<u32> = (0..N)
        .flat_map(|i| (0..N).map(move |k| (i, k)))
        .map(|(i, k)| 0u32.wrapping_sub(adjacency[i] >> k & 1))
        .collect();
    let rows = WordParam::new([1, N as u32]);
    let edge = WordParam::new([N as u32, N as u32]);
    let path = |k: &Kernel| edge.at(k, &row()).and(&rows.at(&Kernel::constant(0.0), k));
    let bind = |fold: Kernel<Word>| {
        let kernel = rows.capture(edge.capture(fold.into_kernel(), &edges), &adjacency);
        words_of(&pixelflow_core::Lattice::new([1, N as u32]).compile(&kernel))
    };
    let reached = bind(Kernel::<Word>::or_over(0..N as u32, path));
    let cancelled = bind(Kernel::<Word>::xor_over(0..N as u32, path));

    let expected: Vec<u32> = (0..N)
        .map(|i| {
            (0..N)
                .filter(|&k| adjacency[i] >> k & 1 == 1)
                .fold(0, |acc, k| acc | adjacency[k])
        })
        .collect();
    assert_eq!(reached, expected);
    assert_eq!(reached[0], 1 << 9);
    assert_eq!(cancelled[0], 0, "the two paths to 9 cancel under xor");
}

/// One step of training a threshold classifier on bits, compiled once,
/// against the same step in scalar Rust.
///
/// A sample's score is its number of agreeing bits, `popcount(!(w ⊕ x))`
/// summed over the words; it is predicted positive above a threshold. The
/// step flips every weight bit that disagrees with some mispredicted
/// positive sample: `w ⊕ ⋁_s [s mispredicted] (w ⊕ x_s)`. The weights are a
/// bound table, so the stepped weights are bound to the same code and scored
/// again.
#[test]
fn one_threshold_classifier_step_agrees_with_scalar_rust() {
    const WORDS: u32 = 4;
    const SAMPLES: u32 = 16;
    const THRESHOLD: u32 = 64;
    let mut generator = Words(0x5eed_1234);
    let samples = generator.take((WORDS * SAMPLES) as usize);
    let labels: Vec<u32> = (0..SAMPLES)
        .map(|s| if s % 3 == 0 { 0 } else { u32::MAX })
        .collect();
    let initial = generator.take(WORDS as usize);
    let mut weights = WordValues::new(&initial);

    let weight = WordParam::new([WORDS, 1]);
    let sample = WordParam::new([WORDS, SAMPLES]);
    let label = WordParam::new([1, SAMPLES]);
    let origin = Kernel::constant(0.0);
    let score = |s: &Kernel| {
        Int::sum_over(0..WORDS, |j| {
            weight
                .at(j, &origin)
                .xor(&sample.at(j, s))
                .xor(&Kernel::<Word>::word(u32::MAX))
                .popcount()
        })
    };
    let scores = sample.capture(score(&row()).bits().into_kernel(), &samples);
    let scores = pixelflow_core::Lattice::new([1, SAMPLES]).compile(&scores);

    let w = weight.at(&column(), &origin);
    let flips = Kernel::<Word>::or_over(0..SAMPLES, |s| {
        let missed = score(s)
            .to_real()
            .le(&Kernel::constant(THRESHOLD as f32))
            .and(&label.at(&origin, s).into_kernel());
        let disagreement = w.xor(&sample.at(&column(), s));
        missed.select(&disagreement, &Kernel::<Word>::word(0))
    });
    let step = w.xor(&flips).into_kernel();
    let step = label.capture(sample.capture(step, &samples), &labels);
    let step = pixelflow_core::Lattice::new([WORDS, 1]).compile(&step);

    let scalar_scores = |w: &[u32]| -> Vec<u32> {
        (0..SAMPLES as usize)
            .map(|s| {
                (0..WORDS as usize)
                    .map(|j| (!(w[j] ^ samples[WORDS as usize * s + j])).count_ones())
                    .sum()
            })
            .collect()
    };
    let before = scalar_scores(&initial);
    let flips: Vec<u32> = (0..WORDS as usize)
        .map(|j| {
            (0..SAMPLES as usize)
                .filter(|&s| labels[s] == u32::MAX && before[s] <= THRESHOLD)
                .fold(0, |acc, s| {
                    acc | (initial[j] ^ samples[WORDS as usize * s + j])
                })
        })
        .collect();
    let stepped: Vec<u32> = initial.iter().zip(&flips).map(|(w, f)| w ^ f).collect();
    assert!(
        flips.iter().any(|&f| f != 0),
        "the step must change something"
    );

    assert_eq!(
        words_of(&scores.with_inputs(&[weight.snapshot(&weights)])),
        before
    );
    let got = words_of(&step.with_inputs(&[weight.snapshot(&weights)]));
    assert_eq!(got, stepped);
    for (j, &word) in got.iter().enumerate() {
        weights.set(j, word);
    }
    assert_eq!(
        words_of(&scores.with_inputs(&[weight.snapshot(&weights)])),
        scalar_scores(&stepped)
    );
}

/// A two-layer network over GF(2) with bit-sliced examples: bit `e` of every
/// word is example `e`, 128 examples to a lane's four words.
///
/// `z_j = ⊕_i A[j][i] ∧ x_i`, gate `p` is `h_p = z_{2p} ∧ z_{2p+1}`, and the
/// answer is `y = ⊕_p out_p ∧ h_p`.
struct Net {
    inputs: Vec<u32>,
    target: Vec<u32>,
    out: [u32; Net::GATES],
}

impl Net {
    const BITS: usize = 8;
    const GATES: usize = 3;
    const WORDS: usize = 4;
    /// The flips tried on a gate for one input bit: in its left row, in its
    /// right row, or in both.
    const FLIPS: [[u32; 2]; 3] = [[u32::MAX, 0], [0, u32::MAX], [u32::MAX, u32::MAX]];

    /// `z_j` over the examples of word `w`, for the matrix `a`, one word per
    /// entry, all ones or zero.
    fn row(&self, a: &[u32], j: usize, w: usize) -> u32 {
        (0..Self::BITS).fold(0, |z, i| {
            z ^ a[Self::BITS * j + i] & self.inputs[Self::WORDS * i + w]
        })
    }

    fn error(&self, a: &[u32], w: usize) -> u32 {
        (0..Self::GATES).fold(self.target[w], |y, p| {
            y ^ self.out[p] & self.row(a, 2 * p, w) & self.row(a, 2 * p + 1, w)
        })
    }

    fn errors(&self, a: &[u32]) -> i32 {
        (0..Self::WORDS)
            .map(|w| self.error(a, w).count_ones() as i32)
            .sum()
    }

    /// How many errors flipping `flip` of gate `p` at input `i` removes, by
    /// flipping it and counting again.
    fn improvement(&self, a: &[u32], [p, flip, i]: [usize; 3]) -> i32 {
        self.errors(a) - self.errors(&Self::flipped(a, [p, flip, i]))
    }

    fn flipped(a: &[u32], [p, flip, i]: [usize; 3]) -> Vec<u32> {
        let mut a = a.to_vec();
        for (side, mask) in Self::FLIPS[flip].into_iter().enumerate() {
            a[Self::BITS * (2 * p + side) + i] ^= mask;
        }
        a
    }
}

/// Boolean coordinate descent: one kernel scores every candidate flip by the
/// exact Boolean derivative, `2·|error ∧ changed| − |changed|`, the host
/// applies the best one, and the changed matrix is bound to the same code.
///
/// The gate's difference is exact, its interaction term kept:
/// `d(a ∧ b) = (b ∧ da) ⊕ (a ∧ db) ⊕ (da ∧ db)`. The oracle does not
/// differentiate at all: it flips the bits and counts the errors again.
#[test]
fn boolean_coordinate_descent_scores_every_flip_exactly() {
    const STEPS: usize = 4;
    let [bits, gates, words] = [Net::BITS, Net::GATES, Net::WORDS].map(|n| n as u32);
    let mut generator = Words(0x7ea5_e11e);
    let inputs = generator.take(Net::BITS * Net::WORDS);
    let mut masks = |n: usize| -> Vec<u32> {
        let words = generator.take(n);
        words
            .iter()
            .map(|w| 0u32.wrapping_sub(w >> 7 & 1))
            .collect()
    };
    let teacher = masks(2 * Net::GATES * Net::BITS);
    let mut weights = masks(2 * Net::GATES * Net::BITS);
    let mut net = Net {
        inputs,
        target: vec![0; Net::WORDS],
        out: [u32::MAX; Net::GATES],
    };
    net.target = (0..Net::WORDS).map(|w| net.error(&teacher, w)).collect();

    let input = WordParam::new([words, bits]);
    let matrix = WordParam::new([bits, 2 * gates]);
    let target = WordParam::new([words, 1]);
    let out = WordParam::new([1, gates]);
    let flips = WordParam::new([2, 3]);
    let [zero, one, two, three] = [0.0, 1.0, 2.0, 3.0].map(Kernel::constant);

    let z = |j: &Kernel, w: &Kernel| {
        Kernel::<Word>::xor_over(0..bits, |i| matrix.at(i, j).and(&input.at(w, i)))
    };
    let gate = |p: &Kernel, w: &Kernel| {
        let left = p.mul(&two);
        [z(&left, w), z(&left.add(&one), w)]
    };
    // Column: the input bit. Row: three flips to a gate.
    // `Y` is a pixel center, half a row from any multiple of three, so an
    // approximate quotient still floors to the gate.
    let p = Kernel::y().div(&three).floor();
    let flip = row().sub(&p.mul(&three));
    let improvement = Int::sum_over(0..words, |w| {
        let answer = Kernel::<Word>::xor_over(0..gates, |p| {
            let [a, b] = gate(p, w);
            out.at(&zero, p).and(&a.and(&b))
        });
        let error = answer.xor(&target.at(w, &zero));
        let [a, b] = gate(&p, w);
        let x = input.at(w, &column());
        let da = x.and(&flips.at(&zero, &flip));
        let db = x.and(&flips.at(&one, &flip));
        let dh = b.and(&da).xor(&a.and(&db)).xor(&da.and(&db));
        let changed = dh.and(&out.at(&zero, &p));
        let fixed = error.and(&changed).popcount();
        fixed.add(&fixed).sub(&changed.popcount())
    });
    let kernel = input.capture(improvement.bits().into_kernel(), &net.inputs);
    let kernel = target.capture(kernel, &net.target);
    let kernel = out.capture(kernel, &net.out);
    let kernel = flips.capture(kernel, Net::FLIPS.as_flattened());
    let scores = pixelflow_core::Lattice::new([bits, 3 * gates]).compile(&kernel);

    let mut values = WordValues::new(&weights);
    for step in 0..STEPS {
        let got = words_of(&scores.with_inputs(&[matrix.snapshot(&values)]));
        let candidates = (0..Net::GATES)
            .flat_map(|p| (0..3).flat_map(move |f| (0..Net::BITS).map(move |i| [p, f, i])));
        let mut best = (0, [0; 3]);
        for (candidate, &score) in candidates.zip(&got) {
            let score = score as i32;
            assert_eq!(
                score,
                net.improvement(&weights, candidate),
                "step {step}, gate, flip and input {candidate:?}"
            );
            best = best.max((score, candidate));
        }
        let (gain, candidate) = best;
        assert!(gain > 0, "step {step} found nothing to improve");
        let next = Net::flipped(&weights, candidate);
        assert_eq!(net.errors(&weights) - net.errors(&next), gain);
        for (i, &word) in next.iter().enumerate() {
            values.set(i, word);
        }
        weights = next;
    }
}

/// A bit matrix as its columns, and the two rules that join the ones a byte
/// picks.
type Columns = [u8; 8];
type Join = fn(u8, u8) -> u8;
type Product = fn(&BitMatrix, &Kernel<Word>) -> Kernel<Word>;
const XOR: Join = |a, b| a ^ b;
const OR: Join = |a, b| a | b;
const PRODUCTS: [(&str, Product, Join); 2] = [
    ("xor", BitMatrix::xor_of_ands, XOR),
    ("or", BitMatrix::or_of_ands, OR),
];

/// `matrix` applied to the bit vector `x`, row by row and bit by bit: entry
/// `(r, c)` is bit `r` of column `c`, and row `r` of the answer joins
/// `entry ∧ x_c` over `c`.
fn through(matrix: &Columns, x: u8, join: Join) -> u8 {
    (0..8).fold(0, |y, r| {
        let bit = (0..8).fold(0, |sum, c| join(sum, (matrix[c] >> r & 1) & (x >> c & 1)));
        y | bit << r
    })
}

/// Each byte of `x` through `matrix`.
fn each_byte(matrix: &Columns, x: u32, join: Join) -> u32 {
    u32::from_le_bytes(x.to_le_bytes().map(|byte| through(matrix, byte, join)))
}

/// The empty and the full matrix, the identity and its reverse, every matrix
/// of one entry, and random ones.
fn matrices(generator: &mut Words) -> Vec<Columns> {
    let mut all = vec![
        [0; 8],
        [0xff; 8],
        std::array::from_fn(|c| 1 << c),
        std::array::from_fn(|c| 0x80 >> c),
    ];
    all.extend(
        (0..64).map(|entry| {
            std::array::from_fn(|c| if c == entry / 8 { 1 << (entry % 8) } else { 0 })
        }),
    );
    all.extend((0..32).map(|_| random_matrix(generator)));
    all
}

fn random_matrix(generator: &mut Words) -> Columns {
    std::array::from_fn(|_| (generator.next() >> 13) as u8)
}

/// `matrices` as a table's words, two to a matrix.
fn packed(matrices: &[Columns]) -> Vec<u32> {
    matrices.iter().flat_map(|&m| BitMatrix::pack(m)).collect()
}

/// The matrix in row `row` of a table two words wide.
fn matrix_at(table: WordParam, row: &Kernel) -> BitMatrix {
    BitMatrix::from_words([0.0, 1.0].map(|w| table.at(&Kernel::constant(w), row)))
}

/// All 256 bytes, four to a word, each in the position its value names.
fn every_byte() -> Vec<u32> {
    (0..64u8)
        .map(|i| u32::from_le_bytes([0, 1, 2, 3].map(|k| 4 * i + k)))
        .collect()
}

/// Both products against the definition: every matrix with every byte in
/// every position of a word. The single-entry matrices with every byte reach
/// each entry alone, so no two entries can have traded places.
#[test]
fn a_bit_matrix_product_is_its_definition_for_every_byte() {
    let matrices = matrices(&mut Words(0x8b17_3a7e));
    // Rotating the words moves each byte value through all four positions.
    let inputs: Vec<u32> = [0, 8, 16, 24]
        .into_iter()
        .flat_map(|by| every_byte().into_iter().map(move |w| w.rotate_left(by)))
        .collect();
    let [columns, rows] = [inputs.len(), matrices.len()].map(|n| n as u32);
    let table = WordParam::new([2, rows]);
    let input = WordParam::new([columns, 1]);
    let x = input.at(&column(), &Kernel::constant(0.0));
    for (name, product, join) in PRODUCTS {
        let kernel = product(&matrix_at(table, &row()), &x).into_kernel();
        let kernel = input.capture(table.capture(kernel, &packed(&matrices)), &inputs);
        let got = words_of(&pixelflow_core::Lattice::new([columns, rows]).compile(&kernel));
        for (matrix, got) in matrices.iter().zip(got.chunks(inputs.len())) {
            for (&x, &got) in inputs.iter().zip(got) {
                assert_eq!(
                    got,
                    each_byte(matrix, x, join),
                    "{name}: {matrix:x?} on {x:#010x}"
                );
            }
        }
    }
}

/// A matrix is an ordinary operand: the same answer when it is a constant of
/// the kernel and when every lane has its own.
#[test]
fn a_bit_matrix_may_be_a_constant_or_differ_by_lane() {
    let mut generator = Words(0x1a4e_0001);
    let matrices: Vec<Columns> = (0..64).map(|_| random_matrix(&mut generator)).collect();
    let inputs = generator.take(64);
    let table = WordParam::new([2, 64]);
    let input = WordParam::new([64, 1]);
    let x = input.at(&column(), &Kernel::constant(0.0));
    for (name, product, join) in PRODUCTS {
        let by_lane = product(&matrix_at(table, &column()), &x).into_kernel();
        let by_lane = input.capture(table.capture(by_lane, &packed(&matrices)), &inputs);
        let got = words_of(&pixelflow_core::Lattice::new([64, 1]).compile(&by_lane));
        let expected: Vec<u32> = matrices
            .iter()
            .zip(&inputs)
            .map(|(m, &x)| each_byte(m, x, join))
            .collect();
        assert_eq!(got, expected, "{name}, a matrix per lane");

        for matrix in &matrices[..3] {
            let constant = product(&BitMatrix::constant(*matrix), &x).into_kernel();
            let constant = input.capture(constant, &inputs);
            let got = words_of(&pixelflow_core::Lattice::new([64, 1]).compile(&constant));
            let expected: Vec<u32> = inputs.iter().map(|&x| each_byte(matrix, x, join)).collect();
            assert_eq!(got, expected, "{name}, constant {matrix:x?}");
        }
    }
}

/// Each of a product's three words may vary by its own index, whatever the
/// other two do: every combination of the call, the row, the column and a
/// fold's term, against scalar Rust. The placement of what reads only part of
/// a product is a function of these three variances.
#[test]
fn each_word_of_a_bit_matrix_product_varies_on_its_own() {
    const EXTENT: [u32; 2] = [37, 3];
    /// Past what the optimizer unrolls, so the term is a loop's index, and
    /// odd, so equal terms do not cancel.
    const TERMS: u32 = 41;
    const FIXED: u32 = 5;
    const INDICES: usize = 4;
    let index = |kind: usize, term: &Kernel| match kind {
        0 => Kernel::constant(FIXED as f32),
        1 => row(),
        2 => column(),
        _ => term.clone(),
    };
    let mut generator = Words(0x3a71_0004);
    let tables = [(); 3].map(|()| generator.take(TERMS as usize));
    let params = [(); 3].map(|()| WordParam::new([TERMS, 1]));
    for (name, product, join) in PRODUCTS {
        for combination in 0..INDICES.pow(3) {
            let kinds = [1, INDICES, INDICES * INDICES].map(|by| combination / by % INDICES);
            let sum = Kernel::<Word>::xor_over(0..TERMS, |term| {
                let [m0, m1, x] =
                    [0, 1, 2].map(|i| params[i].at(&index(kinds[i], term), &Kernel::constant(0.0)));
                product(&BitMatrix::from_words([m0, m1]), &x)
            });
            let kernel = params
                .iter()
                .zip(&tables)
                .fold(sum.into_kernel(), |k, (param, table)| {
                    param.capture(k, table)
                });
            let got = words_of(&pixelflow_core::Lattice::new(EXTENT).compile(&kernel));
            for (at, &got) in (0..).zip(&got) {
                let (x, y) = (at % EXTENT[0], at / EXTENT[0]);
                let expected = (0..TERMS).fold(0, |sum, term| {
                    let [m0, m1, operand] =
                        [0, 1, 2].map(|i| tables[i][[FIXED, y, x, term][kinds[i]] as usize]);
                    let columns = [m0, m1].map(u32::to_le_bytes);
                    let matrix = std::array::from_fn(|c| columns[c / 4][c % 4]);
                    sum ^ each_byte(&matrix, operand, join)
                });
                assert_eq!(got, expected, "{name}, indices {kinds:?} at ({x}, {y})");
            }
        }
    }
}

/// Each product is linear over its own sum, `A·(x ⊕ y) = A·x ⊕ A·y` and
/// `A·(x ∨ y) = A·x ∨ A·y`, on all 65,536 pairs of bytes, and
/// neither is linear over the other's.
#[test]
fn each_bit_matrix_product_is_linear_over_its_own_sum() {
    let matrix = random_matrix(&mut Words(0x11ea_0003));
    let matrix = BitMatrix::constant(matrix);
    let input = WordParam::new([64, 1]);
    let x = input.at(&column(), &Kernel::constant(0.0));
    // The row's byte in every position.
    let y = row().trunc_to_int().int();
    let y = y.mul(&Int::constant(0x0101_0101)).bits();
    let side = |k: Kernel<Word>| {
        let kernel = input.capture(k.into_kernel(), &every_byte());
        words_of(&pixelflow_core::Lattice::new([64, 256]).compile(&kernel))
    };
    let sums: [fn(&Kernel<Word>, &Kernel<Word>) -> Kernel<Word>; 2] =
        [Kernel::<Word>::xor, Kernel::<Word>::or];
    for (own, (name, product, _)) in PRODUCTS.into_iter().enumerate() {
        let ax_ay = (product(&matrix, &x), product(&matrix, &y));
        for (other, sum) in sums.into_iter().enumerate() {
            let of_sum = side(product(&matrix, &sum(&x, &y)));
            let sum_of = side(sum(&ax_ay.0, &ax_ay.1));
            assert_eq!(of_sum == sum_of, own == other, "{name}, sum {other}");
        }
    }
}

/// `(A·B)·x = A·(B·x)` by both rules, with the product's words made by
/// applying `A` to `B`'s, against each other and against scalar Rust.
#[test]
fn a_product_of_bit_matrices_is_one_after_the_other() {
    const PAIRS: u32 = 48;
    let mut generator = Words(0xab0a_b0ab);
    let mut take =
        || -> Vec<Columns> { (0..PAIRS).map(|_| random_matrix(&mut generator)).collect() };
    let (left, right) = (take(), take());
    let [a, b] = [(); 2].map(|()| WordParam::new([2, PAIRS]));
    let input = WordParam::new([64, 1]);
    let x = input.at(&column(), &Kernel::constant(0.0));
    for (name, product, join) in PRODUCTS {
        let [first, second] = [a, b].map(|table| matrix_at(table, &row()));
        let words = [0.0, 1.0].map(|w| product(&first, &b.at(&Kernel::constant(w), &row())));
        let composed = product(&BitMatrix::from_words(words), &x);
        let in_turn = product(&first, &product(&second, &x));
        let [composed, in_turn] = [composed, in_turn].map(|k| {
            let kernel = a.capture(k.into_kernel(), &packed(&left));
            let kernel = input.capture(b.capture(kernel, &packed(&right)), &every_byte());
            words_of(&pixelflow_core::Lattice::new([64, PAIRS]).compile(&kernel))
        });
        assert_eq!(composed, in_turn, "{name}");
        let expected: Vec<u32> = left
            .iter()
            .zip(&right)
            .flat_map(|(a, b)| {
                every_byte()
                    .into_iter()
                    .map(move |x| each_byte(a, each_byte(b, x, join), join))
            })
            .collect();
        assert_eq!(in_turn, expected, "{name}");
    }
}

/// `0 → 1 → 3` and `0 → 2 → 3`: two paths of two steps. The or of ands finds
/// vertex 3 and the exclusive or loses it.
#[test]
fn two_paths_cancel_under_xor_and_not_under_or() {
    let mut edges = [0; 8];
    edges[0] = 1 << 1 | 1 << 2;
    edges[1] = 1 << 3;
    edges[2] = 1 << 3;
    let edges = BitMatrix::constant(edges);
    let start = Kernel::<Word>::word(1);
    for (product, expected) in [
        (BitMatrix::or_of_ands as Product, 1 << 3),
        (BitMatrix::xor_of_ands, 0),
    ] {
        let two_steps = product(&edges, &product(&edges, &start));
        let manifold = pixelflow_core::Lattice::new([4, 1]).compile(&two_steps.into_kernel());
        assert_eq!(words_of(&manifold), [expected; 4]);
    }
}

/// Reachability over 40 vertices, as a 5×5 matrix of 8×8 blocks: squaring
/// `I ∨ E` until paths of every length are in it, by one kernel whose table
/// is bound again each time. Block `(i, j)` of the square is
/// `⋁_k A[i][k]·A[k][j]`, and a block's two words are two columns of the
/// lattice, so the output is the next table as it stands.
#[test]
fn a_blocked_closure_reaches_what_a_search_reaches() {
    const BLOCKS: usize = 5;
    const N: usize = 8 * BLOCKS;
    // Long chains, a cycle and random edges: some vertices are 20 steps apart.
    let mut leads_to = [[false; N]; N];
    for u in 0..20 {
        leads_to[u][u + 1] = true;
    }
    leads_to[25][30] = true;
    leads_to[30][37] = true;
    leads_to[37][25] = true;
    let mut generator = Words(0x6e0d_e5ed);
    for _ in 0..6 {
        let [u, v] = [(); 2].map(|()| 21 + (generator.next() >> 8) as usize % (N - 21));
        leads_to[u][v] = true;
    }

    // Column `c` of block `(i, j)`: where vertex `8j + c` leads within `8i..`.
    let pack = |leads_to: &[[bool; N]; N]| -> Vec<u32> {
        (0..BLOCKS)
            .flat_map(|i| (0..BLOCKS).map(move |j| (i, j)))
            .flat_map(|(i, j)| {
                BitMatrix::pack(std::array::from_fn(|c| {
                    (0..8).fold(0, |bits, r| {
                        bits | u8::from(leads_to[8 * j + c][8 * i + r]) << r
                    })
                }))
            })
            .collect()
    };
    let mut start = leads_to;
    for (v, row) in start.iter_mut().enumerate() {
        row[v] = true;
    }

    let extent = [2 * BLOCKS as u32, BLOCKS as u32];
    let table = WordParam::new(extent);
    let square = Kernel::<Word>::or_over(0..BLOCKS as u32, |k| {
        let first = k.add(k);
        let second = first.add(&Kernel::constant(1.0));
        BitMatrix::from_words([first, second].map(|w| table.at(&w, &row())))
            .or_of_ands(&table.at(&column(), k))
    });
    let square = pixelflow_core::Lattice::new(extent).compile(&square.into_kernel());
    let mut closure = pack(&start);
    // 2^6 = 64 steps is past the longest path of 40 vertices.
    for _ in 0..6 {
        let values = WordValues::new(&closure);
        closure = words_of(&square.with_inputs(&[table.snapshot(&values)]));
    }

    let mut reached = [[false; N]; N];
    for (from, reached) in reached.iter_mut().enumerate() {
        let mut pending = vec![from];
        while let Some(u) = pending.pop() {
            if !std::mem::replace(&mut reached[u], true) {
                pending.extend((0..N).filter(|&v| leads_to[u][v]));
            }
        }
    }
    assert!(reached[0][20] && !reached[20][0]);
    assert_eq!(closure, pack(&reached));
}
