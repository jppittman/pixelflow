//! Words, tables of words and the word folds, against scalar Rust.
//!
//! Every test states its answer as the scalar computation a reader would
//! write by hand, and compares every bit: the word domain is exact on every
//! target, so there is no tolerance anywhere in this file.

use pixelflow_core::{Bits, Int, Kernel, Manifold, PlaneRegion, WordParam, WordValues};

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
    manifold.collapse_int_rows(PlaneRegion::rows(width, 0, rows), &mut out, width);
    out
}

/// Byte `j` of a lookup row of four words, as `Bits::lookup` defines it.
fn row_byte(row: &[u32], j: u32) -> u32 {
    row[(j / 4) as usize] >> (8 * (j % 4)) & 0xff
}

/// `Bits::lookup`'s meaning, written out: each byte of `x` through row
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
    let got = words_of(&Manifold::compile(&kernel, [64, 5]));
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
    let got = words_of(&Manifold::compile(&kernel, [64, 1]));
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
    let got = words_of(&Manifold::compile(&kernel, [64, 256]));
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
    let got = words_of(&Manifold::compile(&kernel, [64, 1]));
    for (i, &word) in inputs.iter().enumerate() {
        assert_eq!(got[i], word & 0x0f0f_0f0f, "{word:#010x}");
    }
}

/// A bound table is an argument: new contents are bound to the same compiled
/// code, and the answer follows them.
#[test]
fn a_bound_table_is_replaced_without_a_recompile() {
    let table = WordParam::new([4, 1]);
    let x = Bits::constant(0x0302_0100);
    let manifold = Manifold::compile(
        &table.lookup(&Kernel::constant(0.0), &x).into_kernel(),
        [8, 1],
    );
    let code: Vec<*const _> = manifold.resident_entries().map(|c| c as *const _).collect();
    let mut values = WordValues::new(&[0x0403_0201, 0, 0, 0]);
    let first = words_of(&manifold.with_inputs(&[table.snapshot(&values)]));
    assert!(first.iter().all(|&w| w == 0x0403_0201), "{first:x?}");

    values.set(0, 0x4030_2010);
    let second = words_of(&manifold.with_inputs(&[table.snapshot(&values)]));
    assert!(second.iter().all(|&w| w == 0x4030_2010), "{second:x?}");
    let after: Vec<*const _> = manifold.resident_entries().map(|c| c as *const _).collect();
    assert_eq!(code, after, "rebinding compiled again");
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
    assert_eq!(words_of(&Manifold::compile(&identity, [8, 1])), edges);

    let counts = param.capture(read.popcount().bits().into_kernel(), &edges);
    let expected: Vec<u32> = edges.iter().map(|w| w.count_ones()).collect();
    assert_eq!(words_of(&Manifold::compile(&counts, [8, 1])), expected);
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
                Bits::xor_over(0..end, term),
                terms.iter().fold(0, |a, &w| a ^ w),
            ),
            (
                "or",
                Bits::or_over(0..end, term),
                terms.iter().fold(0, |a, &w| a | w),
            ),
        ];
        for (name, fold, expected) in folds {
            let kernel = table.capture(fold.into_kernel(), &table_words);
            let got = words_of(&Manifold::compile(&kernel, [4, 1]));
            assert!(
                got.iter().all(|&w| w == expected),
                "{name} over 0..{end}: {got:x?} against {expected:#x}"
            );
        }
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
    let bind = |fold: Bits| {
        let kernel = rows.capture(edge.capture(fold.into_kernel(), &edges), &adjacency);
        words_of(&Manifold::compile(&kernel, [1, N as u32]))
    };
    let reached = bind(Bits::or_over(0..N as u32, path));
    let cancelled = bind(Bits::xor_over(0..N as u32, path));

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
                .xor(&Bits::constant(u32::MAX))
                .popcount()
        })
    };
    let scores = sample.capture(score(&row()).bits().into_kernel(), &samples);
    let scores = Manifold::compile(&scores, [1, SAMPLES]);

    let w = weight.at(&column(), &origin);
    let flips = Bits::or_over(0..SAMPLES, |s| {
        let missed = score(s)
            .to_real()
            .le(&Kernel::constant(THRESHOLD as f32))
            .and(&label.at(&origin, s).into_kernel());
        let disagreement = w.xor(&sample.at(&column(), s));
        Bits::select(&missed, &disagreement, &Bits::constant(0))
    });
    let step = w.xor(&flips).into_kernel();
    let step = label.capture(sample.capture(step, &samples), &labels);
    let step = Manifold::compile(&step, [WORDS, 1]);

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

    let z =
        |j: &Kernel, w: &Kernel| Bits::xor_over(0..bits, |i| matrix.at(i, j).and(&input.at(w, i)));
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
        let answer = Bits::xor_over(0..gates, |p| {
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
    let scores = Manifold::compile(&kernel, [bits, 3 * gates]);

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
