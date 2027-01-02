//! The word arithmetic computes what its meaning says, on the JIT: `BitXor`,
//! `ISub`, `IMul`, `IMin`, `IMax`, `Sar`, `Popcount`, `UAddSat`, `UMin`,
//! `BitMatXor`, `BitMatOr`, and the folds that wrap (`Int::sum_over`), that
//! take parity (`Bits::xor_over`), that take the or (`ANY`, on words), and that
//! sum and compare costs (`Cost::sum_over`, `Cost::min_over`).
//!
//! Each op is total on 32-bit words and has one answer on every target, so
//! this file has no architecture `cfg` and no tolerance: every lane must be
//! Rust's `^`, `wrapping_sub`, `wrapping_mul`, `min`, `max`, `>>` and
//! `count_ones` on `i32`, or `saturating_add` and `min` on `u32`, bit for bit, on every pair of edge words and a random sample. Each kernel
//! runs straight through the emitter and through the optimizing entry.

use crate::ir::fold::{Binder, Bound, Monoid};
use crate::ir::{Bits, Cost, ExprArena, ExprData, ExprId, Int, Lit, OpKind};

use super::lanes;
use lanes::{SAMPLES, SEED, binary, check, every_kind_of_pattern, shift_by, xorshift};

/// Every pair of the words where a signed, an unsigned, a widened and a
/// floating reading differ, then a random sample.
fn word_pairs() -> Vec<(u32, u32)> {
    const EDGES: &[u32] = &[
        0,
        1,
        u32::MAX,
        0x8000_0000,
        0x7FFF_FFFF,
        0x8000_0001,
        0x0001_0001,
        0xFFFF_0000,
        // Quiet and signalling NaN payloads, infinity and 1.0: a lane that
        // went through a float instruction would come back changed.
        0x7FC0_0001,
        0xFFC1_2345,
        0x7F80_0001,
        0x7F80_0000,
        0x3F80_0000,
    ];
    let mut pairs: Vec<(u32, u32)> = EDGES
        .iter()
        .flat_map(|&a| EDGES.iter().map(move |&b| (a, b)))
        .collect();
    let mut state = SEED;
    pairs.extend((0..SAMPLES).map(|_| (xorshift(&mut state), xorshift(&mut state))));
    pairs
}

fn check_words(name: &str, op: OpKind, oracle: fn(i32, i32) -> i32) {
    check(name, 2, binary(op), &word_pairs(), |a, b| {
        oracle(a as i32, b as i32) as u32
    });
}

#[test]
fn bit_xor_is_exclusive_or() {
    check_words("bit_xor", OpKind::BitXor, |a, b| a ^ b);
}

#[test]
fn isub_wraps() {
    check_words("isub", OpKind::ISub, i32::wrapping_sub);
}

#[test]
fn iadd_wraps() {
    check_words("iadd", OpKind::IAdd, i32::wrapping_add);
}

#[test]
fn imul_is_the_low_word_of_the_product() {
    check_words("imul", OpKind::IMul, i32::wrapping_mul);
}

#[test]
fn wrapping_identities_preserve_every_bit_of_a_live_read() {
    check(
        "1 * word + 0",
        1,
        |arena, ops| {
            let word = arena.push_unary(OpKind::Bits, ops[0]);
            let one = arena.push_lit(Lit::Int(1));
            let zero = arena.push_lit(Lit::Int(0));
            let product = arena.push_binary(OpKind::IMul, one, word);
            arena.push_binary(OpKind::IAdd, product, zero)
        },
        &word_pairs(),
        |x, _| x,
    );
}

#[test]
fn imin_and_imax_compare_signed() {
    check_words("imin", OpKind::IMin, i32::min);
    check_words("imax", OpKind::IMax, i32::max);
}

/// `UQADD` on NEON and `a + min(b, !a)` elsewhere, on every pair: the edges
/// hold sums that fit, that reach the top exactly, and that pass it.
#[test]
fn uadd_sat_stops_at_the_greatest_word() {
    check(
        "uadd_sat",
        2,
        binary(OpKind::UAddSat),
        &word_pairs(),
        u32::saturating_add,
    );
}

#[test]
fn umin_compares_unsigned() {
    check("umin", 2, binary(OpKind::UMin), &word_pairs(), u32::min);
}

#[test]
fn sar_shifts_the_sign_in_for_every_count() {
    let words = every_kind_of_pattern();
    for count in 0..32 {
        check(
            &format!("sar by {count}"),
            1,
            shift_by(OpKind::Sar, count),
            &words,
            |x, _| (x as i32 >> count) as u32,
        );
    }
}

/// `CNT` on NEON, `VPOPCNTD` on x86 with VPOPCNTDQ and the word expansion
/// `legalize_back` writes on x86 without it, on every pattern.
#[test]
fn popcount_counts_the_bits_of_every_pattern() {
    let words: Vec<(u32, u32)> = every_kind_of_pattern()
        .into_iter()
        .chain(word_pairs())
        .collect();
    check(
        "popcount",
        1,
        |arena, ops| {
            let word = arena.push_unary(OpKind::Bits, ops[0]);
            arena.push_unary(OpKind::Popcount, word)
        },
        &words,
        |x, _| x.count_ones(),
    );
}

/// Both bit matrix products with a matrix per lane, `(a, a · ODD)`, against
/// the entries read one at a time.
#[test]
fn a_bit_matrix_product_joins_the_columns_each_byte_picks() {
    const ODD: u32 = 0x9E37_79B1;
    for (name, op, join) in [
        (
            "bitmat_xor",
            OpKind::BitMatXor,
            (|a, b| a ^ b) as fn(u32, u32) -> u32,
        ),
        ("bitmat_or", OpKind::BitMatOr, |a, b| a | b),
    ] {
        check(
            name,
            2,
            |arena, ops| {
                let a = arena.push_unary(OpKind::Bits, ops[0]);
                let x = arena.push_unary(OpKind::Bits, ops[1]);
                let odd = arena.push_lit(Lit::Int(ODD as i32));
                let high = arena.push_binary(OpKind::IMul, a, odd);
                arena.push_ternary(op, a, high, x)
            },
            &word_pairs(),
            |a, x| {
                let matrix = u64::from(a) | u64::from(a.wrapping_mul(ODD)) << 32;
                (0..32).fold(0, |y, bit| {
                    let (k, r) = (bit / 8, bit % 8);
                    let entry = |c: u32| (matrix >> (8 * c + r)) as u32 & (x >> (8 * k + c)) & 1;
                    y | (0..8).map(entry).fold(0, join) << bit
                })
            },
        );
    }
}

/// Lane-invariant `BitMatOr` exercises the native nibble-table path
/// (`UnionColumns` / `UnionProduct`, i.e., `TBL` on NEON and `vpshufb` on x86)
/// across all lanes and random 8x8 bit matrices.
#[test]
fn lane_invariant_bitmat_or_matches_scalar_across_all_lanes() {
    let mut state = SEED ^ 0x517c_c1b7_2722_0a95;
    let inputs = every_kind_of_pattern();
    let matrices: Vec<(u32, u32)> = [
        (0u32, 0u32),
        (u32::MAX, u32::MAX),
        // Identity matrix: column c has bit c set -> bytes [1, 2, 4, 8] and [16, 32, 64, 128].
        (0x0804_0201, 0x8040_2010),
        (0x0102_0408, 0x1020_4080),
    ]
    .into_iter()
    .chain((0..12).map(|_| (xorshift(&mut state), xorshift(&mut state))))
    .collect();

    for (m0, m1) in matrices {
        let matrix = u64::from(m0) | u64::from(m1) << 32;
        check(
            &format!("lane_invariant bitmat_or ({m0:#010x}, {m1:#010x})"),
            1,
            |arena, ops| {
                let x = arena.push_unary(OpKind::Bits, ops[0]);
                let lo = arena.push_lit(Lit::Int(m0 as i32));
                let hi = arena.push_lit(Lit::Int(m1 as i32));
                arena.push_ternary(OpKind::BitMatOr, lo, hi, x)
            },
            &inputs,
            |x, _| {
                (0..32).fold(0, |y, bit| {
                    let (k, r) = (bit / 8, bit % 8);
                    let entry = |c: u32| (matrix >> (8 * c + r)) as u32 & (x >> (8 * k + c)) & 1;
                    y | (0..8).map(entry).fold(0, |a, b| a | b) << bit
                })
            },
        );
    }
}

/// A word constant reaches the lane as its bits on every op, including the
/// two that are `0.0` and `-0.0` as reals.
#[test]
fn a_word_constant_is_its_bits() {
    for word in [0, i32::MIN, -1, 1, 0x7FC0_0001, 0x7F80_0001] {
        check(
            &format!("xor {word:#010x}"),
            1,
            |arena, ops| {
                let x = arena.push_unary(OpKind::Bits, ops[0]);
                let constant = arena.push_lit(Lit::Int(word));
                arena.push_binary(OpKind::BitXor, x, constant)
            },
            &every_kind_of_pattern(),
            |x, _| x ^ word as u32,
        );
    }
}

/// `⊕ₖ (a · k) ^ b` over `range`: a word body that varies with both the lane
/// and the index, whose products wrap.
fn fold_of_words(
    monoid: Monoid,
    range: std::ops::Range<u64>,
) -> impl Fn(&mut ExprArena, &[ExprId]) -> ExprId {
    move |arena, ops| {
        let a = arena.push_unary(OpKind::Bits, ops[0]);
        let b = arena.push_unary(OpKind::Bits, ops[1]);
        let binder = Binder::from_slot(0).expect("slot 0 exists");
        let index = arena.push_var(binder.var());
        let k = arena.push_unary(OpKind::TruncToInt, index);
        let scaled = arena.push_binary(OpKind::IMul, a, k);
        let body = arena.push_binary(OpKind::BitXor, scaled, b);
        arena.push_monoid_fold(
            (monoid, binder),
            [Bound::Lit(range.start), Bound::Lit(range.end)],
            body,
        )
    }
}

/// The algebra a word fold folds under: `Int::sum_over`, `Bits::xor_over`,
/// `Cost::sum_over` and `Cost::min_over` are the only ways to the four word
/// monoids.
fn folds_under(word: &Bits) -> Monoid {
    let kernel = word.clone().into_kernel();
    let node = kernel.term().node();
    let (ExprData::Fold(_), &[_, step, ..]) = (node.get(), &*node.kids()) else {
        panic!("a fold builds a Fold");
    };
    let ExprData::Op(op) = *step else {
        panic!("a monoid fold's step is its op");
    };
    Monoid::of(op).expect("a monoid op")
}

/// The word folds against a Rust loop: an empty range is the identity, `0` or
/// for the minimum `u32::MAX`, and the rest are one term, a few (which the
/// optimizer unrolls), an odd count, and enough that a loop survives.
#[test]
fn a_word_fold_is_the_loop_it_says() {
    for (name, monoid, identity, combine) in [
        (
            "isum",
            folds_under(&Int::sum_over(0..2, |_| Int::constant(1)).bits()),
            0,
            u32::wrapping_add as fn(u32, u32) -> u32,
        ),
        (
            "xor",
            folds_under(&Bits::xor_over(0..2, |_| Bits::constant(1))),
            0,
            |a, b| a ^ b,
        ),
        // `Bits::or_over`: the or of words is `ANY`'s bitwise or, from the
        // all-clear lane.
        ("or", Monoid::ANY, 0, |a, b| a | b),
        (
            "saturating sum",
            folds_under(&Cost::sum_over(0..2, |_| Cost::constant(1)).bits()),
            0,
            u32::saturating_add,
        ),
        (
            "umin",
            folds_under(&Cost::min_over(0..2, |_| Cost::constant(1)).bits()),
            u32::MAX,
            u32::min,
        ),
    ] {
        for range in [0..0, 5..5, 0..1, 3..4, 0..4, 1..8, 0..64, 7..1000] {
            let build = fold_of_words(monoid, range.clone());
            check(
                &format!("{name} over {range:?}"),
                2,
                &build,
                &word_pairs(),
                |a, b| {
                    range
                        .clone()
                        .map(|k| a.wrapping_mul(k as u32) ^ b)
                        .fold(identity, combine)
                },
            );
        }
    }
}
