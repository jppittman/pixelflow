//! Word legalization. The optional instructions are `Lookup`,
//! `Popcount`, `UAddSat`, the bit matrix products `BitMatXor` and `BitMatOr`,
//! and the byte dot products `IDot`, `UDot` and `UIDot`.
//!
//! Each has one expansion into word arithmetic, written here and nowhere else,
//! and a target with an instruction for it keeps it instead. Which one a
//! target has is the caller's `keep`, asked once per node of the input, before
//! anything is rebuilt, so it may read a table it computed over that arena (a
//! `Lookup`'s row may vary by lane, which no byte shuffle can take). A kept
//! `Lookup` becomes `RawLookup` over the row's first word and its masked
//! operand; every other kept op stays as it is. Neither is a
//! fallback: both forms compute the same word for every input.
//!
//! `UIDot` has a third form, for a target with the signed product and not the
//! mixed one ([`MixedDot::ThroughSigned`]): two `IDot`s, which that target
//! keeps. The identity is stated here so that no backend restates it, and its
//! second term reads one operand alone, so it is placed by that operand's
//! variance like any other node.
//!
//! The expansions read only `Gather`, the shifts, `BitAnd`, `BitOr`,
//! `BitXor`, `IAdd`, `ISub`, `IMul` and `UMin`, so they run before
//! `expand_gather` and every backend emits what they leave.
//!
//! A fold's operation is not a node, so no pass over nodes can rewrite it: a
//! backend that lacks `UAddSat` combines a `Monoid::SATURATING_SUM` fold's
//! accumulator through [`saturating_add_in_words`], the same expansion.

use alloc::collections::BTreeSet;

use super::{LoweringTarget, MixedDot, buffer_of, rebuild_arena_from, row_start};
use crate::ir::arena::{ExprArena, ExprId};
use crate::ir::dag::Node;
use crate::ir::expr::ExprData;
use crate::ir::kernel::{LOOKUP_WORDS, assert_lookup_table};
use crate::ir::kind::OpKind;
use crate::ir::lit::Lit;

/// Bytes in a word, and so in each of a `Lookup` row's words.
const BYTES: u32 = 4;
/// Entries in a `Lookup` row, a byte each.
const ENTRIES: u32 = LOOKUP_WORDS * BYTES;
/// Bits in the nibble that names an entry.
const NIBBLE_BITS: u32 = ENTRIES.ilog2();
/// The low four bits of every byte: the index each byte of a `Lookup`
/// operand selects with.
const NIBBLES: i32 = 0x0f0f_0f0f;
/// The low bit of every byte.
const LOW_BITS: i32 = 0x0101_0101;
/// One byte, all ones.
const BYTE: i32 = 0xff;

/// Whether `node` is one of the ops this pass decides about.
fn is_optional(node: Node<'_, ExprData>) -> bool {
    matches!(
        node.get(),
        ExprData::Op(
            OpKind::Lookup
                | OpKind::Popcount
                | OpKind::UAddSat
                | OpKind::BitMatXor
                | OpKind::BitMatOr
                | OpKind::IDot
                | OpKind::UDot
                | OpKind::UIDot
        )
    )
}

/// In `Z/(2^32)`, `x + 0 = 0 + x = x` and `x * 1 = 1 * x = x`. Only the
/// literal disappears, so even a guarded table read still has its reader.
fn wrapping_unit(data: &ExprData) -> Option<Lit> {
    match data {
        ExprData::Op(OpKind::IAdd) => Some(Lit::Int(0)),
        ExprData::Op(OpKind::IMul) => Some(Lit::Int(1)),
        _ => None,
    }
}

fn needs_lowering(node: Node<'_, ExprData>) -> bool {
    is_optional(node)
        || wrapping_unit(node.get())
            .is_some_and(|unit| node.children().any(|child| *child == ExprData::Const(unit)))
}

impl LoweringTarget {
    /// Eliminate wrapping units and expand optional operations unless the
    /// target keeps them. Only optional operations are submitted to `keep`.
    pub(super) fn expand_words_owned(
        self,
        arena: &ExprArena,
        root: ExprId,
        keep: &dyn Fn(Node<'_, ExprData>) -> bool,
    ) -> (ExprArena, ExprId) {
        let mixed_dot = self.mixed_dot;
        if !arena.dag().iter().any(needs_lowering) {
            return (arena.clone(), root);
        }
        let kept: BTreeSet<ExprId> = arena
            .dag()
            .iter()
            .filter(|&node| is_optional(node) && keep(node))
            .map(|node| arena.id_of(node))
            .collect();
        let mut owned = arena.clone();
        let root = rebuild_arena_from(&mut owned, root, |arena, id, data, kids| {
            let kept = kept.contains(&id);
            match (data, kids) {
                (ExprData::Op(OpKind::Lookup), &[buf, row, x]) if kept => {
                    Some(raw_lookup(arena, [buf, row, x]))
                }
                (ExprData::Op(OpKind::Lookup), &[buf, row, x]) => {
                    Some(lookup_in_words(arena, [buf, row, x]))
                }
                (ExprData::Op(OpKind::Popcount), &[x]) if !kept => {
                    Some(popcount_in_words(arena, x))
                }
                (ExprData::Op(OpKind::UAddSat), &[a, b]) if !kept => {
                    let ones = word(arena, !0);
                    let push = |op, a, b| Ok::<_, !>(arena.push_binary(op, a, b));
                    let Ok(sum) = saturating_add_in_words([a, b], ones, push);
                    Some(sum)
                }
                (ExprData::Op(OpKind::BitMatXor), &[m0, m1, x]) if !kept => {
                    Some(bit_matrix_in_words(arena, [m0, m1, x], OpKind::BitXor))
                }
                (ExprData::Op(OpKind::BitMatOr), &[m0, m1, x]) if !kept => {
                    Some(bit_matrix_in_words(arena, [m0, m1, x], OpKind::BitOr))
                }
                (ExprData::Op(OpKind::IDot), &[acc, a, b]) if !kept => Some(dot_in_words(
                    arena,
                    acc,
                    [
                        ByteOperand {
                            word: a,
                            sign: DotSign::Signed,
                        },
                        ByteOperand {
                            word: b,
                            sign: DotSign::Signed,
                        },
                    ],
                )),
                (ExprData::Op(OpKind::UDot), &[acc, a, b]) if !kept => Some(dot_in_words(
                    arena,
                    acc,
                    [
                        ByteOperand {
                            word: a,
                            sign: DotSign::Unsigned,
                        },
                        ByteOperand {
                            word: b,
                            sign: DotSign::Unsigned,
                        },
                    ],
                )),
                (ExprData::Op(OpKind::UIDot), &[acc, a, b]) if !kept => Some(match mixed_dot {
                    MixedDot::Words => dot_in_words(
                        arena,
                        acc,
                        [
                            ByteOperand {
                                word: a,
                                sign: DotSign::Unsigned,
                            },
                            ByteOperand {
                                word: b,
                                sign: DotSign::Signed,
                            },
                        ],
                    ),
                    MixedDot::ThroughSigned => mixed_dot_through_signed(arena, [acc, a, b]),
                }),
                (_, &[a, b]) => {
                    let unit = wrapping_unit(data)?;
                    match (arena.at(a).get(), arena.at(b).get()) {
                        (ExprData::Const(Lit::Mask(_) | Lit::Real(_)), _)
                        | (_, ExprData::Const(Lit::Mask(_) | Lit::Real(_))) => None,
                        (ExprData::Const(c), _) if *c == unit => Some(b),
                        (_, ExprData::Const(c)) if *c == unit => Some(a),
                        _ => None,
                    }
                }
                _ => None,
            }
        });
        (owned, root)
    }
}

/// A literal word.
fn word(arena: &mut ExprArena, value: i32) -> ExprId {
    arena.push_lit(Lit::Int(value))
}

/// `x` shifted right by `bits`, `x` itself at zero.
fn shr(arena: &mut ExprArena, x: ExprId, bits: u32) -> ExprId {
    if bits == 0 {
        return x;
    }
    let count = arena.push_const(bits as f32);
    arena.push_binary(OpKind::Shr, x, count)
}

/// `x & mask` for a literal mask.
fn masked(arena: &mut ExprArena, x: ExprId, mask: i32) -> ExprId {
    let mask = word(arena, mask);
    arena.push_binary(OpKind::BitAnd, x, mask)
}

/// The kept form: `RawLookup` over the clamped row's first word, the operand
/// masked to its nibbles, which is the domain `RawLookup` states.
fn raw_lookup(arena: &mut ExprArena, [buf, row, x]: [ExprId; 3]) -> ExprId {
    let decl = buffer_of(arena, buf);
    assert_lookup_table(&decl);
    let start = row_start(arena, decl, row);
    let nibbles = masked(arena, x, NIBBLES);
    arena.push_ternary(OpKind::RawLookup, buf, start, nibbles)
}

#[derive(Copy, Clone)]
enum DotSign {
    Signed,
    Unsigned,
}

#[derive(Copy, Clone)]
struct ByteOperand {
    word: ExprId,
    sign: DotSign,
}

/// Extract byte `k` of `operand.word` as an unsigned or sign-extended 32-bit word.
/// Sign extension uses `(b ^ 0x80) - 0x80`, which works identically for
/// logical and arithmetic right shifts.
fn dot_byte(arena: &mut ExprArena, operand: ByteOperand, k: u32) -> ExprId {
    let raw = byte(arena, operand.word, k);
    match operand.sign {
        DotSign::Unsigned => raw,
        DotSign::Signed => {
            let bias = word(arena, 0x80);
            let shifted = arena.push_binary(OpKind::BitXor, raw, bias);
            arena.push_binary(OpKind::ISub, shifted, bias)
        }
    }
}

/// Exact 4-byte dot product accumulated into `acc` using word arithmetic:
/// `acc + sum_{k=0..4} extend(a_k) * extend(b_k)`.
fn dot_in_words(arena: &mut ExprArena, acc: ExprId, [a, b]: [ByteOperand; 2]) -> ExprId {
    (0..BYTES).fold(acc, |sum, k| {
        let ba = dot_byte(arena, a, k);
        let bb = dot_byte(arena, b, k);
        let prod = arena.push_binary(OpKind::IMul, ba, bb);
        arena.push_binary(OpKind::IAdd, sum, prod)
    })
}

/// The high bit of every byte: what turns an unsigned byte into the signed
/// byte 128 below it.
const HIGH_BITS: i32 = 0x8080_8080_u32 as i32;
/// The power of two that bias is.
const BIAS_SHIFT: u32 = 7;

/// `UIDot(acc, a, b)` through `IDot` ([`MixedDot::ThroughSigned`]).
///
/// Each unsigned byte of `a` is `s + 128`, with `s` the signed reading of the
/// same byte of `a ^ HIGH_BITS`. So the product is the signed one over those
/// bytes, plus 128 times the sum of `b`'s signed bytes, which is the signed
/// product of `b` with a word of ones, shifted. Every step wraps as the
/// definition does, so the two agree on every bit pattern.
fn mixed_dot_through_signed(arena: &mut ExprArena, [acc, a, b]: [ExprId; 3]) -> ExprId {
    let signed = {
        let bias = word(arena, HIGH_BITS);
        arena.push_binary(OpKind::BitXor, a, bias)
    };
    let main = arena.push_ternary(OpKind::IDot, acc, signed, b);
    let byte_sum = {
        let zero = word(arena, 0);
        let ones = word(arena, LOW_BITS);
        arena.push_ternary(OpKind::IDot, zero, ones, b)
    };
    let count = arena.push_const(BIAS_SHIFT as f32);
    let correction = arena.push_binary(OpKind::Shl, byte_sum, count);
    arena.push_binary(OpKind::IAdd, main, correction)
}

/// Byte `k` of `word`, alone in the low byte.
fn byte(arena: &mut ExprArena, word: ExprId, k: u32) -> ExprId {
    let shifted = shr(arena, word, 8 * k);
    if k == BYTES - 1 {
        return shifted;
    }
    masked(arena, shifted, BYTE)
}

/// A bit matrix product in word arithmetic, every byte of `x` at once: the
/// columns that each byte picks, joined by `join`.
///
/// Column `c` is byte `c` of the matrix, and bit `c` of every byte of `x`,
/// moved to that byte's low bit, says whether the byte picks it. The product
/// of the two words is the column in each byte that does and zero in each that
/// does not: a byte's term is the column or nothing, so it never carries into
/// the next.
///
/// Taking the eight columns apart reads the matrix and nothing else, so it is
/// placed by the matrix's variance and leaves every loop the matrix is the
/// same in. Four ops a column are left per operand.
fn bit_matrix_in_words(arena: &mut ExprArena, [m0, m1, x]: [ExprId; 3], join: OpKind) -> ExprId {
    let [first, rest @ ..]: [ExprId; 2 * BYTES as usize] = core::array::from_fn(|c| {
        let c = c as u32;
        let column = byte(arena, [m0, m1][(c / BYTES) as usize], c % BYTES);
        let bits = shr(arena, x, c);
        let picks = masked(arena, bits, LOW_BITS);
        arena.push_binary(OpKind::IMul, picks, column)
    });
    rest.into_iter()
        .fold(first, |sum, term| arena.push_binary(join, sum, term))
}

/// A `Lookup` in word arithmetic, every byte at once.
///
/// The row's four words are read with `Gather`, which clamps the row as
/// `Lookup` says. Entry `j` is splatted into every byte (`byte · 0x01010101`),
/// and each byte of the operand picks among the sixteen splats by a tree of
/// fifteen selects, one level per bit of its nibble. A select is
/// `a ^ ((a ^ b) & m)`, with `m` that bit spread over its byte
/// (`bit · 0xff`), so no byte's choice reaches another's.
fn lookup_in_words(arena: &mut ExprArena, [buf, row, x]: [ExprId; 3]) -> ExprId {
    let decl = buffer_of(arena, buf);
    assert_lookup_table(&decl);
    let words: [ExprId; LOOKUP_WORDS as usize] = core::array::from_fn(|column| {
        let column = arena.push_const(column as f32);
        let read = arena.push_ternary(OpKind::Gather, buf, column, row);
        arena.push_unary(OpKind::Bits, read)
    });
    let spread = word(arena, LOW_BITS);
    let mut candidates: alloc::vec::Vec<ExprId> = (0..ENTRIES)
        .map(|entry| {
            let byte = byte(arena, words[(entry / BYTES) as usize], entry % BYTES);
            arena.push_binary(OpKind::IMul, byte, spread)
        })
        .collect();
    let nibbles = masked(arena, x, NIBBLES);
    let ones = word(arena, BYTE);
    for bit in 0..NIBBLE_BITS {
        let shifted = shr(arena, nibbles, bit);
        let low = masked(arena, shifted, LOW_BITS);
        let select = arena.push_binary(OpKind::IMul, low, ones);
        candidates = candidates
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&[unset, set]| {
                let differ = arena.push_binary(OpKind::BitXor, unset, set);
                let flip = arena.push_binary(OpKind::BitAnd, differ, select);
                arena.push_binary(OpKind::BitXor, unset, flip)
            })
            .collect();
    }
    let [chosen] = candidates[..] else {
        unreachable!("four levels halve sixteen entries to one")
    };
    chosen
}

/// `Popcount` in word arithmetic: pairs, then nibbles, then bytes, summed by
/// a multiply into the top byte.
fn popcount_in_words(arena: &mut ExprArena, x: ExprId) -> ExprId {
    let halves = shr(arena, x, 1);
    let odd = masked(arena, halves, 0x5555_5555);
    let pairs = arena.push_binary(OpKind::ISub, x, odd);
    let low = masked(arena, pairs, 0x3333_3333);
    let high = shr(arena, pairs, 2);
    let high = masked(arena, high, 0x3333_3333);
    let quads = arena.push_binary(OpKind::IAdd, low, high);
    let upper = shr(arena, quads, 4);
    let octets = arena.push_binary(OpKind::IAdd, quads, upper);
    let bytes = masked(arena, octets, NIBBLES);
    let spread = word(arena, LOW_BITS);
    let total = arena.push_binary(OpKind::IMul, bytes, spread);
    shr(arena, total, 24)
}

/// `UAddSat` in word arithmetic: `a + min(b, !a)`, the min unsigned.
///
/// `!a` is `2^32 - 1 - a`, the room above `a`. Where `b` fits in it, the min
/// is `b` and `a + b` does not wrap; where it does not, the min is the room
/// and the sum is `2^32 - 1`. Both are `min(a + b, 2^32 - 1)`, and no other
/// case is left.
///
/// Generic over what an operand is, because it has two callers: the pass
/// above builds nodes, and a backend's loop combines a fold's accumulator,
/// which no node holds. `ones` is the all-ones word and `op` builds one binary
/// word op.
///
/// # Errors
///
/// The first `op` returns.
pub fn saturating_add_in_words<T: Copy, E>(
    [a, b]: [T; 2],
    ones: T,
    mut op: impl FnMut(OpKind, T, T) -> Result<T, E>,
) -> Result<T, E> {
    let room = op(OpKind::BitXor, a, ones)?;
    let fits = op(OpKind::UMin, b, room)?;
    op(OpKind::IAdd, a, fits)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wrapping_units_leave_the_same_word_in_either_order() {
        let mut arena = ExprArena::new();
        let x = arena.push_var(0);
        let bits = arena.push_unary(OpKind::Bits, x);
        let zero = word(&mut arena, 0);
        let one = word(&mut arena, 1);
        let product = arena.push_binary(OpKind::IMul, one, bits);
        let sum = arena.push_binary(OpKind::IAdd, product, zero);
        let unit = arena.push_binary(OpKind::IAdd, zero, one);
        let scaled = arena.push_binary(OpKind::IMul, sum, unit);
        let root = arena.push_binary(OpKind::IAdd, zero, scaled);
        for target in [LoweringTarget::CPU, LoweringTarget::GPU] {
            let (out, output) = target.expand_words_owned(&arena, root, &|_| {
                panic!("wrapping units have no target choice")
            });
            assert!(out.at(output).subtree_eq(arena.at(bits)));
        }
    }

    #[test]
    fn only_typed_wrapping_units_disappear() {
        let mut arena = ExprArena::new();
        let x = arena.push_var(0);
        let bits = arena.push_unary(OpKind::Bits, x);
        let zero = word(&mut arena, 0);
        let one = word(&mut arena, 1);
        for (op, operand, literal) in [
            (OpKind::IAdd, bits, Lit::Mask(false)),
            (OpKind::IAdd, bits, Lit::Real(0.0)),
            (OpKind::IMul, bits, Lit::Real(f32::from_bits(1))),
            (OpKind::IAdd, zero, Lit::Mask(false)),
            (OpKind::IMul, one, Lit::Real(1.0)),
        ] {
            let constant = arena.push_lit(literal);
            assert!(
                arena.try_push_binary(op, operand, constant).is_err(),
                "{op:?} must reject {literal:?} at construction time"
            );
        }
        for (op, operand, literal) in [
            (OpKind::IMul, bits, Lit::Int(0)),
            (OpKind::IAdd, bits, Lit::Int(1)),
            (OpKind::Add, x, Lit::Real(0.0)),
            (OpKind::Mul, x, Lit::Real(1.0)),
        ] {
            let constant = arena.push_lit(literal);
            let root = arena.push_binary(op, operand, constant);
            let (out, output) = LoweringTarget::CPU.expand_words_owned(&arena, root, &|_| false);
            assert!(
                out.at(output).subtree_eq(arena.at(root)),
                "{op:?} with {literal:?}"
            );
        }
    }

    /// The expansion is the op's meaning, evaluated by the folder on every
    /// pair of words around each power of two, where a carry, a sign or the
    /// ceiling could go wrong, and against `u64` arithmetic, which holds the
    /// sum exactly.
    #[test]
    fn a_saturating_add_in_words_is_the_saturating_add() {
        let edges: alloc::vec::Vec<u32> = (0..32)
            .flat_map(|bit| {
                let power = 1u32 << bit;
                [
                    power - 1,
                    power,
                    power.wrapping_add(1),
                    !power,
                    power.wrapping_neg(),
                ]
            })
            .collect();
        let int = |word: u32| Lit::Int(word as i32);
        for &a in &edges {
            for &b in &edges {
                let exact = (u64::from(a) + u64::from(b)).min(u64::from(u32::MAX)) as u32;
                let expanded = saturating_add_in_words([int(a), int(b)], int(!0), |op, a, b| {
                    op.eval_binary(a, b).ok_or(op)
                });
                assert_eq!(expanded, Ok(int(exact)), "{a:#x} + {b:#x}");
                assert_eq!(
                    OpKind::UAddSat.eval_binary(int(a), int(b)),
                    Some(int(exact)),
                    "{a:#x} + {b:#x}"
                );
            }
        }
    }

    /// The same expansion with eight-bit words, for all 65,536 pairs: the
    /// argument does not read the width, so this is it exhaustively.
    #[test]
    fn the_expansion_is_exact_for_every_pair_of_bytes() {
        for a in 0..=u8::MAX {
            for b in 0..=u8::MAX {
                let Ok(sum) = saturating_add_in_words([a, b], u8::MAX, |op, a, b| {
                    Ok::<_, !>(match op {
                        OpKind::BitXor => a ^ b,
                        OpKind::UMin => a.min(b),
                        OpKind::IAdd => a.wrapping_add(b),
                        other => panic!("{other:?} is not in the expansion"),
                    })
                });
                assert_eq!(sum, a.saturating_add(b), "{a} + {b}");
            }
        }
    }

    /// The word a closed term of word ops evaluates to, by each op's own
    /// meaning (`OpKind::eval_*`).
    fn eval_expr(arena: &ExprArena, id: ExprId) -> i32 {
        let node = arena.at(id);
        let kids: alloc::vec::Vec<ExprId> =
            node.children().map(|child| arena.id_of(child)).collect();
        match (node.get(), kids.as_slice()) {
            (ExprData::Const(Lit::Int(v)), _) => *v,
            (ExprData::Const(Lit::Real(v)), _) => *v as i32,
            (ExprData::Op(op), &[a]) => match op.eval_unary(Lit::Int(eval_expr(arena, a))) {
                Some(Lit::Int(v)) => v,
                other => panic!("unexpected unary result for {op:?}: {other:?}"),
            },
            (ExprData::Op(op), &[a, b]) => {
                let va = Lit::Int(eval_expr(arena, a));
                let vb = match op {
                    OpKind::Shr | OpKind::Shl => Lit::Real(eval_expr(arena, b) as f32),
                    _ => Lit::Int(eval_expr(arena, b)),
                };
                match op.eval_binary(va, vb) {
                    Some(Lit::Int(v)) => v,
                    other => panic!("unexpected binary result for {op:?}: {other:?}"),
                }
            }
            (ExprData::Op(op), &[a, b, c]) => {
                let [a, b, c] = [a, b, c].map(|kid| Lit::Int(eval_expr(arena, kid)));
                match op.eval_ternary(a, b, c) {
                    Some(Lit::Int(v)) => v,
                    other => panic!("unexpected ternary result for {op:?}: {other:?}"),
                }
            }
            other => panic!("unexpected node in dot expansion: {other:?}"),
        }
    }

    /// Every op a term reads, from `id` down.
    fn ops_under(arena: &ExprArena, id: ExprId, ops: &mut alloc::vec::Vec<OpKind>) {
        let node = arena.at(id);
        if let ExprData::Op(op) = *node {
            ops.push(op);
        }
        for child in node.children() {
            ops_under(arena, arena.id_of(child), ops);
        }
    }

    /// Accumulator and operand words that reach every sign and the wrap.
    const DOT_CASES: [(i32, i32, i32); 6] = [
        (0, 0x0102_0304, 0x0506_0708),
        (100, 0xFF80_7F01_u32 as i32, 0xFE81_80FF_u32 as i32),
        (-50, 0x8080_8080_u32 as i32, 0x7F7F_7F7F),
        (i32::MAX, -1, -1),
        (i32::MIN, -1, 0x8080_8080_u32 as i32),
        (7, 0x00FF_807F, 0x80FF_7F00_u32 as i32),
    ];

    /// The signed form of the mixed product is the mixed product, on every
    /// case and with the accumulator wrapping: the identity a target with
    /// `IDot` alone is handed.
    #[test]
    fn the_mixed_dot_through_the_signed_one_is_the_mixed_dot() {
        for (acc, a, b) in DOT_CASES {
            let mut arena = ExprArena::new();
            let ids = [acc, a, b].map(|v| arena.push_lit(Lit::Int(v)));
            let through = mixed_dot_through_signed(&mut arena, ids);
            let want = match OpKind::UIDot.eval_ternary(Lit::Int(acc), Lit::Int(a), Lit::Int(b)) {
                Some(Lit::Int(v)) => v,
                other => panic!("UIDot has no word meaning here: {other:?}"),
            };
            assert_eq!(
                eval_expr(&arena, through),
                want,
                "UIDot({acc}, {a:#x}, {b:#x})"
            );
        }
    }

    /// Which form a `UIDot` the target does not keep is written in is the
    /// target's `MixedDot`, and the signed form leaves `IDot`s standing.
    #[test]
    fn an_unkept_mixed_dot_is_written_as_its_target_says() {
        let ops_of = |mixed_dot| {
            let mut arena = ExprArena::new();
            let [acc, a, b] = [1, 2, 3].map(|v| arena.push_lit(Lit::Int(v)));
            let root = arena.push_ternary(OpKind::UIDot, acc, a, b);
            let target = LoweringTarget {
                mixed_dot,
                ..LoweringTarget::CPU
            };
            let (out, root) = target.expand_words_owned(&arena, root, &|_| false);
            let mut ops = alloc::vec::Vec::new();
            ops_under(&out, root, &mut ops);
            ops
        };
        let words = ops_of(MixedDot::Words);
        assert!(!words.contains(&OpKind::IDot) && !words.contains(&OpKind::UIDot));
        let signed = ops_of(MixedDot::ThroughSigned);
        assert!(signed.contains(&OpKind::IDot) && !signed.contains(&OpKind::UIDot));
        assert!(
            !signed.contains(&OpKind::IMul),
            "no byte product is spelled out"
        );
    }

    #[test]
    fn dot_products_expand_to_exact_word_arithmetic() {
        let cases = DOT_CASES;

        for (op, a_sign, b_sign) in [
            (OpKind::IDot, DotSign::Signed, DotSign::Signed),
            (OpKind::UDot, DotSign::Unsigned, DotSign::Unsigned),
            (OpKind::UIDot, DotSign::Unsigned, DotSign::Signed),
        ] {
            for (acc, a, b) in cases {
                let mut arena = ExprArena::new();
                let acc_id = arena.push_lit(Lit::Int(acc));
                let a_id = arena.push_lit(Lit::Int(a));
                let b_id = arena.push_lit(Lit::Int(b));
                let expanded = dot_in_words(
                    &mut arena,
                    acc_id,
                    [
                        ByteOperand {
                            word: a_id,
                            sign: a_sign,
                        },
                        ByteOperand {
                            word: b_id,
                            sign: b_sign,
                        },
                    ],
                );
                let got = eval_expr(&arena, expanded);
                let want = match op.eval_ternary(Lit::Int(acc), Lit::Int(a), Lit::Int(b)) {
                    Some(Lit::Int(v)) => v,
                    other => panic!("unexpected eval_ternary for {op:?}: {other:?}"),
                };
                assert_eq!(got, want, "{op:?}({acc}, {a:#x}, {b:#x})");
            }
        }
    }
}
