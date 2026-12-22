//! The table ops a target may or may not have an instruction for: `Lookup`
//! and `Popcount`.
//!
//! Each has one expansion into word arithmetic, written here and nowhere else,
//! and a target with an instruction for it keeps it instead. Which one a
//! target has is the caller's `keep`, asked once per node of the input, before
//! anything is rebuilt, so it may read a table it computed over that arena (a
//! `Lookup`'s row may vary by lane, which no byte shuffle can take). A kept
//! `Lookup` becomes `RawLookup` over the row's first word and its masked
//! operand; a kept `Popcount` stays as it is. Neither is a fallback: both forms
//! compute the same word for every input.
//!
//! The expansions read only `Gather`, the shifts, `BitAnd`, `BitXor`, `IAdd`,
//! `ISub` and `IMul`, so they run before `expand_gather` and every backend
//! emits what they leave.

use alloc::collections::BTreeSet;

use super::{buffer_of, rebuild_arena_from, row_start};
use crate::arena::{ExprArena, ExprId};
use crate::dag::Node;
use crate::expr::ExprData;
use crate::kind::OpKind;
use crate::lit::Lit;

/// Bytes in a word, and so in each of a `Lookup` row's words.
const BYTES: u32 = 4;
/// Entries in a `Lookup` row: four words of four bytes.
const ENTRIES: u32 = 16;
/// The low four bits of every byte: the index each byte of a `Lookup`
/// operand selects with.
const NIBBLES: i32 = 0x0f0f_0f0f;
/// The low bit of every byte.
const LOW_BITS: i32 = 0x0101_0101;
/// One byte, all ones.
const BYTE: i32 = 0xff;

/// Whether `node` is one of the ops this pass decides about.
fn is_table_op(node: Node<'_, ExprData>) -> bool {
    matches!(node.get(), ExprData::Op(OpKind::Lookup | OpKind::Popcount))
}

/// Every `Lookup` and `Popcount` of `arena`, each kept where `keep` says the
/// target has an instruction for it and written in word arithmetic where it
/// does not. The identity when the arena holds neither.
pub(super) fn expand_words_owned(
    arena: &ExprArena,
    root: ExprId,
    keep: &dyn Fn(Node<'_, ExprData>) -> bool,
) -> (ExprArena, ExprId) {
    if !arena.dag().iter().any(is_table_op) {
        return (arena.clone(), root);
    }
    let kept: BTreeSet<ExprId> = arena
        .dag()
        .iter()
        .filter(|&node| is_table_op(node) && keep(node))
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
            (ExprData::Op(OpKind::Popcount), &[x]) if !kept => Some(popcount_in_words(arena, x)),
            _ => None,
        }
    });
    (owned, root)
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
    assert_eq!(
        decl.width, BYTES,
        "a Lookup's table is four words wide, one row of sixteen bytes"
    );
    let start = row_start(arena, decl, row);
    let nibbles = masked(arena, x, NIBBLES);
    arena.push_ternary(OpKind::RawLookup, buf, start, nibbles)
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
    assert_eq!(
        decl.width, BYTES,
        "a Lookup's table is four words wide, one row of sixteen bytes"
    );
    let words: [ExprId; BYTES as usize] = core::array::from_fn(|column| {
        let column = arena.push_const(column as f32);
        let read = arena.push_ternary(OpKind::Gather, buf, column, row);
        arena.push_unary(OpKind::Bits, read)
    });
    let spread = word(arena, LOW_BITS);
    let mut candidates: alloc::vec::Vec<ExprId> = (0..ENTRIES)
        .map(|entry| {
            let shifted = shr(arena, words[(entry / BYTES) as usize], 8 * (entry % BYTES));
            let byte = if entry % BYTES == BYTES - 1 {
                shifted
            } else {
                masked(arena, shifted, BYTE)
            };
            arena.push_binary(OpKind::IMul, byte, spread)
        })
        .collect();
    let nibbles = masked(arena, x, NIBBLES);
    let ones = word(arena, BYTE);
    for bit in 0..BYTES {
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
