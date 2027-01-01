//! Finite residuals shared by IR construction, guard analysis and word search.
use crate::ir::dag::{Builder, Id};
use crate::ir::{ExprData, Lit, Node, OpKind as O, variance::Residual};
use alloc::collections::{BTreeMap, BTreeSet};

/// One bit of a u32 per assignment. Shared with the demand cofactor tests.
pub(crate) const COLUMNS: [u32; 5] = [
    0xaaaa_aaaa,
    0xcccc_cccc,
    0xf0f0_f0f0,
    0xff00_ff00,
    0xffff_0000,
];

/// A block is a bitset of bound assignments, in original wire positions.
/// Start indiscrete and split by every observation of every reader.
/// No ordering or linearity assumption about the resulting classes.
pub(crate) struct Partition {
    pub(crate) bound: u8,
    pub(crate) blocks: Vec<u32>,
}

impl Partition {
    fn new(bound: u8) -> Self {
        assert!(bound < 32);
        Self {
            bound,
            blocks: vec![cofactor(u32::MAX, 31 ^ bound, 0)],
        }
    }

    pub(crate) fn refine(&mut self, bits: u32) {
        let free = 31 ^ self.bound;
        let mut f = 0;
        loop {
            let yes = bits >> f;
            for i in 0..self.blocks.len() {
                let block = self.blocks[i];
                let part = block & yes;
                if part != 0 && part != block {
                    self.blocks[i] = block ^ part;
                    self.blocks.push(part);
                }
            }
            if f == free || self.blocks.len() == 1 << self.bound.count_ones() {
                break;
            }
            f = f.wrapping_sub(free) & free;
        }
    }

    // A wire varies precisely when flipping it crosses a class boundary.
    pub(crate) fn support(&self) -> u8 {
        COLUMNS.iter().enumerate().fold(0, |mask, (i, &ones)| {
            let d = 1 << i;
            if self.bound & d != 0 && self.blocks.iter().any(|&b| ((b & ones) >> d) != b & !ones) {
                mask | d
            } else {
                mask
            }
        })
    }

    pub(crate) fn joint(bound: u8, readers: &[u32]) -> Self {
        let mut p = Self::new(bound);
        for &bits in readers {
            p.refine(bits);
        }
        p.blocks.sort_unstable_by_key(|m| m.trailing_zeros());
        p
    }
}

pub(crate) fn cofactor(bits: u32, mut bound: u8, b: u8) -> u32 {
    assert!(bound < 32 && b & !bound == 0);
    let mut row = bits >> b;
    while bound != 0 {
        row &= !COLUMNS[bound.trailing_zeros() as usize];
        bound &= bound - 1;
    }
    row
}

pub(crate) fn classes(bits: u32, bound: u8) -> Vec<(u32, u32)> {
    Partition::joint(bound, &[bits])
        .blocks
        .into_iter()
        .map(|m| (cofactor(bits, bound, m.trailing_zeros() as u8), m))
        .collect()
}

pub(crate) fn predicate_support(bits: u32, width: usize) -> u8 {
    assert!(width <= COLUMNS.len());
    Partition::joint((1 << width) - 1, &[bits]).support()
}

#[derive(Clone, Copy)]
pub(crate) enum Step<I> {
    Port,
    Literal(i32),
    Binary(O, [I; 2]),
    Select([I; 3]),
}
pub(crate) type Circuit<I> = Residual<Vec<(I, Step<I>)>, I>;

impl<I: Copy + Ord> Circuit<I> {
    pub(crate) fn read(root: I, mut step: impl FnMut(I) -> Option<Step<I>>) -> Option<Self> {
        let mut state = BTreeMap::new();
        let mut key = BTreeSet::new();
        let mut source = Vec::new();
        let mut stack = vec![(root, None)];
        while let Some((id, emit)) = stack.pop() {
            if let Some(op) = emit {
                state.insert(id, true);
                source.push((id, op));
                continue;
            }
            match state.get(&id) {
                Some(true) => continue,
                Some(false) => return None, // cyclic e-class
                None => {}
            }
            let op = step(id)?;
            if matches!(op, Step::Port) {
                key.insert(id);
                if key.len() > COLUMNS.len() {
                    return None;
                }
                state.insert(id, true);
                continue;
            }
            state.insert(id, false);
            stack.push((id, Some(op)));
            let children: &[I] = match &op {
                Step::Binary(_, args) => args,
                Step::Select(args) => args,
                Step::Literal(_) => &[],
                Step::Port => unreachable!(),
            };
            stack.extend(children.iter().rev().map(|&c| (c, None)));
        }
        Some(Residual {
            source,
            root,
            key: key.into_iter().collect(),
        })
    }

    pub(crate) fn bits(&self) -> u32 {
        self.bits_at(COLUMNS.into_iter())
    }

    pub(crate) fn bits_at(&self, columns: impl Iterator<Item = u32>) -> u32 {
        let mut v: BTreeMap<_, _> = self.key.iter().copied().zip(columns).collect();
        assert_eq!(v.len(), self.key.len(), "missing residual input");
        for &(id, step) in &self.source {
            let bits = match step {
                Step::Literal(x) => x as u32,
                Step::Binary(op, [a, b]) => match op {
                    O::BitAnd => v[&a] & v[&b],
                    O::BitOr => v[&a] | v[&b],
                    O::BitXor => v[&a] ^ v[&b],
                    _ => unreachable!("non-bitwise residual"),
                },
                Step::Select([p, a, b]) => v[&b] ^ (v[&p] & (v[&a] ^ v[&b])),
                Step::Port => unreachable!("port in residual body"),
            };
            v.insert(id, bits);
        }
        v[&self.root]
    }
}

pub(crate) fn predicates(root: Node<'_, ExprData>) -> Option<(u32, Vec<Node<'_, ExprData>>)> {
    let cut = Circuit::read(root, |n| {
        Some(match (n.get(), &*n.kids()) {
            (ExprData::Const(Lit::Mask(v)), _) => Step::Literal(-i32::from(*v)),
            (ExprData::Op(op @ (O::BitAnd | O::BitOr | O::BitXor)), &[a, b]) => {
                Step::Binary(*op, [a, b])
            }
            (ExprData::Op(O::If), &[p, a, b]) => Step::Select([p, a, b]),
            _ => Step::Port,
        })
    })?;
    Some((cut.bits(), cut.key))
}

impl super::At<'_> {
    /// Compose a bitwise reader on the identities of its producers. Keep
    /// the structural residual when the cone exceeds the finite budget.
    pub(in crate::ir) fn compose(
        arena: &mut Builder<ExprData>,
        op: O,
        children: &[Id],
    ) -> Option<Id> {
        let (O::BitAnd | O::BitOr | O::BitXor, &[a, b]) = (op, children) else {
            return None;
        };
        let args = [a.index(), b.index()];
        // Literal-only gates have no input to remove. Keep the operation
        // visible to sort inference and leave evaluation to the folder.
        if args
            .iter()
            .all(|&id| matches!(arena.dag().get(id).get(), ExprData::Const(_)))
        {
            return None;
        }
        // None names the pending gate. No unreachable node is interned.
        let mut budget = 32usize;
        // Replacing a wire must preserve its ABI sort. Mixed cones and
        // opaque sorts keep their structural residual.
        let mut word = (op == O::BitXor).then_some(true);
        let cut = Circuit::read(None, |id: Option<u32>| {
            budget = budget.checked_sub(1)?;
            let Some(id) = id else {
                return Some(Step::Binary(op, args.map(Some)));
            };
            let n = arena.dag().get(id);
            let (is_word, step) = match (n.get(), &*n.kids()) {
                (ExprData::Const(Lit::Mask(v)), _) => (false, Step::Literal(-i32::from(*v))),
                (ExprData::Const(Lit::Int(v @ (-1 | 0))), _) => (true, Step::Literal(*v)),
                (ExprData::Const(Lit::Int(_)) | ExprData::Op(O::Bits | O::TruncToInt), _) => {
                    (true, Step::Port)
                }
                (
                    ExprData::Op(
                        O::Lt
                        | O::Le
                        | O::Gt
                        | O::Ge
                        | O::Eq
                        | O::Ne
                        | O::AbsLt
                        | O::AbsLe
                        | O::AbsGt
                        | O::AbsGe,
                    ),
                    _,
                ) => (false, Step::Port),
                (ExprData::Op(gate @ (O::BitAnd | O::BitOr | O::BitXor)), &[a, b]) => {
                    let step = Step::Binary(*gate, [a, b].map(|c| Some(c.index())));
                    if *gate != O::BitXor {
                        return Some(step);
                    }
                    (true, step)
                }
                _ => return None,
            };
            (*word.get_or_insert(is_word) == is_word).then_some(step)
        })?;
        let bits = cut.bits();
        let live = predicate_support(bits, cut.key.len());
        if live == 0 {
            return Some(arena.intern(
                ExprData::Const(if word.expect("a finite residual needs a typed leaf") {
                    Lit::Int(bits as i32)
                } else {
                    Lit::Mask(bits != 0)
                }),
                &[],
            ));
        }
        // Keep instruction-selection opportunities such as XOR with
        // an immediate when every producer is still needed.
        if live == (1 << cut.key.len()) - 1 {
            return None;
        }
        let first = live.trailing_zeros() as usize;
        let representative = cut.key[first].expect("a port must precede its reader");
        if bits == COLUMNS[first] {
            return Some(Id::from_index(representative));
        }
        // A dead port may take any value. Reuse a live port of the same
        // sort so neither emission nor costing needs to special-case it.
        let mut mapped = BTreeMap::new();
        for (i, &port) in cut.key.iter().enumerate() {
            mapped.insert(
                port,
                Id::from_index(if live & (1 << i) == 0 {
                    representative
                } else {
                    port.expect("missing producer")
                }),
            );
        }
        for (id, gate) in cut.source {
            let value = match gate {
                Step::Literal(_) => Id::from_index(id.expect("pending gate cannot be a literal")),
                Step::Binary(g, [a, b]) => arena.intern(ExprData::Op(g), &[mapped[&a], mapped[&b]]),
                _ => unreachable!("non-binary gate in bitwise residual"),
            };
            mapped.insert(id, value);
        }
        Some(mapped[&None])
    }
}
