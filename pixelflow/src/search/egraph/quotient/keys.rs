//! Sufficient keys for bounded, bitwise word circuits. A bit slice sees
//! every Boolean completion of its input wires, regardless of correlation
//! or the extent that supplied them. Only unrestricted proofs reach union.
use super::{EClassId, EGraph, ENode, OpKind as O};
use crate::ir::{ExprData, Lit, Node, variance::Residual};
use crate::search::egraph::native::rewrite::RootShapes;
use std::collections::{BTreeMap, BTreeSet};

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
struct Partition {
    bound: u8,
    blocks: Vec<u32>,
}

impl Partition {
    fn new(bound: u8) -> Self {
        assert!(bound < 32);
        Self {
            bound,
            blocks: vec![cofactor(u32::MAX, 31 ^ bound, 0)],
        }
    }

    fn refine(&mut self, bits: u32) {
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
    fn support(&self) -> u8 {
        COLUMNS.iter().enumerate().fold(0, |mask, (i, &ones)| {
            let d = 1 << i;
            if self.bound & d != 0 && self.blocks.iter().any(|&b| ((b & ones) >> d) != b & !ones) {
                mask | d
            } else {
                mask
            }
        })
    }

    fn joint(bound: u8, readers: &[u32]) -> Self {
        let mut p = Self::new(bound);
        for &bits in readers {
            p.refine(bits);
        }
        p.blocks.sort_unstable_by_key(|m| m.trailing_zeros());
        p
    }
}

fn cofactor(bits: u32, mut bound: u8, b: u8) -> u32 {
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

fn bitwise(n: &ENode) -> bool {
    matches!(n.op(), Some(O::BitAnd | O::BitOr | O::BitXor))
}

// Sparse postorder for a bit slice. Only the adapter knows whether
// identities are IR nodes or e-classes. Class order fixes the wire ABI.
#[derive(Clone, Copy)]
enum Step<I> {
    Port,
    Literal(i32),
    Binary(O, [I; 2]),
    Select([I; 3]),
}
type Circuit<I> = Residual<Vec<(I, Step<I>)>, I>;
type Cut = Circuit<EClassId>;

impl<I: Copy + Ord> Circuit<I> {
    fn read(root: I, step: impl Fn(I) -> Option<Step<I>>) -> Option<Self> {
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

    fn bits(&self) -> u32 {
        self.bits_at(COLUMNS.into_iter())
    }

    fn bits_at(&self, columns: impl Iterator<Item = u32>) -> u32 {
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

fn word_cut(graph: &EGraph, out: EClassId, root: ENode) -> Option<Cut> {
    let cut = Cut::read(out, |id| {
        let n = if id == out {
            root
        } else {
            let mut members = graph.nodes(id);
            let node = *members.next().expect("empty child class");
            if members.next().is_some() {
                return None;
            }
            node
        };
        match n {
            ENode::Const(Lit::Int(x @ (-1 | 0))) => Some(Step::Literal(x)),
            ENode::Const(Lit::Int(_)) => Some(Step::Port),
            _ if matches!(n.op(), Some(O::Bits | O::TruncToInt)) => Some(Step::Port),
            _ if bitwise(&n) => {
                let (a, b) = n.binary_operands().expect("binary gate");
                Some(Step::Binary(
                    n.op().expect("bitwise op"),
                    [graph.find(a), graph.find(b)],
                ))
            }
            _ => None,
        }
    })?;
    (!cut.key.is_empty()).then_some(cut)
}

// Shannon expansion on at most five wires. Equal branches drop an
// input. Complementary branches need just one XOR.
fn lut(g: &mut EGraph, bits: u32, inputs: &[EClassId]) -> EClassId {
    let Some((&x, rest)) = inputs.split_last() else {
        return g.add(ENode::Const(Lit::Int(-((bits & 1) as i32))));
    };
    let shift = 1 << rest.len();
    let mask = (1u32 << shift) - 1;
    let (lo, hi) = (bits & mask, (bits >> shift) & mask);
    if lo == hi {
        return lut(g, lo, rest);
    }
    if lo == 0 && hi == mask {
        return x;
    }
    if bits & 1 != 0 {
        let positive = lut(g, !bits, inputs);
        let ones = g.add(ENode::Const(Lit::Int(-1)));
        return g.add(ENode::apply(O::BitXor, &[positive, ones]));
    }
    if lo == 0 {
        let b = lut(g, hi, rest);
        return g.add(ENode::apply(O::BitAnd, &[b, x]));
    }
    let a = lut(g, lo, rest);
    if hi == mask {
        return g.add(ENode::apply(O::BitOr, &[a, x]));
    }
    let m = if lo ^ hi == mask {
        x
    } else {
        let d = lut(g, lo ^ hi, rest);
        g.add(ENode::apply(O::BitAnd, &[d, x]))
    };
    g.add(ENode::apply(O::BitXor, &[a, m]))
}

impl Partition {
    // Encode the class ordinal in ceil(log2(count)) shared wires.
    // Unobserved free bits remain independent arguments of each decoder.
    fn encode(&self, inputs: &[EClassId], graph: &mut EGraph) -> Vec<EClassId> {
        assert_eq!(
            self.bound,
            (1 << inputs.len()) - 1,
            "encoder expects packed bound slots"
        );
        let width = self.blocks.len().next_power_of_two().trailing_zeros();
        let mut args = Vec::new();
        for k in 0..width {
            let plane = self
                .blocks
                .iter()
                .enumerate()
                .filter(|(j, _)| j & (1 << k) != 0)
                .fold(0, |a, (_, m)| a | m);
            args.push(lut(graph, plane, inputs));
        }
        args
    }

    fn decoder(&self, bits: u32) -> u32 {
        let stride = self.blocks.len().next_power_of_two();
        let mut table = 0;
        let mut f = 0u8;
        for base in (0..32).step_by(stride) {
            for (i, &members) in self.blocks.iter().enumerate() {
                let representative = members.trailing_zeros() as u8;
                table |= ((bits >> (representative | f)) & 1) << (base + i);
            }
            f = f.wrapping_sub(31 ^ self.bound) & (31 ^ self.bound);
        }
        table
    }
}

// Refining by all XOR-translated observations recovers the old parity
// alternatives using the same class encoder. No basis or inverse needed.
fn translated(bound: u8, readers: &[u32]) -> Partition {
    let mut p = Partition::joint(bound, readers);
    for delta in 1..=bound {
        if p.blocks.len() == bound as usize + 1 {
            break;
        }
        for &bits in readers {
            let mut moved = bits;
            let mut d = delta;
            while d != 0 {
                let i = d.trailing_zeros() as usize;
                moved = ((moved & COLUMNS[i]) >> (1 << i)) | ((moved & !COLUMNS[i]) << (1 << i));
                d &= d - 1;
            }
            p.refine(moved);
        }
    }
    p.blocks.sort_unstable_by_key(|m| m.trailing_zeros());
    p
}

/// Only reachable users external to a word cone observe its result.
/// Recompute these obligations from the present root, including a bare
/// reader of one of the inputs. A dead reader cannot constrain the key.
fn readers(g: &EGraph, root: EClassId) -> Vec<bool> {
    let root = g.find(root);
    let mut live = vec![false; g.num_classes()];
    let mut todo = vec![root];
    let mut external = vec![false; g.num_classes()];
    external[root.index()] = true;
    while let Some(id) = todo.pop() {
        if core::mem::replace(&mut live[id.index()], true) {
            continue;
        }
        for node in g.nodes(id) {
            for &c in node.children_slice() {
                let child = g.find(c);
                todo.push(child);
                if !bitwise(node) {
                    external[child.index()] = true;
                }
            }
        }
    }
    external
}

fn offer(graph: &mut EGraph, out: EClassId, alt: EClassId) -> bool {
    if graph.find(out) == graph.find(alt) {
        return false;
    }
    graph.union(out, alt);
    assert_eq!(
        graph.find(out),
        graph.find(alt),
        "word cut equality refused"
    );
    true
}

impl Cut {
    // Move shared identities to the low slots. Remaining slots are local
    // to this reader: their assignments are quantified independently.
    fn align(&self, bound: &[EClassId]) -> (u32, Vec<EClassId>) {
        let mut free = Vec::new();
        let bits = self.bits_at(self.key.iter().map(|id| {
            let i = bound.binary_search(id).unwrap_or_else(|_| {
                free.push(*id);
                bound.len() + free.len() - 1
            });
            COLUMNS[i]
        }));
        (bits, free)
    }
}

pub(crate) fn seed(graph: &mut EGraph, root: EClassId) -> bool {
    let shapes = RootShapes::kinds(&[O::BitAnd, O::BitOr, O::BitXor]);
    if graph.candidate_classes(shapes).next().is_none() {
        return false;
    }
    let external = readers(graph, root);
    let mut cuts = Vec::new();
    for id in graph
        .candidate_classes(shapes)
        .filter(|id| external[id.index()])
    {
        for &node in graph.nodes(id).filter(|n| bitwise(n)) {
            if let Some(cut) = word_cut(graph, id, node) {
                cuts.push(cut);
            }
        }
    }
    let mut changed = false;
    let mut groups = BTreeMap::<Vec<EClassId>, Vec<usize>>::new();
    for (index, cut) in cuts.iter().enumerate() {
        let bits = cut.bits();
        let live = predicate_support(bits, cut.key.len());
        let all = (1u8 << cut.key.len()) - 1;
        let local = translated(all, &[bits]);
        if live != all || local.blocks.len() < 1 << cut.key.len() {
            let code = local.encode(&cut.key, graph);
            let reduced = lut(graph, local.decoder(bits), &code);
            changed |= offer(graph, cut.root, reduced);
        }
        for mask in 1..=live {
            if mask & !live != 0 || mask.count_ones() < 2 {
                continue;
            }
            let bound = cut
                .key
                .iter()
                .enumerate()
                .filter(|(i, _)| mask & (1 << i) != 0)
                .map(|(_, x)| *x)
                .collect();
            groups.entry(bound).or_default().push(index);
        }
    }
    // Keep the most compressive cut for each family of readers.
    let mut best = BTreeMap::new();
    for (bound, ids) in groups {
        let full = ids.iter().all(|&i| cuts[i].key == bound);

        let mut readers: Vec<_> = bound
            .iter()
            .enumerate()
            .filter(|(_, a)| external[a.index()])
            .map(|(i, _)| COLUMNS[i])
            .collect();
        let outputs: Vec<_> = ids.iter().map(|&i| cuts[i].align(&bound)).collect();
        readers.extend(outputs.iter().map(|x| x.0));
        if full && readers.len() > 1 {
            let p = translated((1 << bound.len()) - 1, &readers);
            if p.blocks.len() < 1 << bound.len() {
                let code = p.encode(&bound, graph);
                for (&i, &(bits, _)) in ids.iter().zip(&outputs) {
                    let value = lut(graph, p.decoder(bits), &code);
                    changed |= offer(graph, cuts[i].root, value);
                }
            }
        }
        if ids.len() == 1 && full {
            continue;
        }
        let p = Partition::joint((1 << bound.len()) - 1, &readers);
        let savings = ((1usize << bound.len()) - p.blocks.len()) << (COLUMNS.len() - bound.len());
        if savings == 0 {
            continue;
        }
        if best.get(&ids).is_none_or(|&(old, _, _, _)| savings > old) {
            best.insert(ids, (savings, p, bound, outputs));
        }
    }
    for (ids, (_, p, inputs, outputs)) in best {
        let code = p.encode(&inputs, graph);
        for (i, (bits, free)) in ids.into_iter().zip(outputs) {
            let mut args = code.clone();
            args.extend(free);
            let value = lut(graph, p.decoder(bits), &args);
            changed |= offer(graph, cuts[i].root, value);
        }
    }
    changed
}

#[cfg(test)]
mod tests;
