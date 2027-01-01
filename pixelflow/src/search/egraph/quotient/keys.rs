//! Sufficient keys for bounded, bitwise word circuits. A bit slice sees
//! every Boolean completion of its input wires, regardless of correlation
//! or the extent that supplied them. Only unrestricted proofs reach union.
use super::{EClassId, EGraph, ENode, OpKind as O};
use crate::ir::{Lit, variance::finite::*};
use crate::search::egraph::native::rewrite::RootShapes;
use std::collections::BTreeMap;

fn bitwise(n: &ENode) -> bool {
    matches!(n.op(), Some(O::BitAnd | O::BitOr | O::BitXor))
}

// Sparse postorder for a bit slice. Only the adapter knows whether
// identities are IR nodes or e-classes. Class order fixes the wire ABI.
type Cut = Circuit<EClassId>;
/// The pending reader has no class yet. Its ports are existing classes.
pub(crate) fn variance(graph: &EGraph, node: ENode) -> Option<crate::ir::Variance> {
    use crate::ir::Variance;
    if !bitwise(&node) {
        return None;
    }
    let cut = word_cut(graph, EClassId::from_index(graph.num_classes()), node)?;
    let live = predicate_support(cut.bits(), cut.key.len());
    Some(
        cut.key
            .iter()
            .enumerate()
            .filter(|(i, _)| live & (1 << i) != 0)
            .fold(Variance::CONST, |v, (_, &id)| v.union(graph.variance(id))),
    )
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

trait PartitionExt {
    fn encode(&self, inputs: &[EClassId], graph: &mut EGraph) -> Vec<EClassId>;
    fn decoder(&self, bits: u32) -> u32;
}

impl PartitionExt for Partition {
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

trait CutExt {
    fn align(&self, bound: &[EClassId]) -> (u32, Vec<EClassId>);
}

impl CutExt for Cut {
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
