//! Sufficient keys for bitwise word circuits. A bit slice sees
//! every Boolean completion of its input wires, regardless of correlation
//! or the extent that supplied them. Only unrestricted proofs reach union.
use super::{EClassId, EGraph, ENode, OpKind as O};
use crate::ir::library::Terms;
use crate::ir::{Lit, variance::finite::*};
use crate::search::egraph::native::rewrite::RootShapes;
use std::collections::BTreeMap;

fn bitwise(n: &ENode) -> bool {
    matches!(n.op(), Some(O::BitAnd | O::BitOr | O::BitXor))
}

// Sparse postorder for a bit slice. Only the adapter knows whether
// identities are IR nodes or e-classes. First use fixes the wire order.
type Cut = Circuit<EClassId>;
/// The pending reader has no class yet. Its ports are existing classes.
pub(crate) fn variance(graph: &EGraph, node: ENode) -> Option<crate::ir::Variance> {
    use crate::ir::Variance;
    if !bitwise(&node) {
        return None;
    }
    let cut = word_cut(graph, EClassId::from_index(graph.num_classes()), node)?;
    let (diagram, f) = cut.diagram()?;
    let live = diagram.support(f);
    Some(
        cut.key
            .iter()
            .enumerate()
            .filter(|(i, _)| live.contains(i))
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

trait DiagramExt {
    fn emit(&mut self, graph: &mut EGraph, inputs: &[EClassId], root: Function) -> EClassId;
}

impl DiagramExt for Diagram {
    // Shannon expansion with shared cofactors. A constant derivative needs
    // no product. The two absorption cases avoid manufacturing a complement.
    fn emit(&mut self, graph: &mut EGraph, inputs: &[EClassId], root: Function) -> EClassId {
        let mut values = BTreeMap::new();
        for f in self.order(root) {
            let Some((i, [lo, hi])) = self.split(f) else {
                values.insert(f, graph.add(ENode::Const(Lit::Int(-i32::from(f != 0)))));
                continue;
            };
            let x = inputs[i];
            let (a, b) = (values[&lo], values[&hi]);
            let mut gate = |op, l, r| graph.add(ENode::apply(op, &[l, r]));
            let id = match (lo, hi) {
                (0, TRUE) => x,
                (0, _) => gate(O::BitAnd, b, x),
                (_, TRUE) => gate(O::BitOr, a, x),
                _ if self.binary(O::BitXor, [lo, hi]) == TRUE => {
                    if x < inputs[0] {
                        gate(O::BitXor, x, a)
                    } else {
                        gate(O::BitXor, a, x)
                    }
                }
                _ => {
                    let delta = gate(O::BitXor, a, b);
                    let changed = gate(O::BitAnd, delta, x);
                    gate(O::BitXor, a, changed)
                }
            };
            values.insert(f, id);
        }
        values[&root]
    }
}
// f(x) == f(!x) permits choosing the representative whose last bit
// is zero. The remaining coordinates are XORs against that pivot.
fn translated(d: &mut Diagram, f: Function) -> bool {
    let mut flipped = BTreeMap::from([(0, 0), (TRUE, TRUE)]);
    for v in d.order(f) {
        if let Some((i, [lo, hi])) = d.split(v) {
            flipped.insert(v, d.branch(i, [flipped[&hi], flipped[&lo]]));
        }
    }
    flipped[&f] == f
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

// Put free decisions first. Each distinct remaining function of the
// bound ports is one observation. Their tuple is the joint AC key:
// two assignments agree on it iff every reader agrees for every suffix.
fn share(graph: &mut EGraph, cuts: &[&Cut], bound: &[EClassId]) -> bool {
    let mut d = Diagram::default();
    let mut inputs = bound.to_vec();
    let mut slots: BTreeMap<_, _> = inputs.iter().enumerate().map(|(i, &x)| (x, i)).collect();
    for cut in cuts {
        for &id in &cut.key {
            slots.entry(id).or_insert_with(|| {
                inputs.push(id);
                inputs.len() - 1
            });
        }
    }
    let Some(outputs) = cuts
        .iter()
        .map(|c| c.evaluate(&mut d, c.key.iter().map(|id| slots[id])))
        .collect::<Option<Vec<_>>>()
    else {
        // The original producers still encode the joint observation.
        return false;
    };
    let observations = d.quotient(&outputs, bound.len());
    if observations.len() >= bound.len() {
        return false;
    }
    // The e-graph interns each shared observation once, even across
    // readers with different free operands.
    let mut changed = false;
    for (cut, f) in cuts.iter().zip(outputs) {
        let alt = d.emit(graph, &inputs, f);
        changed |= offer(graph, cut.root, alt);
    }
    changed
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
    // Candidate bound sets are actual shared producer families. Never
    // enumerate the power set of a reader's inputs.
    let mut users = BTreeMap::<EClassId, Vec<usize>>::new();
    for (index, cut) in cuts.iter().enumerate() {
        let Some((mut d, f)) = cut.diagram() else {
            // Preserve the original reader if its decision graph expands.
            continue;
        };
        let live = d.support(f);
        for &i in &live {
            let id = cut.key[i];
            if !external[id.index()] {
                users.entry(id).or_default().push(index);
            }
        }
        if live.len() != cut.key.len() || cut.key.len() > 2 {
            let alt = d.emit(graph, &cut.key, f);
            changed |= offer(graph, cut.root, alt);
        }
        if let Some((pivot, [low, _])) = d.split(f)
            && live.len() > 1
            && translated(&mut d, f)
        {
            let mut args = cut.key.clone();
            for &i in &live {
                if i != pivot {
                    args[i] = graph.add(ENode::apply(O::BitXor, &[args[i], args[pivot]]));
                }
            }
            // Choose positive polarity before emitting a complemented gate.
            let mut at_zero = low;
            while let Some((_, [l, _])) = d.split(at_zero) {
                at_zero = l;
            }
            let positive = d.binary(O::BitXor, [low, at_zero]);
            let mut alt = d.emit(graph, &args, positive);
            if at_zero == TRUE {
                let ones = graph.add(ENode::Const(Lit::Int(-1)));
                alt = graph.add(ENode::apply(O::BitXor, &[alt, ones]));
            }
            changed |= offer(graph, cut.root, alt);
        }
    }
    let mut families = BTreeMap::<Vec<usize>, Vec<EClassId>>::new();
    for (input, ids) in users {
        families.entry(ids).or_default().push(input);
    }
    for (ids, bound) in families {
        if bound.len() < 2 || (ids.len() == 1 && bound.len() == cuts[ids[0]].key.len()) {
            continue;
        }
        let group: Vec<_> = ids.iter().map(|&i| &cuts[i]).collect();
        changed |= share(graph, &group, &bound);
    }
    changed
}

#[cfg(test)]
mod tests;
