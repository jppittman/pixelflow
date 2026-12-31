//! Sufficient keys for bounded, bitwise word circuits. A bit slice sees
//! every Boolean completion of its input wires, regardless of correlation
//! or the extent that supplied them. Only unrestricted proofs reach union.
use super::{EClassId, EGraph, ENode, OpKind as O};
use crate::ir::Lit;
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

/// Reduced GF(2) rows. Entry i either vanishes or has pivot i.
/// The transpose of the pivot selector is an executable right inverse:
/// put each reduced key bit at its pivot and zero the free coordinates.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
struct Space([u8; COLUMNS.len()]);

impl Space {
    fn insert(&mut self, mut row: u8) {
        assert!(
            usize::from(row) < 1 << COLUMNS.len(),
            "unknown key coordinate"
        );
        for (i, &existing) in self.0.iter().enumerate() {
            if row & (1 << i) != 0 {
                row ^= existing;
            }
        }
        if row == 0 {
            return;
        }
        let pivot = row.trailing_zeros() as usize;
        for x in &mut self.0 {
            if *x & (1 << pivot) != 0 {
                *x ^= row;
            }
        }
        self.0[pivot] = row;
    }
    /// Different demanded readers require both keys.
    fn joint(mut self, other: Self) -> Self {
        for row in other.0 {
            self.insert(row);
        }
        self
    }
    fn orthogonal(self, width: usize) -> Self {
        let mut null = Self::default();
        for col in 0..width {
            if self.0[col] == 0 {
                let mut row = 1 << col;
                for (pivot, &x) in self.0.iter().enumerate() {
                    row |= ((x >> col) & 1) << pivot;
                }
                null.insert(row);
            }
        }
        null
    }

    /// Equivalent expressions with the same sources and all bit
    /// assignments in scope allow chains of either invisible move.
    fn common(self, other: Self, width: usize) -> Self {
        self.orthogonal(width)
            .joint(other.orthogonal(width))
            .orthogonal(width)
    }

    fn rank(self) -> usize {
        self.0.iter().filter(|&&x| x != 0).count()
    }

    /// Every zero Boolean directional difference supplies another
    /// invisible translation, even through nonlinear gates.
    fn invariant(bits: u32, width: usize) -> Self {
        let mut kernel = Self::default();
        for direction in 1..1u8 << width {
            let mut moved = bits;
            for (i, &ones) in COLUMNS[..width].iter().enumerate() {
                if direction & (1 << i) != 0 {
                    moved = ((moved & ones) >> (1 << i)) | ((moved & !ones) << (1 << i));
                }
            }
            if moved == bits {
                kernel.insert(direction);
            }
        }
        kernel.orthogonal(width)
    }
}

fn bitwise(n: &ENode) -> bool {
    matches!(n.op(), Some(O::BitAnd | O::BitOr | O::BitXor))
}

/// A single residual in postorder. The cut ends at explicit word
/// boundaries. Every retained atom is an original eager input.
struct Cut {
    atoms: Vec<EClassId>,
    nodes: Vec<(EClassId, ENode)>,
}

impl Cut {
    /// Skip a cyclic or ambiguous interior. At the output we visit every
    /// member with this source cut, without choosing an extraction witness.
    fn read(graph: &EGraph, out: EClassId, root: ENode) -> Option<Self> {
        enum Task {
            Visit(EClassId, ENode),
            Emit(EClassId, ENode),
        }
        let mut seen = BTreeSet::new();
        let mut done = BTreeSet::new();
        let mut atoms = BTreeSet::new();
        let mut nodes = Vec::new();
        let mut stack = vec![Task::Visit(out, root)];
        while let Some(task) = stack.pop() {
            match task {
                Task::Emit(id, n) => {
                    assert!(done.insert(id));
                    nodes.push((id, graph.canonical_node(n)));
                }
                Task::Visit(id, n) => {
                    if done.contains(&id) {
                        continue;
                    }
                    if !seen.insert(id) {
                        return None;
                    }
                    if bitwise(&n) {
                        stack.push(Task::Emit(id, n));
                        for &child in n.children_slice().iter().rev() {
                            let child = graph.find(child);
                            let mut members = graph.nodes(child);
                            let node = *members.next().expect("empty child class");
                            if members.next().is_some() {
                                return None;
                            }
                            stack.push(Task::Visit(child, node));
                        }
                    } else {
                        match n {
                            ENode::Const(Lit::Int(-1 | 0)) => nodes.push((id, n)),
                            ENode::Const(Lit::Int(_)) => {
                                atoms.insert(id);
                            }
                            _ if matches!(n.op(), Some(O::Bits | O::TruncToInt)) => {
                                atoms.insert(id);
                            }
                            _ => return None,
                        }
                        if atoms.len() > COLUMNS.len() {
                            return None;
                        }
                        assert!(done.insert(id));
                    }
                }
            }
        }
        let atoms = atoms.into_iter().collect::<Vec<_>>();
        (!atoms.is_empty()).then_some(Self { atoms, nodes })
    }
}

#[derive(Clone, Copy)]
struct Proof {
    bits: u32,
    row: Option<u8>,
    key: Space,
}

impl Proof {
    fn port(bits: u32, row: u8) -> Self {
        let mut key = Space::default();
        key.insert(row);
        Self {
            bits,
            row: Some(row),
            key,
        }
    }
    fn use_key(self) -> Space {
        if let Some(row) = self.row {
            Self::port(self.bits, row).key
        } else {
            self.key
        }
    }
    fn gate(op: O, [l, r]: [Self; 2]) -> Self {
        let bits = match op {
            O::BitAnd => l.bits & r.bits,
            O::BitOr => l.bits | r.bits,
            O::BitXor => l.bits ^ r.bits,
            _ => unreachable!("non-word gate in a word cut"),
        };
        let row = l
            .row
            .zip(r.row)
            .filter(|_| op == O::BitXor)
            .map(|(a, b)| a ^ b);
        Self {
            bits,
            row,
            key: l.use_key().joint(r.use_key()),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Word {
    Literal(i32),
    Atom(EClassId),
}

impl Word {
    fn class(self, graph: &mut EGraph) -> EClassId {
        match self {
            Self::Atom(id) => graph.find(id),
            Self::Literal(x) => graph.add(ENode::Const(Lit::Int(x))),
        }
    }
    fn emit(op: O, args: [Self; 2], graph: &mut EGraph) -> Self {
        use Word::Literal;
        let [l, r] = args;
        match (op, l, r) {
            (O::BitAnd, Literal(0), _) | (O::BitAnd, _, Literal(0)) => Literal(0),
            (O::BitAnd, Literal(-1), x)
            | (O::BitAnd, x, Literal(-1))
            | (O::BitXor | O::BitOr, Literal(0), x)
            | (O::BitXor | O::BitOr, x, Literal(0)) => x,
            (O::BitOr, Literal(-1), _) | (O::BitOr, _, Literal(-1)) => Literal(-1),
            (O::BitXor, _, _) if l == r => Literal(0),
            _ if l == r => l,
            _ => {
                let inputs = args.map(|x| x.class(graph));
                Self::Atom(graph.add(ENode::apply(op, &inputs)))
            }
        }
    }
}

impl Cut {
    fn evaluate<T: Copy>(
        &self,
        inputs: impl Iterator<Item = T>,
        constant: impl Fn(i32) -> T,
        mut gate: impl FnMut(O, [T; 2]) -> T,
    ) -> T {
        let mut values: BTreeMap<_, _> = self.atoms.iter().copied().zip(inputs).collect();
        for &(id, n) in &self.nodes {
            let result = match n {
                ENode::Const(Lit::Int(word)) => constant(word),
                _ => {
                    let (x, y) = n.binary_operands().expect("expected binary gate");
                    gate(n.op().expect("missing gate op"), [values[&x], values[&y]])
                }
            };
            values.insert(id, result);
        }
        values[&self.nodes.last().expect("empty word cut").0]
    }

    fn proof(&self) -> Proof {
        let inputs = COLUMNS
            .iter()
            .enumerate()
            .map(|(i, &bits)| Proof::port(bits, 1 << i));
        self.evaluate(inputs, |c| Proof::port(c as u32, 0), Proof::gate)
    }

    fn residual(&self, key: Space, graph: &mut EGraph) -> EClassId {
        let mut inputs = Vec::new();
        for row in &key.0[..self.atoms.len()] {
            let mut value = Word::Literal(0);
            for (i, &atom) in self.atoms.iter().enumerate() {
                if row & (1 << i) != 0 {
                    value = Word::emit(O::BitXor, [value, Word::Atom(atom)], graph);
                }
            }
            inputs.push(value);
        }
        self.evaluate(inputs.into_iter(), Word::Literal, |op, args| {
            Word::emit(op, args, graph)
        })
        .class(graph)
    }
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

struct Class {
    common: Space,
    exact: Space,
    members: Vec<Cut>,
}

/// Partition by *exact* input identities and slice. An equality justified
/// only by a relation among inputs cannot transfer its keys to arbitrary
/// assignments. Each original program remains available after seeding.
pub(crate) fn seed(graph: &mut EGraph, root: EClassId) -> bool {
    let shapes = RootShapes::kinds(&[O::BitAnd, O::BitOr, O::BitXor]);
    if graph.candidate_classes(shapes).next().is_none() {
        return false;
    }
    let external = readers(graph, root);
    type Classes = BTreeMap<(EClassId, u32), Class>;
    let mut groups = BTreeMap::<Vec<EClassId>, Classes>::new();
    for id in graph
        .candidate_classes(shapes)
        .filter(|id| external[id.index()])
    {
        for &node in graph.nodes(id).filter(|n| bitwise(n)) {
            let Some(cut) = Cut::read(graph, id, node) else {
                continue;
            };
            let proof = cut.proof();
            let width = cut.atoms.len();
            let class = groups
                .entry(cut.atoms.clone())
                .or_default()
                .entry((id, proof.bits))
                .or_insert_with(|| Class {
                    common: proof.key,
                    exact: Space::invariant(proof.bits, width),
                    members: Vec::new(),
                });
            class.common = class.common.common(proof.key, width);
            class.members.push(cut);
        }
    }
    let mut changed = false;
    for (atoms, classes) in groups {
        let mut joint = Space::default();
        for (i, atom) in atoms.iter().enumerate() {
            if external[atom.index()] {
                joint.insert(1 << i);
            }
        }
        for c in classes.values() {
            joint = joint.joint(c.exact);
        }
        for ((out, _), c) in classes {
            // Keep both individual and multi-reader residuals. The shared
            // extractor pays for each projected wire through its last use.
            for (i, key) in [c.common, c.exact, joint].into_iter().enumerate() {
                if key.rank() == atoms.len() || [c.common, c.exact][..i].contains(&key) {
                    continue;
                }
                for member in &c.members {
                    let alternate = member.residual(key, graph);
                    if graph.find(out) != graph.find(alternate) {
                        graph.union(out, alternate);
                        assert_eq!(
                            graph.find(out),
                            graph.find(alternate),
                            "word cut equality refused"
                        );
                        changed = true;
                    }
                }
            }
        }
    }
    changed
}

#[cfg(test)]
mod tests;
