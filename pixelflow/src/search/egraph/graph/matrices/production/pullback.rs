//! A product is evidence for ranking two ordinary commits. It never inserts
//! an extra composed rewrite. Pull an ordered overlap through the declaration
//! once, then test its sparse rows on the actual bound action.
//!
//! This slice proves newly available repeated-port tests with a fresh head.
//! Congruence elsewhere, other orientations and guards can enable more matches.
//! Absence of a certificate never makes a proposed action illegal.

use super::super::super::PredictedRewrite;
use super::*;
use crate::search::egraph::{BoundEdit, RuleId, decision::focus, template::TemplateRewrite};
use rustc_hash::FxHashMap;

type Atoms = Vec<(Vec<u16>, u64)>;

/// One row e_i XOR e_j. Pulling through an incidence matrix just gathers
/// the two selected columns. Equal columns annihilate the row.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Equality(usize, usize);

impl Equality {
    fn pull(self, ports: &[usize]) -> Self {
        Self(ports[self.0], ports[self.1])
    }

    fn holds<T: Eq>(self, wiring: &[T]) -> bool {
        wiring[self.0] == wiring[self.1]
    }
}

/// The second pattern matched to a subterm of the first replacement.
/// A slot always indexes that replacement's postorder columns.
struct Product {
    later: RuleId,
    site: usize,
    rows: Vec<Equality>,
}

struct Family {
    rhs: &'static Side,
    products: Vec<Product>,
}

impl Side {
    /// Map each variable occurrence in the later test to its producer
    /// column. A gate inside an unknown input needs another matcher pass.
    fn overlap(&self, site: usize, later: &Side) -> Option<Vec<usize>> {
        let mut ports = vec![0; later.variables.len()];
        let mut todo = vec![(site, later.root())];
        while let Some((slot, test)) = todo.pop() {
            match (&self.cols[slot], &later.cols[test]) {
                (_, Column::Input(i)) => ports[*i] = slot,
                (Column::Literal(a), Column::Literal(b)) if a == b => {}
                (Column::Gate(a, x), Column::Gate(b, y)) if a == b => {
                    assert_eq!(x.len(), y.len());
                    todo.extend(x.iter().copied().zip(y.iter().copied()));
                }
                _ => return None,
            }
        }
        Some(ports)
    }

    fn sites(&self) -> Vec<(usize, Vec<u8>)> {
        let mut todo = vec![(self.root(), Vec::new())];
        let mut sites = Vec::new();
        while let Some((slot, path)) = todo.pop() {
            if let Column::Gate(_, children) = &self.cols[slot] {
                for (i, &child) in children.iter().enumerate() {
                    let mut sub = path.clone();
                    sub.push(u8::try_from(i).expect("template port exceeds u8"));
                    todo.push((child, sub));
                }
                sites.push((slot, path));
            }
        }
        sites
    }
}

// Indexed by rule identity, never a position in the caller's vocabulary.
// Composition rejects guarded substitutions, cyclic substitutions and
// syntactic identities. Pairwise work happens once, outside the scorer.
static FAMILIES: LazyLock<FxHashMap<RuleId, Family>> = LazyLock::new(|| {
    let mut out = FxHashMap::default();
    for first in &PROGRAMS.rules {
        let Some((schema, _)) = &first.program else {
            continue;
        };
        let rhs = schema.rhs.as_ref().expect("paired rule missing RHS");
        let mut products = Vec::new();
        for (site, path) in rhs.sites() {
            for next in &PROGRAMS.rules {
                let Some((second, _)) = &next.program else {
                    continue;
                };
                let repeat = &second.ports.fixed;
                if repeat.iter().copied().eq(0..repeat.len()) {
                    continue;
                }
                let Some(ports) = rhs.overlap(site, &second.lhs) else {
                    continue;
                };
                let later = next.declaration.as_ref();
                if TemplateRewrite::compose(first.declaration.as_ref(), later, &path).is_none() {
                    continue;
                }
                let rows = repeat
                    .iter()
                    .enumerate()
                    .filter(|&(i, &j)| i != j)
                    .map(|(i, &j)| Equality(i, j).pull(&ports))
                    .collect();
                products.push(Product {
                    later: RuleId::of(later),
                    site,
                    rows,
                });
            }
        }
        if !products.is_empty() {
            let id = RuleId::of(first.declaration.as_ref());
            assert!(
                out.insert(id, Family { rhs, products }).is_none(),
                "duplicate matrix family {id}"
            );
        }
    }
    out
});

fn port(i: usize) -> u16 {
    u16::try_from(i).expect("transform path overflow")
}

impl Family {
    /// Bind the sparse columns to the exact hash-consed preview. Reused
    /// interior gates, if any, are unknown here. Ordinary matching will
    /// inspect their other members on the next real frontier.
    fn columns(&self, p: &PredictedRewrite) -> Option<Vec<EClassId>> {
        let root = p.root?;
        let mut columns = vec![root; self.rhs.cols.len()];
        for (i, col) in self.rhs.cols.iter().enumerate().rev() {
            let Column::Gate(op, children) = col else {
                continue;
            };
            let node = &p.minted[columns[i].index().checked_sub(p.base_classes)?];
            assert_eq!(node.op(), Some(*op), "declaration and preview disagree");
            assert_eq!(children.len(), node.children_slice().len());
            for (&child, &value) in children.iter().zip(node.children_slice()) {
                columns[child] = value;
            }
        }
        Some(columns)
    }

    fn expose(&self, edit: &BoundEdit<'_>, p: &PredictedRewrite, atoms: &mut Atoms) {
        let Some(wiring) = self.columns(p) else {
            return;
        };
        for product in &self.products {
            let Some(index) = edit.rules.index_of(product.later) else {
                continue;
            };
            let idx = edit.rules.indices().nth(index).expect("missing rule slot");
            if !edit.rules.rule(idx).uses_registered_matrix() {
                continue;
            }
            let Column::Gate(op, _) = self.rhs.cols[product.site] else {
                unreachable!()
            };
            if product.site == self.rhs.root() && edit.graph.may_hold(edit.target.class_id, op) {
                continue;
            }
            if product.rows.iter().all(|row| row.holds(&wiring)) {
                let id = product.later.get();
                let mut path = vec![3, port(product.site)];
                for &bytes in id.to_be_bytes().as_chunks::<2>().0 {
                    path.push(u16::from_be_bytes(bytes));
                }
                atoms.push((path, id));
            }
        }
    }
}

#[derive(Default)]
struct Key {
    atoms: Atoms,
    // Local one-hot columns in order of first mention. Never emit raw IDs.
    producers: FxHashMap<EClassId, u64>,
}
impl Key {
    fn producer(&mut self, id: EClassId) -> u64 {
        let next = u64::try_from(self.producers.len()).expect("too many edit producers");
        *self.producers.entry(id).or_insert(next)
    }

    fn node(&mut self, graph: &EGraph, node: &ENode, row: u16) {
        let token = focus::member(graph.as_frozen(), node, &[]).expect("missing edit opcode");
        self.atoms.push((vec![2, 1, row], token));
        for (i, &source) in node.children_slice().iter().enumerate() {
            let source = if source.index() < graph.num_classes() {
                graph.find(source)
            } else {
                source
            };
            let producer = self.producer(source);
            self.atoms.push((vec![2, 2, row, port(i)], producer));
        }
    }
}

impl BoundEdit<'_> {
    /// Ordered facts for one legal proposal on this snapshot. Prefix 2
    /// describes the selected change, prefix 3 is a sufficient witness
    /// for a new later match after this edit alone. No atom predicts
    /// admission, cost, extraction, or which action will actually follow.
    #[must_use]
    pub fn transformation_key(&self) -> Vec<(Vec<u16>, u64)> {
        let p = self
            .graph
            .predict_rewrite(self.action, &mut Default::default());
        let first = self.rules.id(self.target.rule_idx);
        let mut key = Key::default();
        key.atoms.push((vec![2, 0], first.get()));
        key.producer(self.graph.find(self.target.class_id));
        key.node(self.graph, self.member, 0);
        for (i, node) in p.minted.iter().enumerate() {
            let producer = key.producer(EClassId::from_index(p.base_classes + i));
            key.atoms.push((vec![2, 3, port(i + 1)], producer));
            key.node(self.graph, node, port(i + 1));
        }
        if let Some(root) = p.root {
            let root = key.producer(root);
            key.atoms.push((vec![2, 4], root));
            if self
                .rules
                .rule(self.target.rule_idx)
                .uses_registered_matrix()
                && let Some(family) = FAMILIES.get(&first)
            {
                family.expose(self, &p, &mut key.atoms);
            }
        } else {
            // Refused value-bound plans can reach the intervention journal.
            key.atoms.push((vec![2, 5], 1));
        }
        // Bind addresses to the same typed tokens as the graph probes.
        // In particular, exchanging x and y changes the observed action
        // even if the two ports share no producer. First-member probes
        // are for ranking only and are never consulted by the proof.
        for (&source, &alias) in &key.producers {
            let node = if source.index() < p.base_classes {
                self.graph.nodes(source).next().expect("empty bound class")
            } else {
                &p.minted[source.index() - p.base_classes]
            };
            let slot = u16::try_from(alias).expect("edit alias overflow");
            let token =
                focus::member(self.graph.as_frozen(), node, &[]).expect("missing bound opcode");
            key.atoms.push((vec![2, 6, slot], token));
            if let Some(lit) = node.literal() {
                key.atoms.push((vec![2, 7, slot], u64::from(lit.bits())));
            }
        }
        key.atoms.sort_unstable();
        key.atoms
    }
}
#[cfg(test)]
mod tests;
