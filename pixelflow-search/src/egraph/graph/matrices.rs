//! Rule declarations as sparse Boolean matrices. Each ordered port stores
//! the column of its single one. Rows for different uses never cancel.
use super::{EClassId, EGraph, ENode, Lit, OpKind, RewriteAction, RootShapes};
use crate::egraph::{
    Rewrite, RuleSet,
    fold_rules::{HeadNode, HeadRef, Plan},
};
use pixelflow_ir::{
    Node,
    arena::{ExprArena, ExprId},
    expr::ExprData,
};
use std::collections::BTreeMap;

/// Columns are either occurrences of variables, literal producers, or
/// operations. The operands of each operation index earlier columns.
#[derive(Debug)]
enum Column {
    Input(usize),
    Literal(Lit),
    Gate(OpKind, Vec<usize>),
}

#[derive(Default, Debug)]
struct Side {
    cols: Vec<Column>,
    // Operand order is structural. Allocation order follows the declared
    // DAG, which may build a later sibling before its earlier sibling.
    order: Vec<usize>,
    /// One entry per variable occurrence, in port order.
    variables: Vec<u8>,
}
impl Side {
    fn lower(arena: &ExprArena, id: ExprId) -> Self {
        let mut side = Self::default();
        let mut ids = Vec::new();
        side.append(arena, arena.at(id), &mut ids);
        side.order = (0..ids.len()).collect();
        side.order.sort_by_key(|&i| ids[i]);
        side
    }
    fn append(&mut self, arena: &ExprArena, n: Node<'_, ExprData>, ids: &mut Vec<ExprId>) -> usize {
        let col = match *n {
            ExprData::Var(v) => {
                self.variables.push(v);
                Column::Input(self.variables.len() - 1)
            }
            ExprData::Const(lit) => Column::Literal(lit),
            ExprData::Op(k) => Column::Gate(
                k,
                n.children().map(|c| self.append(arena, c, ids)).collect(),
            ),
            ref unsupported => panic!("unsupported rule declaration {unsupported:?}"),
        };
        self.cols.push(col);
        ids.push(arena.id_of(n));
        self.root()
    }
    fn root(&self) -> usize {
        self.cols.len().checked_sub(1).expect("empty pattern")
    }
    #[cfg(test)]
    fn display(&self) -> String {
        self.cols
            .iter()
            .map(|c| match c {
                Column::Input(i) => format!("v{}", self.variables[*i]),
                Column::Literal(l) => format!("{l:?}"),
                Column::Gate(op, ports) => format!("{op:?}{ports:?}"),
            })
            .collect::<Vec<_>>()
            .join(" ")
    }
    /// The RHS is the same incidence matrix read in the other direction.
    /// Bind external columns, route internal wires into the existing Plan.
    fn emit(&self, bindings: &[EClassId]) -> RewriteAction {
        assert_eq!(bindings.len(), self.variables.len());
        let mut nodes = Vec::new();
        let mut sources = vec![None; self.cols.len()];
        for &slot in &self.order {
            let c = &self.cols[slot];
            let producer = match c {
                Column::Input(i) => {
                    sources[slot] = Some(HeadRef::Class(bindings[*i]));
                    continue;
                }
                Column::Literal(l) => HeadNode::Const(*l),
                Column::Gate(op, ports) => HeadNode::Op {
                    op: *op,
                    children: ports
                        .iter()
                        .map(|&i| sources[i].expect("non-topological declaration"))
                        .collect(),
                },
            };
            sources[slot] = Some(HeadRef::Plan(
                u32::try_from(nodes.len()).expect("plan overflow"),
            ));
            nodes.push(producer);
        }
        let root = sources[self.root()].expect("missing output column");
        if let HeadRef::Class(c) = root {
            assert!(nodes.is_empty());
            return RewriteAction::Union(c);
        }
        RewriteAction::Plan(Plan { nodes, root })
    }
}

/// S gathers one occurrence for each variable. D and R fan out bindings
/// to LHS and RHS use sites. S D = I, so P = D S is a projection. The
/// sparse P and R S are precomposed to one column lookup per row.
#[derive(Debug)]
struct Projection {
    #[cfg(test)]
    select: Vec<usize>,
    #[cfg(test)]
    duplicate: Vec<usize>,
    #[cfg(test)]
    route: Vec<usize>,
    fixed: Vec<usize>,
    output: Vec<usize>,
}
impl Projection {
    fn from_variables(lhs: &[u8], rhs: &[u8]) -> Self {
        let mut vars = BTreeMap::new();
        let mut select = vec![];
        let duplicate: Vec<_> = lhs
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                *vars.entry(v).or_insert_with(|| {
                    select.push(i);
                    select.len() - 1
                })
            })
            .collect();
        let route: Vec<_> = rhs
            .iter()
            .map(|v| *vars.get(v).expect("unbound RHS variable"))
            .collect();
        let fixed: Vec<usize> = duplicate.iter().map(|&i| select[i]).collect();
        let output: Vec<usize> = route.iter().map(|&i| select[i]).collect();
        Self {
            #[cfg(test)]
            select,
            #[cfg(test)]
            duplicate,
            #[cfg(test)]
            route,
            fixed,
            output,
        }
    }
}

struct Schema {
    lhs: Side,
    rhs: Option<Side>,
    ports: Projection,
}
impl Schema {
    fn derive(rule: &dyn Rewrite) -> Option<Self> {
        let mut arena = ExprArena::new();
        let left = rule.lhs_template(&mut arena);
        let right = rule.rhs_template(&mut arena);
        let Some(left) = left else {
            assert!(right.is_none(), "RHS-only declaration {}", rule.name());
            return None;
        };
        let lhs = Side::lower(&arena, left);
        let rhs = right.map(|id| Side::lower(&arena, id));
        let ports = Projection::from_variables(
            &lhs.variables,
            rhs.as_ref().map_or(&[], |s| s.variables.as_slice()),
        );
        Some(Self { lhs, rhs, ports })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn all_runtime_matrix_declarations() {
        let rules = RuleSet::runtime();
        for r in rules.indices() {
            let rule = rules.rule(r);
            let label = rules.label_of(r.get()).expect("rule label");
            std::println!("ROOT {} {:?}", r.get(), rule.root_shapes());
            let header = format!("SCHEMA\t{}\t{label}", r.get());
            let Some(s) = Schema::derive(rule) else {
                std::println!("{header}\troot");
                continue;
            };
            std::println!(
                "BUILD {} {:?}",
                r.get(),
                s.rhs.as_ref().map_or(&[][..], |x| &x.order[..])
            );
            let p = &s.ports;
            for (i, &j) in p.select.iter().enumerate() {
                assert_eq!(p.duplicate[j], i);
            }
            for (i, &j) in p.fixed.iter().enumerate() {
                assert_eq!(p.fixed[j], j);
                assert_eq!(s.lhs.variables[i], s.lhs.variables[j]);
            }
            let status = if s.rhs.is_some() { "pair" } else { "lhs" };
            std::println!(
                "{header}\t{status}\t{}\t{}\t{:?}\t{:?}\t{:?}\t{:?}\t{:?}",
                s.lhs.display(),
                s.rhs.as_ref().map_or(String::new(), Side::display),
                p.select,
                p.duplicate,
                p.route,
                p.fixed,
                p.output
            );
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum Orientation {
    Ordered,
    Commutative,
}

/// Evaluate the class equalities one row at a time. Work is in pattern
/// order, so the pivot of a repeated variable has already been visited.
/// Backtracking revisits all later rows and overwrites their bindings.
struct Contraction<'a> {
    g: &'a EGraph,
    schema: &'a Schema,
    orientation: Orientation,
    wiring: Vec<EClassId>,
}
impl Contraction<'_> {
    fn gate(&mut self, slot: usize, n: &ENode, todo: &[(usize, EClassId)]) -> bool {
        let Column::Gate(op, ports) = &self.schema.lhs.cols[slot] else {
            panic!("pattern head should be an operator")
        };
        let children = n.children_slice();
        if n.op() != Some(*op) || children.len() != ports.len() {
            return false;
        }
        let mut work = todo.to_vec();
        work.extend(ports.iter().copied().zip(children.iter().copied()).rev());
        if self.solve(&work) {
            return true;
        }
        if self.orientation == Orientation::Commutative
            && op.is_commutative()
            && ports.len() == 2
            && children[0] != children[1]
        {
            // Apply the elementary row interchange to the two producers.
            let n = todo.len();
            work[n].1 = children[0];
            work[n + 1].1 = children[1];
            return self.solve(&work);
        }
        false
    }
    fn solve(&mut self, todo: &[(usize, EClassId)]) -> bool {
        let Some((&(slot, c), rest)) = todo.split_last() else {
            return true;
        };
        match self.schema.lhs.cols[slot] {
            Column::Input(i) => {
                let producer = self.g.find(c);
                let pivot = self.schema.ports.fixed[i];
                if i != pivot && self.wiring[pivot] != producer {
                    return false;
                }
                self.wiring[i] = producer;
                self.solve(rest)
            }
            Column::Literal(l) => self.g.contains_lit(c, l) && self.solve(rest),
            Column::Gate(op, _) => {
                if !self.g.may_hold(c, op) {
                    return false;
                }
                let g = self.g;
                g.nodes(c).any(|n| self.gate(slot, n, rest))
            }
        }
    }
}
impl Schema {
    fn bind(
        &self,
        g: &EGraph,
        site: EClassId,
        node: &ENode,
    ) -> Option<(Orientation, Vec<EClassId>)> {
        self.bind_with(
            g,
            crate::egraph::decision::binding::Member { class: site, node },
            Orientation::Commutative,
        )
    }
    fn bind_with(
        &self,
        g: &EGraph,
        crate::egraph::decision::binding::Member { class: site, node }: crate::egraph::decision::binding::Member<'_>,
        permitted: Orientation,
    ) -> Option<(Orientation, Vec<EClassId>)> {
        let mut x = Contraction {
            g,
            schema: self,
            orientation: Orientation::Ordered,
            wiring: vec![site; self.lhs.variables.len()],
        };
        if !x.gate(self.lhs.root(), node, &[]) {
            if permitted == Orientation::Ordered {
                return None;
            }
            x.orientation = Orientation::Commutative;
            if !x.gate(self.lhs.root(), node, &[]) {
                return None;
            }
        }
        Some((x.orientation, x.wiring))
    }
    fn instantiate(&self, wiring: &[EClassId]) -> RewriteAction {
        let right = self.rhs.as_ref().expect("missing output declaration");
        let ordered: Vec<_> = self.ports.output.iter().map(|&i| wiring[i]).collect();
        right.emit(&ordered)
    }
}

#[cfg(test)]
mod controls {
    use super::*;
    use crate::egraph::TemplatePattern;

    /// Compare the ordered DAG modulo a bijection on fresh IDs. The
    /// independent template walker allocates in DFS order. The diagnostic
    /// commit check below is stronger and requires identical allocation.
    fn same_wiring(
        plan: &super::super::PredictedRewrite,
        expected: &super::super::PredictedRewrite,
    ) -> bool {
        let base = plan.base_classes;
        assert_eq!(base, expected.base_classes);
        if plan.minted.len() != expected.minted.len() {
            return false;
        }
        let mut renamed = Vec::new();
        let rename = |id: EClassId, mapping: &[EClassId]| {
            if id.index() < base {
                id
            } else {
                mapping[id.index() - base]
            }
        };
        for mut op in plan.minted.iter().copied() {
            for slot in op.children_slice_mut() {
                *slot = rename(*slot, &renamed);
            }
            let Some(j) = expected.minted.iter().position(|n| *n == op) else {
                return false;
            };
            let id = EClassId::from_index(base + j);
            assert!(!renamed.contains(&id));
            renamed.push(id);
        }
        plan.root.map(|id| rename(id, &renamed)) == expected.root
    }
    // Use the standard template instantiator as an independent RHS oracle.
    // The handwritten matcher separately tests which orientations it admits.
    #[test]
    fn ordered_wires_repetition_and_symmetry() {
        let rules = RuleSet::runtime();
        let mut total = 0;
        for r in rules.indices() {
            let rule = rules.rule(r);
            let Some(s) = Schema::derive(rule) else {
                continue;
            };
            let Some(right) = &s.rhs else { continue };
            let mut arena = ExprArena::new();
            let rhs = rule.rhs_template(&mut arena).expect("missing pair");
            let pattern = TemplatePattern::new(arena, &[rhs]);
            let n = s
                .lhs
                .cols
                .iter()
                .filter(|c| matches!(c,Column::Gate(k,p) if k.is_commutative() && p.len()==2))
                .count();
            let mut cases = 0;
            let mut admitted = 0;
            let mut identical = 0;
            let mut alternates = 0;
            for permutation in 0..1usize << n {
                for coincident in [false, true] {
                    let mut g = EGraph::new();
                    let mut before = Vec::new();
                    let mut bits = permutation;
                    let mut root = None;
                    for c in &s.lhs.cols {
                        let node = match c {
                            Column::Input(i) => {
                                ENode::Var(if coincident { 0 } else { s.lhs.variables[*i] })
                            }
                            Column::Literal(l) => ENode::Const(*l),
                            Column::Gate(op, inputs) => {
                                let mut children: Vec<_> =
                                    inputs.iter().map(|&i| before[i]).collect();
                                if op.is_commutative() && inputs.len() == 2 {
                                    if bits & 1 != 0 {
                                        children.swap(0, 1);
                                    }
                                    bits >>= 1;
                                }
                                ENode::apply(*op, &children)
                            }
                        };
                        root = Some(node);
                        before.push(g.add(node));
                    }
                    let node = root.expect("empty lhs");
                    let site = before[s.lhs.root()];
                    let (order, w) = s.bind(&g, site, &node).expect("declared pattern missed");
                    alternates += usize::from(order == Orientation::Commutative);
                    let act = s.instantiate(&w);
                    let mut pending = Default::default();
                    let plan = g.predict_rewrite(&act, &mut pending);
                    assert!(plan.root.is_some());
                    let mut bindings =
                        vec![site; 1 + usize::from(*s.lhs.variables.iter().max().expect("input"))];
                    for (&var, &producer) in s.lhs.variables.iter().zip(&w) {
                        bindings[usize::from(var)] = producer;
                    }
                    for (index, &v) in right.variables.iter().enumerate() {
                        assert_eq!(w[s.ports.output[index]], bindings[usize::from(v)]);
                    }
                    let oracle = RewriteAction::Instantiate {
                        template: pattern.clone(),
                        entry: 0,
                        bindings,
                    };
                    let expected = g.predict_rewrite(&oracle, &mut pending);
                    assert!(
                        same_wiring(&plan, &expected),
                        "template evaluation disagrees for {}",
                        rule.name()
                    );
                    if let Some(old) = rule.apply(&g, site, &node) {
                        admitted += 1;
                        let reference = g.predict_rewrite(&old, &mut pending);
                        if plan.root == reference.root && plan.minted == reference.minted {
                            identical += 1;
                        } else {
                            // Can another declared law account for the gap?
                            // Probe root composition only. Neither expression
                            // normalization nor a rule-name case is allowed.
                            let proof = rules
                                .indices()
                                .find(|&j| {
                                    let Some(composed) = crate::egraph::TemplateRewrite::compose(
                                        rule,
                                        rules.rule(j),
                                        &[],
                                    ) else {
                                        return false;
                                    };
                                    let candidate =
                                        Schema::derive(&composed).expect("composed template");
                                    let Some((_, slots)) = candidate.bind_with(
                                        &g,
                                        crate::egraph::decision::binding::Member {
                                            class: site,
                                            node: &node,
                                        },
                                        Orientation::Ordered,
                                    ) else {
                                        return false;
                                    };
                                    let patched = g.predict_rewrite(
                                        &candidate.instantiate(&slots),
                                        &mut pending,
                                    );
                                    same_wiring(&patched, &reference)
                                })
                                .expect("no declared composition recovers the original edit");
                            std::println!("COMPOSE {} {}", r.get(), proof.get());
                        }
                    }
                    cases += 1;
                }
            }

            total += cases;
            std::println!(
                "FIXTURE {} {cases} {admitted} {identical} {alternates}",
                r.get()
            );
        }
        assert!(total > 0);
    }

    #[test]
    fn factor_rejects_distinct_operands_then_observes_a_merge() {
        let mut g = EGraph::new();
        let [a, b, c, d] = std::array::from_fn(|i| g.add(ENode::Var(i as u8)));
        let l = g.add(ENode::apply(OpKind::Mul, &[a, b]));
        let r = g.add(ENode::apply(OpKind::Mul, &[c, d]));
        let node = ENode::apply(OpKind::Add, &[l, r]);
        let site = g.add(node);
        let rules = RuleSet::runtime();
        let rule = rules
            .indices()
            .map(|j| rules.rule(j))
            .find(|x| x.name() == "factor")
            .expect("factor");
        let s = Schema::derive(rule).expect("template");
        assert!(s.bind(&g, site, &node).is_none());
        assert_eq!(g.union(a, d), a);
        g.rebuild();
        let (order, w) = s.bind(&g, site, &node).expect("opposite port");
        assert_eq!(order, Orientation::Commutative);
        assert_eq!(w, [a, b, a, c]);
    }
}

use crate::egraph::native::RuleIdx;
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

#[derive(Default)]
struct Counters {
    ordered: AtomicUsize,
    transposed: AtomicUsize,
    unpaired: AtomicUsize,
    other_binding: AtomicUsize,
    other_edit: AtomicUsize,
}

/// Successful matcher returns, including previews. A returned edit may
/// still miss the caller's budget or discover an already-known equality.
#[derive(Clone, Debug)]
pub struct MatrixCounts {
    pub rule: String,
    pub paired: bool,
    pub ordered: usize,
    pub transposed: usize,
    pub unpaired: usize,
    pub other_binding: usize,
    pub other_edit: usize,
}

#[must_use = "inspect the per-rule routing counters after the search"]
pub struct MatrixAudit(Vec<(String, bool, Arc<Counters>)>);
impl MatrixAudit {
    pub fn counts(&self) -> impl Iterator<Item = MatrixCounts> + '_ {
        self.0.iter().map(|(rule, paired, c)| MatrixCounts {
            rule: rule.clone(),
            paired: *paired,
            ordered: c.ordered.load(Ordering::Relaxed),
            transposed: c.transposed.load(Ordering::Relaxed),
            unpaired: c.unpaired.load(Ordering::Relaxed),
            other_binding: c.other_binding.load(Ordering::Relaxed),
            other_edit: c.other_edit.load(Ordering::Relaxed),
        })
    }
}

/// A pair of templates describes wiring. It need not express a guard or
/// the same choice among several possible matches in a class. The checked
/// profile keeps all instances and returns the projected plan only on
/// agreement about the root and every fresh producer in allocation order.
struct Checked {
    original: RuleSet,
    at: RuleIdx,
    pair: Option<Schema>,
    c: Arc<Counters>,
}
impl Checked {
    fn rule(&self) -> &dyn Rewrite {
        self.original.rule(self.at)
    }
}
impl Rewrite for Checked {
    fn name(&self) -> &str {
        self.rule().name()
    }
    fn instance_name(&self) -> &str {
        self.rule().instance_name()
    }
    fn specialization(&self) -> Option<OpKind> {
        self.rule().specialization()
    }
    fn root_shapes(&self) -> RootShapes {
        self.rule().root_shapes()
    }
    fn lhs_template(&self, a: &mut ExprArena) -> Option<ExprId> {
        self.rule().lhs_template(a)
    }
    fn rhs_template(&self, a: &mut ExprArena) -> Option<ExprId> {
        self.rule().rhs_template(a)
    }
    fn apply(&self, g: &EGraph, site: EClassId, n: &ENode) -> Option<RewriteAction> {
        self.scheduled(
            g,
            crate::egraph::decision::binding::Member {
                class: site,
                node: n,
            },
            crate::egraph::decision::binding::Order::FIRST,
        )
    }
    fn scheduled(
        &self,
        g: &EGraph,
        crate::egraph::decision::binding::Member {
            class: site,
            node: n,
        }: crate::egraph::decision::binding::Member<'_>,
        order: crate::egraph::decision::binding::Order<'_>,
    ) -> Option<RewriteAction> {
        let reference = self.rule().scheduled(
            g,
            crate::egraph::decision::binding::Member {
                class: site,
                node: n,
            },
            order,
        )?;
        let Some(schema) = &self.pair else {
            self.c.unpaired.fetch_add(1, Ordering::Relaxed);
            return Some(reference);
        };
        let Some((orientation, w)) = schema.bind(g, site, n) else {
            self.c.other_binding.fetch_add(1, Ordering::Relaxed);
            return Some(reference);
        };
        let projected = schema.instantiate(&w);
        let mut pending = Default::default();
        let reference_edit = g.predict_rewrite(&reference, &mut pending);
        let projected_edit = g.predict_rewrite(&projected, &mut pending);
        if reference_edit.root.is_none()
            || reference_edit.root != projected_edit.root
            || reference_edit.minted != projected_edit.minted
        {
            self.c.other_edit.fetch_add(1, Ordering::Relaxed);
            return Some(reference);
        }
        let counter = match orientation {
            Orientation::Ordered => &self.c.ordered,
            Orientation::Commutative => &self.c.transposed,
        };
        counter.fetch_add(1, Ordering::Relaxed);
        Some(projected)
    }
}

impl RuleSet {
    /// Instrument the entire runtime vocabulary at the native rewrite boundary.
    /// Commit, provenance, budget, policy and extraction remain the caller's.
    pub fn checked_runtime_matrices() -> (Self, MatrixAudit) {
        let original = Self::runtime();
        let mut rows = Vec::new();
        let mut checked: Vec<Box<dyn Rewrite>> = Vec::new();
        for at in original.indices() {
            let pair = Schema::derive(original.rule(at)).filter(|p| p.rhs.is_some());
            let c = Arc::new(Counters::default());
            rows.push((
                original.label_of(at.get()).expect("rule instance"),
                pair.is_some(),
                c.clone(),
            ));
            checked.push(Box::new(Checked {
                original: original.clone(),
                at,
                pair,
                c,
            }));
        }
        let result = Self::new(checked);
        assert_eq!(
            result.ids(),
            original.ids(),
            "matrix adaptation changed rule identity or order"
        );
        (result, MatrixAudit(rows))
    }
}
