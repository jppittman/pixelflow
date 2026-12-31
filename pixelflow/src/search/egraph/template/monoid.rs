//! Bounded AC matching. Each unordered group has a residual variable and
//! may share a variable with other groups. Solve the shared binding by
//! multiset meet. Fixed subpatterns consume one atom each. This generates
//! a maximal match, without searching partitions or minting permutations.
use super::{Bindings, TemplateRewrite, match_class};
use crate::ir::{ExprArena, ExprId, Node, OpKind, expr::ExprData};
use crate::search::egraph::{
    EClassId, EGraph, ENode, Rewrite, RewriteAction, RootShapes,
    fold_rules::{HeadRef, PlanBuilder},
};
use std::collections::BTreeMap;

#[derive(Clone, Copy)]
struct Monoid {
    op: OpKind,
    unit: f32,
}
impl Monoid {
    fn new(op: OpKind) -> Self {
        assert!(
            op.is_associative() && op.is_commutative(),
            "expected associative and commutative operator, got {op:?}"
        );
        Self {
            op,
            unit: op
                .identity()
                .expect("a commutative monoid requires an identity"),
        }
    }
    // A product index is an acceleration. Other monoids use a descending
    // witness, merging repeated paths before visiting their children.
    fn terms(self, g: &EGraph, ids: &[EClassId]) -> Bag {
        let mut work = BTreeMap::<EClassId, u64>::new();
        for &id in ids {
            *work.entry(g.find(id)).or_default() += 1;
        }
        let mut atoms = BTreeMap::<EClassId, u64>::new();
        while let Some((id, count)) = work.pop_last() {
            if g.contains_const(id, self.unit) {
                continue;
            }
            if let Some(node) = g.nodes(id).find(|n| {
                n.op() == Some(self.op) && n.children_slice().iter().all(|&c| g.find(c) < id)
            }) {
                for &c in node.children_slice() {
                    let v = work.entry(g.find(c)).or_default();
                    *v = v.checked_add(count).expect("term multiplicity overflow");
                }
            } else {
                let v = atoms.entry(id).or_default();
                *v = v.checked_add(count).expect("term multiplicity overflow");
            }
        }
        atoms.into_iter().collect()
    }
}
type Bag = Vec<(EClassId, u64)>;

#[cfg(test)]
use crate::search::egraph::native::occurrences::split;
fn grouped(plan: &mut PlanBuilder, bag: Bag, monoid: Monoid) -> HeadRef {
    let mut result = None;
    for (id, mut count) in bag {
        let mut power = HeadRef::Class(id);
        while count > 0 {
            if count & 1 != 0 {
                result = Some(result.map_or(power, |r| plan.op(monoid.op, vec![r, power])));
            }
            count >>= 1;
            if count > 0 {
                power = plan.op(monoid.op, vec![power, power]);
            }
        }
    }
    result.unwrap_or_else(|| plan.constant(monoid.unit))
}

type Pattern<'a> = Node<'a, ExprData>;

fn flatten<'a>(op: OpKind, p: Pattern<'a>, out: &mut Vec<Pattern<'a>>) {
    if matches!(*p, ExprData::Op(o) if o == op) {
        for c in p.children() {
            flatten(op, c, out);
        }
    } else {
        out.push(p);
    }
}

struct Equation {
    shared: Option<u8>,
    rest: u8,
    terms: Bag,
}

/// A template matched modulo one commutative monoid. The underlying
/// equation is unchanged, including its RHS and metavariable numbering.
pub struct MonoidRewrite {
    template: TemplateRewrite,
    monoid: Monoid,
    uses: BTreeMap<u8, usize>,
}

impl TemplateRewrite {
    /// Match a root or direct child group modulo the supplied operation.
    /// Groups support one residual variable, optional rigid operands and
    /// at most one variable shared with other groups. Reject unsupported
    /// patterns at registration rather than silently weakening the rule.
    #[must_use]
    pub fn modulo(self, op: OpKind) -> MonoidRewrite {
        let monoid = Monoid::new(op);
        validate_rhs(self.rhs());
        let mut uses = BTreeMap::new();
        let mut groups = vec![];
        let mut rigid = std::collections::BTreeSet::new();
        let lhs = self.lhs();
        let ExprData::Op(root) = *lhs else {
            panic!("expected operator-rooted pattern")
        };
        let parts = if root == op {
            vec![lhs]
        } else {
            lhs.children().collect()
        };
        for p in parts {
            if !matches!(*p, ExprData::Op(o) if o == op) {
                super::collect_metavars(p, &mut rigid);
                continue;
            }
            let mut terms = vec![];
            flatten(op, p, &mut terms);
            let mut slots = vec![];
            for t in terms {
                if let ExprData::Var(v) = *t {
                    assert!(
                        !slots.contains(&v),
                        "nonlinear group requires multiplicity solving"
                    );
                    slots.push(v);
                    *uses.entry(v).or_default() += 1;
                } else {
                    super::collect_metavars(t, &mut rigid);
                }
            }
            groups.push(slots);
        }
        assert!(!groups.is_empty(), "no group for {op:?}");
        assert!(
            uses.keys().all(|v| !rigid.contains(v)),
            "mixed scalar and multiset capture"
        );
        for slots in groups {
            assert!(
                slots.len() <= 2 && slots.iter().filter(|v| uses[v] == 1).count() == 1,
                "each group needs one residual and at most one shared variable"
            );
        }
        MonoidRewrite {
            monoid,
            template: self,
            uses,
        }
    }
}

impl MonoidRewrite {
    fn equation(
        &self,
        g: &EGraph,
        p: Pattern<'_>,
        ids: &[EClassId],
        bindings: &mut Bindings,
    ) -> Option<Equation> {
        let mut terms = self.monoid.terms(g, ids);
        let mut pieces = vec![];
        flatten(self.monoid.op, p, &mut pieces);
        let mut rest = None;
        let mut shared = None;
        for piece in pieces {
            if let ExprData::Var(v) = *piece {
                if self.uses[&v] > 1 {
                    shared = Some(v)
                } else {
                    rest = Some(v)
                }
                continue;
            }
            let pos = terms.iter().position(|&(id, _)| {
                let mut trial = bindings.clone();
                if !match_class(g, piece, id, &mut trial) {
                    return false;
                }
                *bindings = trial;
                true
            })?;
            terms[pos].1 -= 1;
            if terms[pos].1 == 0 {
                terms.remove(pos);
            }
        }
        Some(Equation {
            rest: rest.expect("validated residual"),
            shared,
            terms,
        })
    }
}

fn validate_rhs(p: Pattern<'_>) {
    match *p {
        ExprData::Var(_) | ExprData::Const(crate::ir::Lit::Real(_)) => {}
        ExprData::Op(op) => {
            assert!(
                crate::search::egraph::ops::template_may_name(op),
                "unsupported template operator {op:?}"
            );
            p.children().for_each(validate_rhs);
        }
        _ => panic!("expected scalar algebraic RHS"),
    }
}

fn emit(p: Pattern<'_>, slots: &BTreeMap<u8, HeadRef>, plan: &mut PlanBuilder) -> HeadRef {
    match *p {
        ExprData::Var(v) => slots[&v],
        ExprData::Const(crate::ir::Lit::Real(v)) => plan.constant(v),
        ExprData::Op(op) => {
            let args = p.children().map(|c| emit(c, slots, plan)).collect();
            plan.op(op, args)
        }
        _ => panic!("expected scalar algebraic RHS"),
    }
}

impl Rewrite for MonoidRewrite {
    fn name(&self) -> &str {
        self.template.name()
    }
    fn instance_name(&self) -> &str {
        self.template.instance_name()
    }
    fn specialization(&self) -> Option<OpKind> {
        Some(self.monoid.op)
    }
    fn root_shapes(&self) -> RootShapes {
        self.template.root_shapes()
    }
    fn lhs_template(&self, a: &mut ExprArena) -> Option<ExprId> {
        self.template.lhs_template(a)
    }
    fn rhs_template(&self, a: &mut ExprArena) -> Option<ExprId> {
        self.template.rhs_template(a)
    }
    fn apply(&self, g: &EGraph, _id: EClassId, node: &ENode) -> Option<RewriteAction> {
        let op = node.op()?;
        let lhs = self.template.lhs();
        if !matches!(*lhs, ExprData::Op(o) if o == op) {
            return None;
        }
        let mut bindings = Bindings::new();
        let mut equations = Vec::new();
        if op == self.monoid.op {
            equations.push(self.equation(g, lhs, node.children_slice(), &mut bindings)?);
        } else {
            if lhs.children().count() != node.children_slice().len() {
                return None;
            }
            for (p, &id) in lhs.children().zip(node.children_slice()) {
                if matches!(*p, ExprData::Op(o) if o == self.monoid.op) {
                    equations.push(self.equation(g, p, &[id], &mut bindings)?);
                } else if !match_class(g, p, id, &mut bindings) {
                    return None;
                }
            }
        }
        let (shared, rests) = crate::search::egraph::native::occurrences::match_groups(
            equations
                .iter_mut()
                .map(|e| (e.shared, std::mem::take(&mut e.terms)))
                .collect(),
        );
        if shared.values().any(Vec::is_empty) {
            return None;
        }
        let mut plan = PlanBuilder::default();
        let mut slots: BTreeMap<_, _> = bindings
            .into_iter()
            .map(|(v, id)| (v, HeadRef::Class(id)))
            .collect();
        for (eq, rest) in equations.into_iter().zip(rests) {
            slots.insert(eq.rest, grouped(&mut plan, rest, self.monoid));
        }
        for (v, bag) in shared {
            slots.insert(v, grouped(&mut plan, bag, self.monoid));
        }
        let root = emit(self.template.rhs(), &slots, &mut plan);
        Some(RewriteAction::Plan(plan.finish(root)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::search::egraph::{Limits, RuleSet, Saturation};
    use OpKind::{Add, Mul, Sub};
    #[test]
    fn product_quotients_keep_multiplicity_and_empty_residuals() {
        let mut g = Saturation::over(RuleSet::new(vec![]));
        let [x, y, z] = [0, 1, 2].map(|i| g.add(ENode::Var(i)));
        assert_eq!(
            split(&[(x, 3), (y, 2)], &[(x, 2), (y, 4), (z, 1)]),
            [vec![(x, 2), (y, 2)], vec![(x, 1)], vec![(y, 2), (z, 1)]]
        );
        assert_eq!(
            split(&[(x, 1)], &[(x, 1), (y, 1)]),
            [vec![(x, 1)], vec![], vec![(y, 1)]]
        );
        assert_eq!(split(&[(x, 1)], &[(y, 1)])[0], vec![]);
    }

    fn run(g: &mut Saturation) {
        g.saturate_budgeted(Limits {
            iterations: 4,
            minted: 128,
            applications: Some(128),
        });
    }

    #[test]
    fn additive_cancellation_binds_a_shared_sum_and_the_empty_remainder() {
        // (a + x) - (y + a) = x - y. The shared slot need not come first.
        let mut arena = ExprArena::new();
        let [x, y, a] = [0, 1, 2].map(|v| arena.push_var(v));
        let left = arena.push_binary(Add, a, x);
        let right = arena.push_binary(Add, y, a);
        let lhs = arena.push_binary(Sub, left, right);
        let rhs = arena.push_binary(Sub, x, y);
        let rule = TemplateRewrite::new("cancel-sum", arena, lhs, rhs).modulo(Add);
        let mut g = Saturation::over(RuleSet::new(vec![Box::new(rule)]));
        let [a, b, c] = [0, 1, 2].map(|v| g.add(ENode::Var(v)));
        let ab = g.add(ENode::apply(Add, &[a, b]));
        let ca = g.add(ENode::apply(Add, &[c, a]));
        let cab = g.add(ENode::apply(Add, &[ca, b]));
        let diff = g.add(ENode::apply(Sub, &[cab, ab]));
        run(&mut g);
        let zero = g.add(ENode::constant(0.0));
        let expected = g.add(ENode::apply(Sub, &[c, zero]));
        assert_eq!(g.find(diff), g.find(expected));
    }

    #[test]
    fn rigid_operand_matches_inside_a_group_without_swaps() {
        let mut arena = ExprArena::new();
        let [x, y, z] = [0, 1, 2].map(|v| arena.push_var(v));
        let sum = arena.push_binary(Add, y, z);
        let lhs = arena.push_binary(Mul, x, sum);
        let xy = arena.push_binary(Mul, x, y);
        let xz = arena.push_binary(Mul, x, z);
        let rhs = arena.push_binary(Add, xy, xz);
        let rule = TemplateRewrite::new("unrelated-name", arena, lhs, rhs).modulo(Mul);
        let mut g = Saturation::over(RuleSet::new(vec![Box::new(rule)]));
        let [a, b, c, d] = [0, 1, 2, 3].map(|v| g.add(ENode::Var(v)));
        let sum = g.add(ENode::apply(Add, &[a, b]));
        let left = g.add(ENode::apply(Mul, &[sum, c]));
        let source = g.add(ENode::apply(Mul, &[left, d]));
        run(&mut g);
        let cd = g.add(ENode::apply(Mul, &[c, d]));
        let [l, r] = [a, b].map(|x| g.add(ENode::apply(Mul, &[cd, x])));
        let target = g.add(ENode::apply(Add, &[l, r]));
        assert_eq!(g.find(source), g.find(target));
    }

    #[test]
    #[should_panic(expected = "associative and commutative")]
    fn right_identity_is_insufficient() {
        Monoid::new(Sub);
    }
    #[test]
    #[should_panic(expected = "requires an identity")]
    fn no_invented_unit() {
        Monoid::new(OpKind::Min);
    }
}
