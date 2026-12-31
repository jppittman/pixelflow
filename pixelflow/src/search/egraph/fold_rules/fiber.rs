//! A fold restricted to a singleton preimage can evaluate its body at
//! the inverse image. The mask still has to prove membership in the range.
use super::super::quotient::{Comparison, variable};
use super::*;

pub(super) struct UniqueFiber;

/// Invert a projection, a translation or a reflection. An enclosing
/// literal range proves the offset exact. No assumption is made about
/// the query's integrality, or the algebra of the selected term.
fn inverse(
    g: &EGraph,
    [lhs, rhs]: [EClassId; 2],
    binder: Binder,
    outer: Option<Binder>,
    plan: &mut PlanBuilder,
) -> Option<(HeadRef, Variance)> {
    let reads = g.variance(rhs);
    if reads.depends_on(binder.var()) {
        return None;
    }
    let target = HeadRef::Class(rhs);
    let Some(parent) = outer else {
        return variable(g, lhs, binder.var()).then_some((target, reads));
    };
    let reads = reads.union(Variance::from_var(parent.var()));
    g.nodes(lhs).find_map(|n| {
        let (a, b) = n.binary_operands()?;
        let (offset, first) = if variable(g, a, parent.var()) && variable(g, b, binder.var()) {
            (HeadRef::Class(a), true)
        } else if variable(g, b, parent.var()) && variable(g, a, binder.var()) {
            (HeadRef::Class(b), false)
        } else {
            return None;
        };
        let at = match n.op()? {
            OpKind::Add => plan.op(OpKind::Sub, alloc::vec![target, offset]),
            OpKind::Sub if first => plan.op(OpKind::Sub, alloc::vec![offset, target]),
            OpKind::Sub => plan.op(OpKind::Add, alloc::vec![target, offset]),
            _ => return None,
        };
        Some((at, reads))
    })
}

/// Whether `lit` is `monoid`'s identity. `ANY` folds words as well as masks
/// (`Bits::or_over`), and a word body spells the clear lane as the word 0.
fn is_identity(monoid: Monoid, lit: Lit) -> bool {
    lit == monoid.identity() || (monoid == Monoid::ANY && lit == Lit::Int(0))
}

fn solve(g: &EGraph, node: &ENode, outer: Option<(Fold, KnownRange)>) -> Option<RewriteAction> {
    let (fold, _, _, body) = node.as_reduce()?;
    let inner = node.known_range()?;
    if inner.is_empty() || inner.stride() != 1 {
        return None;
    }
    let span = inner.range();
    let binder = fold.binder();
    if let Some((b, range)) = outer
        && (b.binder() == binder
            || range.is_empty()
            || range.range().end - 1 + (span.end - 1) > Fold::EXACT_BOUND)
    {
        return None;
    }
    g.nodes(body).find_map(|n| {
        if n.op() != Some(OpKind::If) {
            return None;
        }
        let &[mask, yes, no] = n.children_slice() else {
            return None;
        };
        let unit = |id| {
            g.nodes(id).any(|v| {
                v.literal()
                    .is_some_and(|lit| is_identity(fold.monoid(), lit))
            })
        };
        let comparison = || Comparison::read(g, mask);
        let (term, unit, [a, b]) = if unit(no) {
            (yes, no, comparison()?.equal()?)
        } else if unit(yes) {
            (no, yes, comparison()?.unequal()?)
        } else {
            return None;
        };
        for [lhs, rhs] in [[a, b], [b, a]] {
            let mut plan = PlanBuilder::default();
            let Some((at, introduces)) = inverse(
                g,
                [lhs, rhs],
                binder,
                outer.map(|(f, _)| f.binder()),
                &mut plan,
            ) else {
                continue;
            };
            // Check integrality before inversion. A fractional query can
            // round to an integer when shifted by a large offset.
            let target = HeadRef::Class(rhs);
            let floor = plan.op(OpKind::Floor, alloc::vec![target]);
            let whole = plan.op(OpKind::Eq, alloc::vec![floor, target]);
            let lo = plan.constant(span.start as f32);
            let hi = plan.constant(span.end as f32);
            let lower = plan.op(OpKind::Ge, alloc::vec![at, lo]);
            let upper = plan.op(OpKind::Lt, alloc::vec![at, hi]);
            let bounds = plan.op(OpKind::BitAnd, alloc::vec![lower, upper]);
            let valid = plan.op(OpKind::BitAnd, alloc::vec![whole, bounds]);
            let value = plan.substitute(
                g,
                term,
                Substitution {
                    binder,
                    introduces,
                    leaf: |_: &mut PlanBuilder, _| at,
                },
            )?;
            let mut result = plan.op(OpKind::If, alloc::vec![valid, value, HeadRef::Class(unit)]);
            if let Some((parent_fold, range)) = outer {
                let (f, lo, hi) = parent_fold.over(range);
                result = plan.reduce(f, lo, hi, result);
            }
            return Some(RewriteAction::Plan(plan.finish(result)));
        }
        None
    })
}

impl Rewrite for UniqueFiber {
    fn name(&self) -> &str {
        "unique-fiber"
    }
    fn root_shapes(&self) -> RootShapes {
        RootShapes::kind(OpKind::Reduce)
    }
    fn apply(&self, g: &EGraph, _: EClassId, node: &ENode) -> Option<RewriteAction> {
        let (fold, _, _, body) = node.as_reduce()?;
        let range = node.known_range()?;
        solve(g, node, None).or_else(|| {
            g.nodes(body)
                .find_map(|inner| solve(g, inner, Some((fold, range))))
        })
    }
}
