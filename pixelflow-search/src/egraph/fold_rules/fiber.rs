//! A fold masked by equality has at most one contributing index when
//! the tested map is injective. Pull its body back to that index.
//! Recognize the direct projection and a translation by an enclosing
//! index. The latter needs both literal ranges to prove exact index sums.
use super::*;

pub(super) struct UniqueFiber;

fn equality(g: &EGraph, mask: EClassId) -> Option<[EClassId; 2]> {
    g.nodes(mask).find_map(|m| {
        if let Some(pair) = binary(m, OpKind::Eq) {
            return Some(pair);
        }
        let [a, b] = binary(m, OpKind::BitAnd)?;
        for (l, r) in [(a, b), (b, a)] {
            for pair in g.nodes(l).filter_map(|n| binary(n, OpKind::Le)) {
                if g.nodes(r).any(|n| binary(n, OpKind::Ge) == Some(pair)) {
                    return Some(pair);
                }
            }
        }
        None
    })
}

fn index(g: &EGraph, id: EClassId, b: Binder) -> bool {
    g.nodes(id)
        .any(|n| matches!(n,ENode::Var(v) if *v==b.var()))
}

fn solve(g: &EGraph, node: &ENode, outer: Option<(Fold, KnownRange)>) -> Option<RewriteAction> {
    let (fold, _, _, body) = node.as_reduce()?;
    let inner = node.known_range()?;
    if inner.is_empty() || inner.stride() != 1 {
        return None;
    }
    let span = inner.range();
    let binder = fold.binder();
    if let Some((b, range)) = outer {
        if b.binder() == binder
            || range.is_empty()
            || range.range().end - 1 + (span.end - 1) > Fold::EXACT_BOUND
        {
            return None;
        }
    }
    g.nodes(body).find_map(|n| {
        if n.op() != Some(OpKind::If) {
            return None;
        }
        let &[mask, term, unit] = n.children_slice() else {
            return None;
        };
        if !g
            .nodes(unit)
            .any(|v| v.literal() == Some(fold.monoid().identity()))
        {
            return None;
        }
        let [a, b] = equality(g, mask)?;
        for (lhs, rhs) in [(a, b), (b, a)] {
            if g.variance(rhs).depends_on(binder.var()) {
                continue;
            }
            let mut plan = PlanBuilder::default();
            let target = HeadRef::Class(rhs);
            let at = if let Some((parent, _)) = outer {
                let offset = g.nodes(lhs).find_map(|n| {
                    let [i, j] = binary(n, OpKind::Add)?;
                    [(i, j), (j, i)].into_iter().find_map(|(i, j)| {
                        (index(g, i, parent.binder()) && index(g, j, binder)).then_some(i)
                    })
                })?;
                plan.op(OpKind::Sub, alloc::vec![target, HeadRef::Class(offset)])
            } else {
                if !index(g, lhs, binder) {
                    continue;
                }
                target
            };
            // Check integrality before subtraction: a fractional target
            // can round to an integer when shifted by a large index.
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
