//! Factor the common demand of a priority chain before ownership places
//! shared definitions. For masks A and B, A ∨ (¬A ∧ B) = A ∨ B. Thus
//!
//! `if A { p } else if B { q } else { r }`
//!
//! can run as `(A | B).select(A.select(p,q), r)`. The first matching arm
//! still wins, and a batch missing both can skip work shared by p and q.
//! The union is a sufficient guard for every subset of the hit arms.

use crate::{error::CompileError, pass::Pass};
use alloc::{vec, vec::Vec};
use pixelflow_ir::{ExprArena, ExprId, ExprNode, OpKind, variance::compute_arena_variance};

pub(crate) struct FactorDemand;

#[derive(Clone, Copy, Default)]
struct Demand {
    first: bool,
    later: bool,
    outside: bool,
    later_mask: bool,
}

impl Demand {
    fn include(&mut self, other: Self) {
        self.first |= other.first;
        self.later |= other.later;
        self.outside |= other.outside;
        self.later_mask |= other.later_mask;
    }
}

// Only sharing across the outermost split can move work from the root
// into the new region. A reader in the fallback or a mask keeps it outside.
fn shares_work(arena: &ExprArena, arms: &[(ExprId, ExprId)], fallback: ExprId) -> bool {
    let mut uses = vec![Demand::default(); arena.len()];
    uses[fallback.0 as usize].outside = true;
    for (i, &(mask, hit)) in arms.iter().enumerate() {
        uses[mask.0 as usize].outside = true;
        uses[mask.0 as usize].later_mask |= i != 0;
        let demand = &mut uses[hit.0 as usize];
        demand.first |= i == 0;
        demand.later |= i != 0;
    }
    let variance = compute_arena_variance(arena);
    let mut shared = false;
    for (id, node) in arena.nodes().rev() {
        let i = id.0 as usize;
        let d = uses[i];
        // A union tests later masks even on an all-first batch. Do not
        // speculate a loop or an unchecked address to decide a guard.
        if d.later_mask
            && matches!(
                node,
                ExprNode::Reduce { .. } | ExprNode::Binary(OpKind::RawGather, ..)
            )
        {
            return false;
        }
        if d.first
            && d.later
            && !d.outside
            && variance[i].depends_on_x()
            && !matches!(node, ExprNode::Var(_))
        {
            shared = true;
        }
        for child in arena.children(id) {
            uses[child.0 as usize].include(d);
        }
    }
    shared
}

impl Pass for FactorDemand {
    type Input = (ExprArena, ExprId);
    type Output = Self::Input;
    fn run(self, (mut arena, root): Self::Input) -> Result<Self::Output, CompileError> {
        // Only the root priority chain. Its last miss is the fallback,
        // and no reader outside this expression can observe an inner choice.
        let mut arms = Vec::new();
        let mut fallback = root;
        while let ExprNode::Ternary(OpKind::If, mask, hit, miss) = arena.node(fallback) {
            arms.push((mask, hit));
            fallback = miss;
        }
        if arms.len() < 2 || !shares_work(&arena, &arms, fallback) {
            return Ok((arena, root));
        }
        let (mut guard, mut body) = arms.pop().expect("at least two arms");
        for (mask, hit) in arms.into_iter().rev() {
            guard = arena.push_binary(OpKind::BitOr, guard, mask);
            body = arena.push_ternary(OpKind::If, mask, hit, body);
        }
        let result = arena.push_ternary(OpKind::If, guard, body, fallback);
        Ok((arena, result))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pixelflow_ir::Kernel;

    fn factor(field: &Kernel) -> (ExprArena, ExprId) {
        let linked = field.linked();
        let mut arena = ExprArena::new();
        let root = arena.splice_term(linked.term());
        FactorDemand.run((arena, root)).expect("factor demand")
    }

    #[test]
    fn priority_chain_groups_only_the_hits() {
        let x = Kernel::x();
        let common = x.mul(&x);
        let [a, b, c] = [2., 4., 6.].map(|v| x.lt(&Kernel::constant(v)));
        let [p, q, r] = [1., 2., 3.].map(|v| common.add(&Kernel::constant(v)));
        let chain = a.select(&p, b.select(&q, c.select(&r, 0.)));
        let (arena, root) = factor(&chain);
        let expected = c.or(&b).or(&a).select(a.select(p, b.select(q, r)), 0.);
        assert!(arena.at(root).subtree_eq(expected.root()));
    }

    #[test]
    fn no_guard_for_unshared_or_unavoidable_work() {
        let x = Kernel::x();
        let heavy = x.sin();
        let a = x.lt(&Kernel::constant(2.));
        let b = x.lt(&Kernel::constant(4.));
        let p = heavy.neg();
        let q = heavy.abs();
        let costly_mask = Kernel::sum_over(5, |i| x.add(i)).lt(&Kernel::constant(30.));
        for chain in [
            a.select(&p, b.select(x.cos(), 0.)),
            a.select(&p, b.select(&q, &heavy)),
            a.select(&p, heavy.lt(&x).select(&q, 0.)),
            a.select(&p, costly_mask.select(&q, 0.)),
        ] {
            let (arena, root) = factor(&chain);
            assert!(arena.at(root).subtree_eq(chain.root()));
        }
    }
}
