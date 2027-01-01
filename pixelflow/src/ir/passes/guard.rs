//! The guard: what a fold whose bound is a value computes outside the domain
//! of a count.
//!
//! A bound that is a value is read per call, so nothing at compile time knows
//! it names a count. This pass is L5 and L2 of
//! docs/language/2026-10-20-a-bound-is-a-value.md written in the language's own
//! ops: every reachable fold `R` with a value bound comes back as
//!
//! ```text
//! If(dom, If(Lt(lo, hi), R, identity), NaN)
//! ```
//!
//! where `dom` says every value bound is a count, `0 ≤ v ∧ v ≤ 2²⁴ ∧ ⌊v⌋ = v`
//! (a literal bound is one by construction and adds no conjunct). Outside the
//! domain the fold is NaN, and a count that runs backwards is the monoid's
//! identity. The tests use only ordered `Le` and `Lt`, exact `Eq` and `Floor`,
//! none of which is in AGENTS.md's table of what differs by target, so NaN, ±∞
//! and everything past 2²⁴ fail on every tier the same way.
//!
//! **Why an `If`.** `If(m, a, b)` runs the true arm's own block only if any
//! lane of `m` is set, so the loop that is `R` sits in an arm and does not run
//! at all outside the domain. That is what keeps an out-of-domain count from
//! hanging a counter that never reaches its end: an `f32` counter stalls at
//! 2²⁴, and at `-∞` from the start, and on a target whose latch compare is
//! ordered it never meets a NaN end. The arm skip is dispatch, not a fold, and
//! it is the dispatch wanted here. A bound reads no lattice binder (L3), so
//! every lane of every mask here holds one value: no batch is mixed, and the
//! arm runs on every lane or on none.
//!
//! **Why last.** Nothing after this pass rebuilds the `If`, so lowering
//! asserts the shape this pass produced (`R` read only as an `If`'s true arm).
//! Built as arena nodes, every def of the guard takes its variance from the
//! arena's own transfer, like any other node.
//!
//! **Not idempotent.** Run twice, the pass wraps the already-guarded fold
//! again, which is correct and redundant (the outer guard passes exactly when
//! the inner does). [`super::legalize`] runs it once.

use super::rebuild_arena;
use crate::ir::arena::{ExprArena, ExprId};
use crate::ir::expr::ExprData;
use crate::ir::fold::{Bound, Fold};
use crate::ir::kind::OpKind;

/// The last pass of [`super::legalize`]: every reachable fold with a value
/// bound, in its guard (L5, L2). Takes the arena by value, so the identity (no
/// node of the arena is such a fold) moves it back untouched, with no clone and
/// no rebuild to re-order its nodes.
pub(crate) fn guard_value_bounds_owned(mut arena: ExprArena, root: ExprId) -> (ExprArena, ExprId) {
    if !arena.dag().iter().any(|node| has_a_value_bound(node.get())) {
        return (arena, root);
    }
    let root = rebuild_arena(&mut arena, root, |arena, data, kids| {
        let (ExprData::Fold(header), &[init, step, ref values @ ..]) = (data, kids) else {
            return None;
        };
        if !has_a_value_bound(data) {
            return None;
        }
        let (lo, hi) = header.attach(values.iter().copied());
        let folded = arena.push_fold(header.fold(), [lo, hi], [init, step]);
        Some(guard(arena, folded))
    });
    (arena, root)
}

/// Whether `node` is a fold with a bound that is a value.
fn has_a_value_bound(node: &ExprData) -> bool {
    match *node {
        ExprData::Fold(header) => header.lo().value().is_some() || header.hi().value().is_some(),
        _ => false,
    }
}

/// `folded`, a fold already rebuilt, inside its guard. The nodes are pushed in
/// the order they are read, the fold first and the outer `If` last, so that
/// every value an arm reads was constructed before the arm (the order `Layout`
/// relies on).
fn guard(arena: &mut ExprArena, folded: ExprId) -> ExprId {
    // `push_fold` discovers constness again, so the bounds are read from the
    // node it kept, and a pair that came out literal needs no guard.
    let (init, lo, hi) = {
        let n = arena.at(folded);
        let (ExprData::Fold(header), &[init, _, ref values @ ..]) = (n.get(), &*n.kids()) else {
            unreachable!("push_fold pushes a Fold");
        };
        let (lo, hi) = header.attach(values.iter().map(|v| arena.id_of(*v)));
        (arena.id_of(init), lo, hi)
    };
    let domain = match (lo.value(), hi.value()) {
        (Some(low), Some(high)) if low != high => {
            let low = in_domain(arena, low);
            let high = in_domain(arena, high);
            arena.push_binary(OpKind::BitAnd, low, high)
        }
        (Some(term), _) | (None, Some(term)) => in_domain(arena, term),
        (None, None) => return folded,
    };
    let start = term(arena, lo);
    let end = term(arena, hi);
    let runs = arena.push_binary(OpKind::Lt, start, end);
    let ran = arena.push_ternary(OpKind::If, runs, folded, init);
    let nan = arena.push_const(f32::NAN);
    arena.push_ternary(OpKind::If, domain, ran, nan)
}

/// The mask that says `v` names a count: `0 ≤ v ∧ v ≤ 2²⁴ ∧ ⌊v⌋ = v`, with
/// ordered `≤` and exact `=`. NaN fails all three.
fn in_domain(arena: &mut ExprArena, v: ExprId) -> ExprId {
    let zero = arena.push_const(0.0);
    let top = arena.push_const(Fold::EXACT_BOUND as f32);
    let not_below = arena.push_binary(OpKind::Le, zero, v);
    let not_above = arena.push_binary(OpKind::Le, v, top);
    let floor = arena.push_unary(OpKind::Floor, v);
    let whole = arena.push_binary(OpKind::Eq, floor, v);
    let in_range = arena.push_binary(OpKind::BitAnd, not_below, not_above);
    arena.push_binary(OpKind::BitAnd, in_range, whole)
}

/// A bound as a term: its child, or a `Const` of the literal (at most 2²⁴, so
/// exact as an `f32`).
fn term(arena: &mut ExprArena, bound: Bound<ExprId>) -> ExprId {
    match bound {
        Bound::Lit(count) => arena.push_const(count as f32),
        Bound::Value(child) => child,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::fold::{Binder, Monoid};
    use crate::ir::lit::Lit;
    use crate::ir::variance::Variance;
    use alloc::vec::Vec;

    /// A fresh uniform's leaf in `arena`.
    fn uniform(arena: &mut ExprArena, default: f32) -> ExprId {
        let slot = arena.declare_uniform(crate::ir::Uniform::new(default).decl());
        arena.push_uniform(slot)
    }

    /// `⊕_{k ∈ [lo, hi)} (X + k)` over binder slot 0.
    fn counted(
        monoid: Monoid,
        arena: &mut ExprArena,
        lo: Bound<ExprId>,
        hi: Bound<ExprId>,
    ) -> ExprId {
        let binder = Binder::from_slot(0).expect("slot 0 exists");
        let (x, k) = (arena.push_var(0), arena.push_var(binder.var()));
        let body = arena.push_binary(OpKind::Add, x, k);
        arena.push_monoid_fold((monoid, binder), [lo, hi], body)
    }

    /// The nodes reachable from `root`.
    fn reachable(arena: &ExprArena, root: ExprId) -> Vec<ExprId> {
        let mut seen = arena.dag().side_table(false);
        let mut stack = alloc::vec![arena.at(root)];
        let mut order = Vec::new();
        while let Some(n) = stack.pop() {
            if core::mem::replace(&mut seen[n], true) {
                continue;
            }
            order.push(arena.id_of(n));
            stack.extend(n.children());
        }
        order
    }

    /// How many reachable nodes read `id` as a child, counted per edge.
    fn readers(arena: &ExprArena, root: ExprId, id: ExprId) -> usize {
        reachable(arena, root)
            .into_iter()
            .map(|parent| {
                arena
                    .at(parent)
                    .children()
                    .filter(|child| arena.id_of(*child) == id)
                    .count()
            })
            .sum()
    }

    /// The reachable nodes under `root` that apply `op`.
    fn count_of(arena: &ExprArena, root: ExprId, op: OpKind) -> usize {
        reachable(arena, root)
            .into_iter()
            .filter(|id| {
                let n = arena.at(*id);
                match (n.get(), n.child_count()) {
                    (ExprData::Op(o), 1..=3) => *o == op,
                    _ => false,
                }
            })
            .count()
    }

    /// A guard taken apart: `If(domain, If(runs, fold, identity), nan)`.
    struct Guard {
        domain: ExprId,
        runs: ExprId,
        fold: ExprId,
        identity: ExprId,
        nan: ExprId,
    }

    impl Guard {
        fn of(arena: &ExprArena, guarded: ExprId) -> Self {
            let n = arena.at(guarded);
            let (ExprData::Op(OpKind::If), &[domain, ran, nan]) = (n.get(), &*n.kids()) else {
                panic!("the guard is an If");
            };
            let (ExprData::Op(OpKind::If), &[runs, fold, identity]) = (ran.get(), &*ran.kids())
            else {
                panic!("the guard's true arm is an If");
            };
            Self {
                domain: arena.id_of(domain),
                runs: arena.id_of(runs),
                fold: arena.id_of(fold),
                identity: arena.id_of(identity),
                nan: arena.id_of(nan),
            }
        }
    }

    /// With no value bound there is nothing to guard, and the arena moves back
    /// as it came: not cloned, not rebuilt, not re-ordered.
    #[test]
    fn a_kernel_with_no_value_bound_moves_back_untouched() {
        let mut arena = ExprArena::new();
        let sum = counted(Monoid::SUM, &mut arena, Bound::Lit(0), Bound::Lit(8));
        let before = arena.len();
        let (arena, root) = guard_value_bounds_owned(arena, sum);
        assert_eq!((arena.len(), root), (before, sum));
    }

    /// The fold is `R`, the original node, and nothing reads it but the
    /// guard's true arm: the property lowering places the loop by.
    #[test]
    fn a_value_bounded_fold_is_read_only_by_its_guard() {
        let mut arena = ExprArena::new();
        let u = uniform(&mut arena, 8.0);
        let fold = counted(Monoid::SUM, &mut arena, Bound::Lit(0), Bound::Value(u));
        let (arena, root) = guard_value_bounds_owned(arena, fold);

        let guard = Guard::of(&arena, root);
        assert_eq!(guard.fold, fold, "the fold is the original node");
        assert_eq!(readers(&arena, root, fold), 1, "and has one reader");
        assert_eq!(*arena.at(guard.identity), ExprData::Const(Lit::Real(0.0)));
        assert!(matches!(
            *arena.at(guard.nan),
            ExprData::Const(Lit::Real(v)) if v.is_nan()
        ));
        let runs = arena.at(guard.runs);
        let (ExprData::Op(OpKind::Lt), &[start, end]) = (runs.get(), &*runs.kids()) else {
            panic!("the arm runs while lo < hi");
        };
        assert_eq!(*start, ExprData::Const(Lit::Real(0.0)));
        assert_eq!(end, arena.at(u));
    }

    /// A literal bound is a count already: only a value is tested, so `[0, u)`
    /// has the domain test of `u` alone, two `≤`.
    #[test]
    fn a_literal_bound_adds_no_domain_test() {
        let mut arena = ExprArena::new();
        let u = uniform(&mut arena, 8.0);
        let fold = counted(Monoid::SUM, &mut arena, Bound::Lit(0), Bound::Value(u));
        let (arena, root) = guard_value_bounds_owned(arena, fold);
        let domain = Guard::of(&arena, root).domain;
        assert_eq!(count_of(&arena, domain, OpKind::Le), 2);
        assert_eq!(count_of(&arena, domain, OpKind::Floor), 1);
        assert_eq!(count_of(&arena, domain, OpKind::Eq), 1);
        assert_eq!(count_of(&arena, domain, OpKind::BitAnd), 2);
    }

    /// The same for a value `lo` beside a literal `hi`: `[u, 8)` has the domain
    /// test of `u` alone, so that a `u` outside the domain is NaN though the end
    /// is a count already.
    #[test]
    fn a_value_lo_beside_a_literal_hi_has_the_domain_test_of_lo() {
        let mut arena = ExprArena::new();
        let u = uniform(&mut arena, 3.0);
        let fold = counted(Monoid::SUM, &mut arena, Bound::Value(u), Bound::Lit(8));
        let (arena, root) = guard_value_bounds_owned(arena, fold);
        let guard = Guard::of(&arena, root);
        assert!(
            reachable(&arena, guard.domain).contains(&u),
            "the domain reads u"
        );
        assert_eq!(count_of(&arena, guard.domain, OpKind::Le), 2);
        assert_eq!(count_of(&arena, guard.domain, OpKind::Floor), 1);
        assert_eq!(count_of(&arena, guard.domain, OpKind::Eq), 1);
        assert_eq!(count_of(&arena, guard.domain, OpKind::BitAnd), 2);
        let runs = arena.at(guard.runs);
        let (ExprData::Op(OpKind::Lt), &[start, end]) = (runs.get(), &*runs.kids()) else {
            panic!("the arm runs while lo < hi");
        };
        assert_eq!(start, arena.at(u));
        assert_eq!(*end, ExprData::Const(Lit::Real(8.0)));
    }

    /// Each value bound is tested, once however often it is read: `[m, n)` tests
    /// both and joins the tests, `[u, u)` tests the one.
    #[test]
    fn two_value_bounds_are_each_in_the_domain() {
        let mut arena = ExprArena::new();
        let m = uniform(&mut arena, 2.0);
        let n = uniform(&mut arena, 6.0);
        let both = counted(Monoid::SUM, &mut arena, Bound::Value(m), Bound::Value(n));
        let (arena, root) = guard_value_bounds_owned(arena, both);
        let guard = Guard::of(&arena, root);
        let domain = arena.at(guard.domain);
        let (ExprData::Op(OpKind::BitAnd), &[low, high]) = (domain.get(), &*domain.kids()) else {
            panic!("the two tests are joined");
        };
        assert_eq!(count_of(&arena, arena.id_of(low), OpKind::Floor), 1);
        assert_eq!(count_of(&arena, arena.id_of(high), OpKind::Floor), 1);
        let runs = arena.at(guard.runs);
        assert_eq!(*runs, ExprData::Op(OpKind::Lt));
        assert_eq!(&*runs.kids(), &[arena.at(m), arena.at(n)]);
        assert_eq!(count_of(&arena, guard.domain, OpKind::Le), 4);

        let mut arena = ExprArena::new();
        let u = uniform(&mut arena, 3.0);
        let same = counted(Monoid::SUM, &mut arena, Bound::Value(u), Bound::Value(u));
        let (arena, root) = guard_value_bounds_owned(arena, same);
        let domain = Guard::of(&arena, root).domain;
        assert_eq!(count_of(&arena, domain, OpKind::Le), 2, "one test of u");
    }

    /// The guard varies with its bounds and the fold with its body, so that the
    /// tests of a uniform are computed once per call while the loop over `X`
    /// runs per sample: every def takes the variance of the arena's transfer.
    #[test]
    fn the_guard_varies_with_the_bounds_and_the_fold_with_its_body() {
        let mut arena = ExprArena::new();
        let u = uniform(&mut arena, 8.0);
        let fold = counted(Monoid::SUM, &mut arena, Bound::Lit(0), Bound::Value(u));
        let (arena, root) = guard_value_bounds_owned(arena, fold);
        let variance = crate::ir::variance::table(arena.dag());
        let guard = Guard::of(&arena, root);
        let at = |id: ExprId| variance[arena.at(id)];
        assert_eq!(at(guard.domain), Variance::CONST);
        assert_eq!(at(guard.runs), Variance::CONST);
        assert_eq!(at(guard.fold), Variance::X, "the body reads X");
        assert_eq!(at(root), at(guard.fold), "and so does the guard around it");
    }

    /// A bound on an enclosing fold's index varies with that fold's binder, so
    /// the tests of the inner count are the outer fold's and run once per outer
    /// trip, and the outer fold stays the root.
    #[test]
    fn a_bound_on_an_enclosing_index_is_guarded_inside_that_fold() {
        let mut arena = ExprArena::new();
        let outer = Binder::from_slot(1).expect("slot 1 exists");
        let i = arena.push_var(outer.var());
        let inner = counted(Monoid::SUM, &mut arena, Bound::Lit(0), Bound::Value(i));
        let root =
            arena.push_monoid_fold((Monoid::SUM, outer), [Bound::Lit(0), Bound::Lit(8)], inner);
        let (arena, root) = guard_value_bounds_owned(arena, root);

        let outer_fold = arena.at(root);
        let (ExprData::Fold(_), &[_, step, ..]) = (outer_fold.get(), &*outer_fold.kids()) else {
            panic!("the outer fold stays the root");
        };
        let (_, &[guarded_inner, _]) = (step.get(), &*step.kids()) else {
            panic!("the outer step is Add(guarded_inner, acc)");
        };
        let guard = Guard::of(&arena, arena.id_of(guarded_inner));
        assert_eq!(guard.fold, inner);
        assert_eq!(readers(&arena, root, inner), 1);
        let variance = crate::ir::variance::table(arena.dag());
        assert_eq!(
            variance[arena.at(guard.domain)],
            Variance::from_var(outer.var())
        );
    }

    /// A bound that names no count is a value for the guard to make NaN: it is
    /// tested like any term, and nothing here panics.
    #[test]
    fn a_literal_outside_the_domain_is_still_guarded() {
        let mut arena = ExprArena::new();
        let half = arena.push_const(2.5);
        let fold = counted(Monoid::SUM, &mut arena, Bound::Lit(0), Bound::Value(half));
        let (arena, root) = guard_value_bounds_owned(arena, fold);
        let guard = Guard::of(&arena, root);
        assert_eq!(count_of(&arena, guard.domain, OpKind::Floor), 1);
        let runs = arena.at(guard.runs);
        let (ExprData::Op(OpKind::Lt), &[_, end]) = (runs.get(), &*runs.kids()) else {
            panic!("the arm runs while lo < hi");
        };
        assert_eq!(end, arena.at(half));
    }

    /// The arm that is not the loop is the monoid's identity, whatever the
    /// monoid: what an empty range folds to.
    #[test]
    fn the_identity_arm_is_the_monoids() {
        for (monoid, identity) in [
            (Monoid::SUM, 0.0),
            (Monoid::PRODUCT, 1.0),
            (Monoid::MIN, f32::INFINITY),
            (Monoid::MAX, f32::NEG_INFINITY),
        ] {
            let mut arena = ExprArena::new();
            let u = uniform(&mut arena, 8.0);
            let fold = counted(monoid, &mut arena, Bound::Lit(0), Bound::Value(u));
            let (arena, root) = guard_value_bounds_owned(arena, fold);
            let arm = Guard::of(&arena, root).identity;
            assert_eq!(*arena.at(arm), ExprData::Const(Lit::Real(identity)));
        }
    }

    /// Everything above the fold is rebuilt over its guard: a parent that read
    /// the fold reads the guarded fold, and the fold has no reader but the guard.
    #[test]
    fn a_parent_of_the_fold_reads_its_guard() {
        let mut arena = ExprArena::new();
        let u = uniform(&mut arena, 8.0);
        let fold = counted(Monoid::SUM, &mut arena, Bound::Lit(0), Bound::Value(u));
        let two = arena.push_const(2.0);
        let product = arena.push_binary(OpKind::Mul, fold, two);
        let (arena, root) = guard_value_bounds_owned(arena, product);
        let product = arena.at(root);
        let (ExprData::Op(OpKind::Mul), &[guarded, _]) = (product.get(), &*product.kids()) else {
            panic!("the product survives");
        };
        assert_eq!(Guard::of(&arena, arena.id_of(guarded)).fold, fold);
        assert_eq!(readers(&arena, root, fold), 1);
        assert_eq!(count_of(&arena, root, OpKind::If), 2);
    }
}
