//! `SaturationStop` is read off the loop that stops, never inferred from the
//! counts. Pinned here because the class-cap case is invisible to the counts:
//! `apply_rule` truncates its own scan to keep `classes.len()` at or under
//! the cap, so a capped run and a quiesced run can end with the same
//! `iterations` and `classes_after` — and the same zero-union final sweep.

use pixelflow_ir::OpKind;
use pixelflow_ir::arena::{ExprArena, ExprId};
use pixelflow_search::egraph::native::{Limits, RuleSet, Saturation, SaturationStop, all_rules};

/// `(x + y)² · (x − y) + (x · y + y · x) · (x + y)` — enough shared algebra
/// (commutativity, distribution, FMA shapes) that saturation wants far more
/// e-classes than the handful it starts with.
fn busy_expression() -> (ExprArena, ExprId) {
    let mut a = ExprArena::new();
    let x = a.push_var(0);
    let y = a.push_var(1);
    let sum = a.push_binary(OpKind::Add, x, y);
    let diff = a.push_binary(OpKind::Sub, x, y);
    let sq = a.push_binary(OpKind::Mul, sum, sum);
    let lhs = a.push_binary(OpKind::Mul, sq, diff);
    let xy = a.push_binary(OpKind::Mul, x, y);
    let yx = a.push_binary(OpKind::Mul, y, x);
    let twice = a.push_binary(OpKind::Add, xy, yx);
    let rhs = a.push_binary(OpKind::Mul, twice, sum);
    let root = a.push_binary(OpKind::Add, lhs, rhs);
    (a, root)
}

fn egraph_of(arena: &ExprArena, root: ExprId) -> Saturation {
    let mut eg = Saturation::over(RuleSet::new(all_rules()));
    pixelflow_search::egraph::native::insert(
        arena.term(root),
        &mut eg,
        pixelflow_search::egraph::Vocabulary::Templates,
    )
    .expect("insert into e-graph");
    eg
}

#[test]
fn class_cap_reports_class_cap_not_quiesced() {
    let (arena, root) = busy_expression();
    let mut eg = egraph_of(&arena, root);
    let cap = eg.num_classes() + 2;
    let stats = eg.saturate_budgeted(Limits {
        iterations: 100,
        minted: cap,
        applications: None,
    });
    assert_eq!(stats.stop, SaturationStop::MintedCap, "{stats:?}");
    assert!(
        eg.num_classes() <= cap,
        "budget scan must hold the cap: {stats:?}"
    );
}

/// `x + y`: commutativity has one thing to say and then nothing applies.
fn small_expression() -> (ExprArena, ExprId) {
    let mut a = ExprArena::new();
    let x = a.push_var(0);
    let y = a.push_var(1);
    let root = a.push_binary(OpKind::Add, x, y);
    (a, root)
}

#[test]
fn full_sweep_with_zero_unions_is_quiesced() {
    let (arena, root) = small_expression();
    let mut eg = egraph_of(&arena, root);
    let stats = eg.saturate_budgeted(Limits {
        iterations: 100,
        minted: 10_000,
        applications: None,
    });
    assert_eq!(stats.stop, SaturationStop::Quiesced, "{stats:?}");
    assert!(stats.iterations < 100, "{stats:?}");
}

/// The busy expression under production's largest class budget: it is the
/// cap, not quiescence, that ends the run — the case the pre-`truncated`
/// loop reported as converged.
#[test]
fn busy_expression_under_production_cap_is_class_capped() {
    let (arena, root) = busy_expression();
    let mut eg = egraph_of(&arena, root);
    let stats = eg.saturate_budgeted(Limits {
        iterations: 100,
        minted: 10_000,
        applications: None,
    });
    assert_eq!(stats.stop, SaturationStop::MintedCap, "{stats:?}");
}

#[test]
fn zero_iterations_is_iteration_ceiling() {
    let (arena, root) = busy_expression();
    let mut eg = egraph_of(&arena, root);
    let stats = eg.saturate_budgeted(Limits {
        iterations: 0,
        minted: 10_000,
        applications: None,
    });
    assert_eq!(stats.stop, SaturationStop::IterationCeiling, "{stats:?}");
    assert_eq!(stats.iterations, 0);
}

/// A truncated sweep is that budget's stop reason even when it also committed
/// unions — the two are independent facts. The reviewer's reproduction: the
/// busy expression with `max_iters = 1` and a cap of `initial_classes + 2`
/// truncates on the class budget *after* producing unions, and the pre-fix
/// loop only consulted `truncated` on the `unions == 0` path, so the run fell
/// through to the loop's default `IterationCeiling`.
#[test]
fn productive_but_class_capped_final_sweep_is_class_cap() {
    let (arena, root) = busy_expression();
    let mut eg = egraph_of(&arena, root);
    let cap = eg.num_classes() + 2;
    let stats = eg.saturate_budgeted(Limits {
        iterations: 1,
        minted: cap,
        applications: None,
    });
    assert!(
        stats.total_unions > 0,
        "repro needs a sweep that both truncated and committed unions: {stats:?}"
    );
    assert_eq!(stats.stop, SaturationStop::MintedCap, "{stats:?}");
}
