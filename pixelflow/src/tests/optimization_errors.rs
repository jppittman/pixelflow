//! Optimization is part of compilation, so refusing it is observable as a
//! compile error rather than as a different, unoptimized program.

use crate::codegen::CompileError;
use crate::codegen::jit_cache;
use crate::ir::optimize::{Optimize, Rewritten};
use crate::ir::{ExprArena, Kernel, KernelStore, LatticeShape, OpKind};
use crate::search::Saturate;
use crate::search::egraph::decision::{SearchModel, size};
use crate::search::egraph::native::{Budget, Optimizer};
use crate::search::egraph::{CostModel, Declined, Vocabulary};
use crate::search::runtime::{OptimizationError, optimize_runtime_with_search};
use crate::search::saturate_pass::Domain;

#[test]
fn an_optimizer_admission_failure_is_a_compile_error() {
    let mut arena = ExprArena::new();
    let root = arena.push_param(7);
    let kernel = Kernel::from_parts(arena, root);

    let error = jit_cache::compile(&kernel, LatticeShape::POINT)
        .err()
        .expect("an unbound parameter is not an optimizable program");

    assert_eq!(
        error,
        CompileError::Optimization(OptimizationError::Admission {
            unit: None,
            reason: Declined::Param(7),
        })
    );
}

#[test]
fn a_refused_unit_is_named_by_the_compile_error() {
    let mut body = ExprArena::new();
    let value = body.push_const(3.0);
    let body_root = body.push_nary(OpKind::Tuple, &[value]);
    let referent = KernelStore::intern(&Kernel::from_parts(body, body_root));
    let key = referent.key();

    let mut arena = ExprArena::new();
    let unit = arena.push_ref(referent);
    let x = arena.push_var(0);
    let root = arena.push_binary(OpKind::Add, unit, x);
    let kernel = Kernel::from_parts(arena, root);

    let error = jit_cache::compile(&kernel, LatticeShape::POINT)
        .err()
        .expect("the unit's unbound parameter must be reported");

    assert_eq!(
        error,
        CompileError::Optimization(OptimizationError::Admission {
            unit: Some(key),
            reason: Declined::Op(OpKind::Tuple),
        })
    );
}

fn tight_cap_model(cap: u32) -> SearchModel {
    let mut model = SearchModel::default();
    let floor = size::Weights {
        fixed: cap,
        classes: 0,
    };
    for tier in [
        &mut model.exploration.blitz,
        &mut model.exploration.rapid,
        &mut model.exploration.classical,
    ] {
        tier.floor = floor;
        tier.growth = size::Weights::ZERO;
    }
    model
}

/// `(x + y) * (x - y) + x`: inserts to 6 distinct e-classes (`x`, `y`,
/// `x + y`, `x - y`, `(x + y) * (x - y)`, and the sum).
fn six_class_arena() -> (ExprArena, crate::ir::ExprId) {
    let mut arena = ExprArena::new();
    let x = arena.push_var(0);
    let y = arena.push_var(1);
    let sum = arena.push_binary(OpKind::Add, x, y);
    let diff = arena.push_binary(OpKind::Sub, x, y);
    let prod = arena.push_binary(OpKind::Mul, sum, diff);
    let root = arena.push_binary(OpKind::Add, prod, x);
    (arena, root)
}

#[test]
fn an_over_cap_term_is_declined_by_saturate_instead_of_silently_skipping_rewrites() {
    let (arena, root) = six_class_arena();
    let cap = 4;
    let domain = Domain {
        vocab: Vocabulary::Templates,
        shape: LatticeShape::POINT,
    };

    let mut over_cap = Saturate::using(
        Optimizer::production().budget(Budget::Explicit {
            iterations: 20,
            minted: cap,
            applications: None,
        }),
        domain,
        CostModel::latency_prior(),
    );
    assert_eq!(
        over_cap.explore(arena.term(root)).err(),
        Some(Declined::OverCap { classes: 6, cap })
    );
    assert!(matches!(
        over_cap.optimize(&arena, root),
        Rewritten::Declined
    ));

    // Exact boundary (`classes == cap`) is still admitted.
    let mut at_cap = Saturate::using(
        Optimizer::production().budget(Budget::Explicit {
            iterations: 20,
            minted: 6,
            applications: None,
        }),
        domain,
        CostModel::latency_prior(),
    );
    assert!(at_cap.explore(arena.term(root)).is_ok());
}

#[test]
fn an_over_cap_runtime_term_or_unit_fails_with_admission_over_cap() {
    let model = tight_cap_model(4);
    let (arena, root) = six_class_arena();

    let outer_err = optimize_runtime_with_search(arena.term(root), LatticeShape::POINT, &model)
        .err()
        .expect("a term over the class cap must not silently skip rewrites");
    assert_eq!(
        outer_err,
        OptimizationError::Admission {
            unit: None,
            reason: Declined::OverCap { classes: 6, cap: 4 },
        }
    );

    let referent = KernelStore::intern(&Kernel::from_parts(arena, root));
    let key = referent.key();
    let mut alias = ExprArena::new();
    let alias_root = alias.push_ref(referent);

    let unit_err =
        optimize_runtime_with_search(alias.term(alias_root), LatticeShape::POINT, &model)
            .err()
            .expect("a named unit over the class cap must report its unit identity");
    assert_eq!(
        unit_err,
        OptimizationError::Admission {
            unit: Some(key),
            reason: Declined::OverCap { classes: 6, cap: 4 },
        }
    );
}
