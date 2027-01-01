//! Optimization is part of compilation, so refusing it is observable as a
//! compile error rather than as a different, unoptimized program.

use crate::codegen::CompileError;
use crate::codegen::jit_cache;
use crate::ir::{ExprArena, Kernel, KernelStore, LatticeShape, OpKind};
use crate::search::egraph::Declined;
use crate::search::runtime::OptimizationError;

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
