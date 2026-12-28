//! A derivative's axis names a coordinate. It is not a value of the program.
//!
//! The arena spells a derivative `Dwrt(e, Const(axis))`. Inserted as an
//! ordinary operand, that literal is the e-class of every expression equal to
//! `0.0` (or `1.0`), and extraction may hand back any member of the class.
//! `lower_dwrt` then cannot read the axis and refuses the whole program.

use pixelflow_ir::{
    Binder, Bound, ExprArena, ExprData, ExprId, Fold, LatticeShape, Monoid, OpKind,
};
use pixelflow_search::egraph::decision::SearchModel;
use pixelflow_search::runtime::interactions::encode;
use pixelflow_search::runtime::optimize_runtime_with_search;
use std::collections::BTreeMap;

const SHAPE: [u32; 2] = [64, 64];

/// `∂/∂x Σ_{i<5} sin(x·(i+1))`, added to a pixel-centre coordinate
/// `m = (x + 0.5)·(1/2)` and to `m · -0.0`, which the annihilator proves is
/// zero. The graph has no rule for the derivative of a fold, so the `Dwrt`
/// survives saturation and is extracted.
fn derivative_beside_a_zero() -> (ExprArena, ExprId) {
    let binder = Binder::from_var(4).expect("Var(4) is the first binder");
    let mut a = ExprArena::new();
    let x = a.push_var(0);
    let i = a.push_var(binder.var());
    let one = a.push_const(1.0);
    let step = a.push_binary(OpKind::Add, i, one);
    let phase = a.push_binary(OpKind::Mul, x, step);
    let wave = a.push_unary(OpKind::Sin, phase);
    let sum = a.push_reduce(
        Fold::new(Monoid::SUM, binder),
        Bound::Lit(0),
        Bound::Lit(5),
        wave,
    );
    let axis = a.push_const(0.0);
    let slope = a.push_binary(OpKind::Dwrt, sum, axis);

    let half = a.push_const(0.5);
    let two = a.push_const(2.0);
    let centre = a.push_binary(OpKind::Add, x, half);
    let scale = a.push_unary(OpKind::Recip, two);
    let m = a.push_binary(OpKind::Mul, centre, scale);
    let neg_zero = a.push_const(-0.0);
    let zero = a.push_binary(OpKind::Mul, m, neg_zero);
    let offset = a.push_binary(OpKind::Add, zero, m);
    let root = a.push_binary(OpKind::Add, slope, offset);
    (a, root)
}

/// Extraction prices are a model's to choose. Whatever it chooses, the
/// derivative it keeps must still be one `lower_dwrt` can read.
///
/// The one signed wire price here makes a zero-valued `MulAdd` cheaper than
/// the literal `0.0` it shares a class with. That is a legal model, and the
/// kernel it is asked to optimize is differentiable.
#[test]
fn a_derivative_keeps_its_axis_through_extraction() {
    let (arena, root) = derivative_beside_a_zero();
    let model = SearchModel::default().with_interactions(BTreeMap::from([(
        encode((OpKind::Recip, OpKind::MulAdd, 0)),
        -255,
    )]));
    let optimized =
        optimize_runtime_with_search(arena.term(root), LatticeShape::new(SHAPE), &model)
            .unwrap_or_else(|refused| {
                panic!("a differentiable kernel was refused after extraction: {refused:?}")
            });
    let (lowered, lowered_root) = &*optimized;
    assert!(
        lowered
            .term(*lowered_root)
            .node()
            .descendants()
            .all(|n| !matches!(*n.get(), ExprData::Op(OpKind::Dwrt))),
        "the optimized program still holds a derivative"
    );
}
