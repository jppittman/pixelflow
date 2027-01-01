//! A fold's result that the kernel reads again long after the loop, with a wall
//! of values live in between, is the number it computes.

use crate::codegen::emit::CompileResult;
use crate::codegen::lattice::compile;
use crate::ir::fold::{Binder, Bound, Monoid};
use crate::ir::{ExprArena, ExprId, LatticeShape, OpKind};

/// The one sample of a kernel compiled at one point, with `(x, y)` bound as uniforms.
fn eval_point(result: &CompileResult, x: f32, y: f32) -> f32 {
    let mut out = [0.0f32; 16];
    let block = [x, y];
    let ctx: [*const f32; 1] = [block.as_ptr()];
    unsafe {
        result.code.call(ctx.as_ptr(), out.as_mut_ptr());
    }
    out[0]
}

/// A fold's result that is read again long after the loop is given up for a
/// wall of values in between, and still read at its value.
///
/// `s = Σ_{i<T} (x + i)` starts a chain of `WALL` terms, all live at once
/// because they are summed in both orders, and `s` is added to the total.
#[test]
fn a_fold_result_given_up_after_its_loop_is_read_at_its_value() {
    /// More values live at once than any tier's vector file holds.
    const WALL: u64 = 48;
    const TRIPS: u64 = 7;

    let mut a = ExprArena::new();
    let ux = a.declare_uniform(crate::ir::arena::UniformDecl {
        id: crate::ir::arena::UniformIdentity::mint(),
        default: None,
    });
    let uy = a.declare_uniform(crate::ir::arena::UniformDecl {
        id: crate::ir::arena::UniformIdentity::mint(),
        default: None,
    });
    let (x, y) = (a.push_uniform(ux), a.push_uniform(uy));
    let binder = Binder::from_slot(0).expect("slot 0 exists");
    let i = a.push_var(binder.var());
    let along = a.push_binary(OpKind::Add, x, i);
    let sum = a.push_monoid_fold(
        (Monoid::SUM, binder),
        [Bound::Lit(0), Bound::Lit(TRIPS)],
        along,
    );

    let mut term = sum;
    let mut terms = Vec::new();
    for _ in 0..WALL {
        term = a.push_ternary(OpKind::MulAdd, term, x, y);
        terms.push(term);
    }
    let total = |a: &mut ExprArena, terms: &[ExprId]| {
        terms[1..]
            .iter()
            .fold(terms[0], |acc, &t| a.push_binary(OpKind::Add, acc, t))
    };
    let up = total(&mut a, &terms);
    terms.reverse();
    let down = total(&mut a, &terms);
    let wall = a.push_binary(OpKind::Add, up, down);
    let root = a.push_binary(OpKind::Add, wall, sum);
    let result = compile(&a, root, LatticeShape::new([16, 1])).expect("the kernel compiles");

    let (px, py) = (0.25f32, 0.5f32);
    let fold: f32 = (0..TRIPS).fold(0.0, |acc, i| acc + (px + i as f32));
    let mut term = fold;
    let mut values = Vec::new();
    for _ in 0..WALL {
        term = term.mul_add(px, py);
        values.push(term);
    }
    let total = |values: &[f32]| values[1..].iter().fold(values[0], |acc, &t| acc + t);
    let up = total(&values);
    values.reverse();
    let want = up + total(&values) + fold;
    let got = eval_point(&result, px, py);
    assert!(
        (got - want).abs() <= want.abs() * 1e-5,
        "{got} against {want}"
    );
}
