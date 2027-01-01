//! A kernel computes its values under register pressure.
//!
//! The values a kernel computes while more values are live than the machine
//! has registers, the pressure sized from the pool. Only the numbers are
//! asserted; no claim is made about the traffic or the frame.

use crate::codegen::emit::{CompileResult, CompiledKernel};
use crate::codegen::lattice::compile;
use crate::ir::{ExprArena, ExprId, LatticeShape, OpKind};

/// `build`'s kernel over the lattice coordinates `x` and `y`, compiled at one
/// point.
fn compiled(build: impl FnOnce(&mut ExprArena, ExprId, ExprId) -> ExprId) -> CompileResult {
    let mut a = ExprArena::new();
    let ux = a.declare_uniform(crate::ir::arena::UniformDecl {
        id: crate::ir::arena::UniformIdentity::mint(),
        default: None,
    });
    let uy = a.declare_uniform(crate::ir::arena::UniformDecl {
        id: crate::ir::arena::UniformIdentity::mint(),
        default: None,
    });
    let [x, y] = [a.push_uniform(ux), a.push_uniform(uy)];
    let root = build(&mut a, x, y);
    compile(&a, root, LatticeShape::new([16, 1])).expect("the kernel compiles")
}

/// The one sample of a kernel compiled at one lane-aligned row, with `(x, y)` bound as uniforms.
fn eval_point(kernel: &CompiledKernel, x: f32, y: f32) -> f32 {
    let mut out = [0.0f32; 16];
    let block = [x, y];
    let ctx: [*const f32; 1] = [block.as_ptr()];
    unsafe {
        kernel.call(ctx.as_ptr(), out.as_mut_ptr());
    }
    out[0]
}

/// `MulAdd` accumulates into its addend. When the addend is read again after
/// the `MulAdd`, the allocator copies it first, so the copy is what is
/// overwritten.
#[test]
fn an_operand_overwritten_in_place_survives_when_it_is_read_again() {
    let kernel = compiled(|a, x, y| {
        let fused = a.push_ternary(OpKind::MulAdd, x, y, x);
        a.push_binary(OpKind::Add, fused, x)
    });
    let (x, y) = (3.0f32, 5.0f32);
    assert_eq!(
        eval_point(&kernel.code, x, y).to_bits(),
        (x.mul_add(y, x) + x).to_bits()
    );
}

/// Constants past the vector file, summed twice over in one chain, each still
/// read at its value: the first pass's reads leave every constant wanted again,
/// so the allocator must give up registers and define constants again where
/// they are read. The count past the file is sized from the pool, so the
/// pressure is real on every tier; only the value is asserted.
#[test]
fn constants_past_the_file_are_read_at_their_values() {
    /// Constants that fit every tier's vector file with room to spare.
    const FEW: usize = 4;
    /// Constants past every tier's vector file (16 or 32 registers).
    const MANY: usize = 56;
    let check = |count: usize| -> CompileResult {
        let values: Vec<f32> = (0..count).map(|i| 1.0 + 0.25 * i as f32).collect();
        let kernel = compiled(|a, _, _| {
            let leaves: Vec<_> = values.iter().map(|&c| a.push_const(c)).collect();
            let once = leaves[1..]
                .iter()
                .fold(leaves[0], |acc, &c| a.push_binary(OpKind::Add, acc, c));
            leaves
                .iter()
                .fold(once, |acc, &c| a.push_binary(OpKind::Add, acc, c))
        });
        let want = 2.0 * values.iter().sum::<f32>();
        let got = eval_point(&kernel.code, 0.0, 0.0);
        assert!(
            (got - want).abs() <= want.abs() * 1e-5,
            "{count} constants: {got} against {want}"
        );
        kernel
    };
    let _ = check(FEW);
    let _ = check(MANY);
}
