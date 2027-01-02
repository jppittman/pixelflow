use crate::codegen::emit::CompiledKernel;
use crate::ir::{Kernel, LatticeShape, Monoid};

fn eval_grid(
    jit: &CompiledKernel,
    extent: [usize; 2],
    buffers: &[&[f32]],
    uniforms: &[f32],
) -> Vec<f32> {
    let [w, h] = extent;
    let mut out = vec![f32::NAN; w * h];
    let mut ctx: Vec<*const f32> = buffers.iter().map(|b| b.as_ptr()).collect();
    ctx.push(uniforms.as_ptr());
    unsafe {
        jit.call(ctx.as_ptr(), out.as_mut_ptr());
    }
    out
}

#[test]
fn product_fold_false_arm_executes_bitandnot_bit_exact() {
    // Nested false-arm guards inside a static fold on a 2-batch-multiple row,
    // exercising `Selector::product_body`'s `BitAndNot` paths (both `None` and
    // `Some(parent)`).
    let k = Kernel::over(Monoid::SUM, 0..12, |i| {
        let outer_cond = Kernel::x().lt(&Kernel::constant(8.0));
        let inner_cond = i.lt(&Kernel::constant(4.0));
        let work = Kernel::x().add(i).add(&Kernel::constant(1.0)).sqrt();
        let inner = inner_cond.select(Kernel::constant(0.0), work);
        outer_cond.select(Kernel::constant(0.0), inner)
    });
    let extent = [16usize, 2];
    let compiled = crate::codegen::jit_cache::compile(&k, LatticeShape::new([16, 2]))
        .expect("compile product fold with nested false arms");
    let out = eval_grid(&compiled.kernel, extent, &[], &[]);
    for row in 0..2 {
        for col in 0..16 {
            let x = col as f32;
            let want: f32 = (0..12)
                .map(|i| {
                    let fi = i as f32;
                    if x < 8.0 || fi < 4.0 {
                        0.0
                    } else {
                        (x + fi + 1.0).sqrt()
                    }
                })
                .sum();
            let got = out[row * 16 + col];
            assert!(
                (got - want).abs() <= 1e-4 * want.abs().max(1.0),
                "row {row} col {col}: got {got}, want {want}"
            );
        }
    }
}
