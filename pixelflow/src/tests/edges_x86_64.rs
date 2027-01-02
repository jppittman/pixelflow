//! The x86-64 column of AGENTS.md "Floating point at the edges", run on the
//! hardware.
//!
//! That table states what each op does on each target because the instructions
//! do. The x86 column is the documented answer for this target, so it is
//! pinned here against the code the x86 emitters produce. The aarch64 column is
//! not written: this host cannot run it.
//!
//! The kernels are compiled through [`FrameImages::profile_extracted`], the emitter with no
//! optimizer in front of it. The e-graph may commute `Min`/`Max` (AGENTS.md,
//! "within a target, the optimizer may still produce a different answer"), so
//! the instruction's own answer is only observable on the unoptimized route.
//! Every case runs on whichever x86 tier the build selects; `PIXELFLOW_ISA`
//! picks the tier, and both tiers document the same row.

use crate::codegen::emit::CompiledKernel;
use crate::codegen::jit_cache::FrameImages;
use crate::ir::{Kernel, LatticeShape};

const NAN: f32 = f32::NAN;

/// The emitter's code for `k`, parameterized by `(ux, uy)` uniforms at one point.
fn compiled(k: &Kernel) -> (CompiledKernel, [crate::ir::Uniform; 2]) {
    let ux = crate::ir::Uniform::new(0.0);
    let uy = crate::ir::Uniform::new(0.0);
    let shifted = k
        .at(Kernel::x().add(&ux.kernel()), Kernel::y().add(&uy.kernel()))
        .linked();
    let code = FrameImages::new(None)
        .profile_extracted(shifted.term(), LatticeShape::POINT)
        .expect("the kernel compiles")
        .code;
    (code, [ux, uy])
}

/// The kernel's value at `(x, y)`, passed via the uniform block.
fn eval(compiled: &(CompiledKernel, [crate::ir::Uniform; 2]), x: f32, y: f32) -> f32 {
    let (code, _) = compiled;
    let mut out = [0.0f32; 1];
    let uniforms = [x, y];
    // SAFETY: these kernels declare no buffer and up to two uniforms (`ux`, `uy`)
    // in declaration order, and `out` holds the one sample a single-point lattice writes.
    let ctx: [*const f32; 1] = [uniforms.as_ptr()];
    unsafe {
        code.call(ctx.as_ptr(), out.as_mut_ptr());
    }
    out[0]
}

/// `Gt` and `Ge` are the unordered predicates: a NaN operand makes the lane
/// true. The lane is a mask, so true is all-ones (`0xFFFF_FFFF`, a NaN as an
/// f32) and false is all-zero.
#[test]
fn gt_and_ge_with_a_nan_operand_are_true_all_ones_masks() {
    const ALL_ONES: u32 = 0xFFFF_FFFF;
    for (name, k) in [
        ("gt", Kernel::x().gt(&Kernel::y())),
        ("ge", Kernel::x().ge(&Kernel::y())),
    ] {
        let code = compiled(&k);
        for (x, y) in [(NAN, 1.0), (1.0, NAN), (NAN, NAN)] {
            assert_eq!(
                eval(&code, x, y).to_bits(),
                ALL_ONES,
                "{name}({x}, {y}): a NaN operand must be an all-ones true mask"
            );
        }
        assert_eq!(
            eval(&code, 2.0, 1.0).to_bits(),
            ALL_ONES,
            "{name}(2.0, 1.0) is true, an all-ones mask"
        );
        assert_eq!(
            eval(&code, 1.0, 2.0).to_bits(),
            0,
            "{name}(1.0, 2.0) is false, an all-zero mask"
        );
    }
}

/// An out-of-range or NaN float-to-int conversion yields the x86 "integer
/// indefinite" pattern, `i32::MIN`, not a saturated value. The result is an
/// integer bit pattern, so it is read as `i32`.
#[test]
fn trunc_to_int_of_nan_or_2_pow_31_is_i32_min() {
    let code = compiled(&Kernel::x().trunc_to_int().into_kernel());
    assert_eq!(
        eval(&code, NAN, 0.0).to_bits() as i32,
        i32::MIN,
        "cvttps2dq of NaN is the integer indefinite, i32::MIN"
    );
    assert_eq!(
        eval(&code, 2_147_483_648.0, 0.0).to_bits() as i32,
        i32::MIN,
        "cvttps2dq of 2^31 is out of range, so the integer indefinite, i32::MIN"
    );
}
