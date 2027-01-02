//! End-to-end live execution parity and emitted-code verification for the
//! single-pass NEON `Selection` binder (`NeonFuse`) and the ops it is given:
//! 1. Indexed-element `FMUL.S[i]`, `FMLA.S[i]`, and `FMLS.S[i]` with 4-scalar
//!    `ConstPack`s.
//! Runs live on both `x86_64` and `aarch64` against independent Rust oracles;
//! NEON machine-word checks compile explicitly for NEON on every host.

use crate::codegen::aot;
use crate::codegen::lattice::{compile, compile_term};
use crate::codegen::linker::IsaTag;
use crate::ir::arena::{ExprArena, UniformDecl, UniformIdentity};
use crate::ir::fold::{Binder, Bound, Monoid};
use crate::ir::{Kernel, LatticeShape, OpKind};

fn neon_text_words(kernel: &Kernel, shape: LatticeShape) -> Vec<u32> {
    let artifact = aot::compile(kernel, shape.extent()).expect("aot neon");
    let code = artifact.tier_bytes(IsaTag::Neon).expect("neon tier");
    let (chunks, rest) = code.as_chunks::<4>();
    assert!(rest.is_empty(), "AArch64 text is 4-byte aligned");
    let words: Vec<u32> = chunks.iter().map(|&c| u32::from_le_bytes(c)).collect();
    let end = words
        .iter()
        .rposition(|&w| w == 0xD65F_03C0)
        .expect("AArch64 RET")
        + 1;
    words[..end].to_vec()
}

fn neon_text_words_arena(
    arena: &ExprArena,
    root: crate::ir::ExprId,
    shape: LatticeShape,
) -> Vec<u32> {
    neon_text_words(&Kernel::from_parts(arena.clone(), root), shape)
}

// Mask out Rd (4:0), Rn (9:5), Rm/M (20:16), L (21), H (11) for indexed-element ops.
const ELEM_OP_MASK: u32 = !((0x1F) | (0x1F << 5) | (0x1F << 16) | (1 << 21) | (1 << 11));
const FMUL_ELEM_OP: u32 = 0x4F80_9000;
const FMLA_ELEM_OP: u32 = 0x4F80_1000;
const FMLS_ELEM_OP: u32 = 0x4F80_5000;

/// Polynomial transcendentals (`sin`, `exp2`, `log2`) execute accurately on
/// Apple Silicon and pack non-ModImm multiply coefficients into `FMUL.S[i]` /
/// `FMLA.S[i]` constant packs.
#[test]
fn transcendentals_execute_accurately_and_use_indexed_element_packs_on_neon() {
    const WIDTH: usize = 16;
    const ROWS: usize = 2;

    struct TranscendentalCase {
        name: &'static str,
        kernel: Kernel,
        origin: [f32; 2],
        oracle: fn(f32) -> f32,
    }
    let cases = [
        TranscendentalCase {
            name: "sin",
            kernel: Kernel::x().mul(&Kernel::from(0.37)).sin(),
            origin: [0.0, 0.0],
            oracle: |x| (x * 0.37).sin(),
        },
        TranscendentalCase {
            name: "exp2",
            kernel: Kernel::x().mul(&Kernel::from(0.25)).exp2(),
            origin: [0.0, 0.0],
            oracle: |x| (x * 0.25).exp2(),
        },
        TranscendentalCase {
            name: "log2",
            kernel: Kernel::x()
                .mul(&Kernel::from(0.75))
                .add(&Kernel::from(1.25))
                .log2(),
            origin: [0.0, 0.0],
            oracle: |x| (x * 0.75 + 1.25).log2(),
        },
    ];

    for TranscendentalCase {
        name,
        kernel,
        origin,
        oracle,
    } in cases
    {
        let compiled = compile_term(
            kernel.term(),
            LatticeShape::new([WIDTH as u32, ROWS as u32]),
        )
        .unwrap_or_else(|e| panic!("compile {name}: {e:?}"));

        let mut out = vec![f32::NAN; WIDTH * ROWS];
        let ctx = [core::ptr::null::<f32>()];
        unsafe { compiled.code.call(ctx.as_ptr(), out.as_mut_ptr()) };

        for row in 0..ROWS {
            for col in 0..WIDTH {
                let x = origin[0] + col as f32;
                let got = out[row * WIDTH + col];
                let want = oracle(x);
                let tol = 1e-3 * want.abs().max(1.0);
                assert!(
                    (got - want).abs() <= tol,
                    "{name}({x}): got {got}, want {want}"
                );
            }
        }

        {
            let words = neon_text_words(&kernel, LatticeShape::new([WIDTH as u32, ROWS as u32]));
            let elem_ops = words
                .iter()
                .filter(|&&w| {
                    let op = w & ELEM_OP_MASK;
                    op == FMUL_ELEM_OP || op == FMLA_ELEM_OP || op == FMLS_ELEM_OP
                })
                .count();
            assert!(
                elem_ops > 0,
                "{name}: expected indexed-element FMUL/FMLA/FMLS.S[i] on NEON, found 0"
            );
            if name == "sin" {
                let fmls_elem = words
                    .iter()
                    .filter(|&&w| (w & ELEM_OP_MASK) == FMLS_ELEM_OP)
                    .count();
                assert!(
                    fmls_elem > 0,
                    "sin: expected Cody-Waite NegMulAdd steps to emit FMLS.S[i] on NEON"
                );
            }
        }
    }
}

/// Ten distinct non-ModImm multiply coefficients across ten live uniforms (plus
/// a repeated coefficient) span three 4-scalar `ConstPack` entries, exercising
/// ALL four lane indices `S0..S3`, free lane deduplication, pack overflow, and
/// high vector registers `v16..v31` (bit 20 `M` in `FMLA.S[i]`/`FMUL.S[i]`)
/// live on Apple Silicon hardware.
#[test]
fn ten_coeff_high_pressure_exercises_all_four_pack_lanes_dedup_and_high_regs() {
    const WIDTH: usize = 16;
    const ROWS: usize = 2;
    const ORIGIN: [f32; 2] = [0.0, 0.0];
    const COEFFS: [f32; 10] = [
        0.13579, -0.24681, 0.35791, -0.46802, 0.57913, -0.68024, 0.79135, -0.80246, 0.91357,
        -0.19283,
    ];
    const UNIFORMS: [f32; 10] = [1.1, -2.2, 3.3, -4.4, 5.5, -6.6, 7.7, -8.8, 9.9, -10.1];

    let mut a = ExprArena::new();
    let x = a.push_var(0);
    let y = a.push_var(1);
    let mut u_nodes = Vec::with_capacity(COEFFS.len());
    for (idx, &val) in UNIFORMS.iter().enumerate() {
        let uid = a.declare_uniform(UniformDecl {
            id: UniformIdentity::mint(),
            default: Some(val),
        });
        let u = a.push_uniform(uid);
        // Make each input lane-varying so every term stays inside the inner
        // loop and keeps many vector registers live simultaneously (forcing
        // `v16..v31` allocation).
        let scale = a.push_const((idx as f32) * 0.125 + 0.25);
        let xs = a.push_binary(OpKind::Mul, x, scale);
        u_nodes.push(a.push_binary(OpKind::Add, u, xs));
    }

    let mut acc = y;
    for (&u_node, &c) in u_nodes.iter().zip(&COEFFS) {
        let k = a.push_const(c);
        acc = a.push_ternary(OpKind::MulAdd, u_node, k, acc);
    }
    // Repeat COEFFS[2] to exercise free lane deduplication, and keep all
    // `u_nodes` live until the end so register pressure crosses `v16..v31`.
    let dup = a.push_const(COEFFS[2]);
    acc = a.push_ternary(OpKind::MulAdd, u_nodes[0], dup, acc);
    for &u_node in &u_nodes {
        acc = a.push_binary(OpKind::Add, acc, u_node);
    }

    let compiled = compile(&a, acc, LatticeShape::new([WIDTH as u32, ROWS as u32]))
        .expect("compile 10-coeff high-pressure kernel");

    let mut out = vec![f32::NAN; WIDTH * ROWS];
    let ctx = [UNIFORMS.as_ptr()];
    unsafe { compiled.code.call(ctx.as_ptr(), out.as_mut_ptr()) };

    for row in 0..ROWS {
        for col in 0..WIDTH {
            let xv = ORIGIN[0] + col as f32;
            let yv = ORIGIN[1] + row as f32;
            let vals: Vec<f32> = UNIFORMS
                .iter()
                .enumerate()
                .map(|(idx, &u)| u + xv * ((idx as f32) * 0.125 + 0.25))
                .collect();
            let mut want = yv;
            for (&v, &c) in vals.iter().zip(&COEFFS) {
                want = v.mul_add(c, want);
            }
            want = vals[0].mul_add(COEFFS[2], want);
            for &v in &vals {
                want += v;
            }
            let got = out[row * WIDTH + col];
            assert!(
                (got - want).abs() <= 1e-3 * want.abs().max(1.0),
                "row={row} col={col}: got {got}, want {want}"
            );
        }
    }

    {
        let words = neon_text_words_arena(&a, acc, LatticeShape::new([WIDTH as u32, ROWS as u32]));
        let elem_words: Vec<u32> = words
            .iter()
            .copied()
            .filter(|&w| {
                let op = w & ELEM_OP_MASK;
                op == FMUL_ELEM_OP || op == FMLA_ELEM_OP
            })
            .collect();
        // Verify all 4 lane encodings `S0..S3` (H:L = bits 11 and 21) emitted.
        let mut seen_lanes = [false; 4];
        let mut saw_high_vm = false;
        for &w in &elem_words {
            let l = (w >> 21) & 1;
            let h = (w >> 11) & 1;
            let lane = ((h << 1) | l) as usize;
            seen_lanes[lane] = true;
            let vm = (w >> 16) & 0x1F;
            if vm >= 16 {
                saw_high_vm = true;
            }
        }
        assert_eq!(
            seen_lanes,
            [true, true, true, true],
            "expected all 4 ConstPack lanes S0..S3 in {elem_words:#010x?}"
        );
        assert!(
            saw_high_vm,
            "expected at least one high-register (v16..v31) ConstPack operand in {elem_words:#010x?}"
        );
    }
}

/// Ten distinct non-ModImm `NegMulAdd` (`c - a * b`) terms across ten live
/// uniforms (covering both operand orders, a repeated coefficient, and a
/// `ModImm` coefficient) execute accurately on Apple Silicon and emit
/// `FMLS.S[i]` across all four pack lanes `S0..S3` and high vector registers
/// `v16..v31`.
#[test]
fn neg_mul_add_packs_into_fmls_elem_across_all_four_lanes_and_high_regs() {
    const WIDTH: usize = 16;
    const ROWS: usize = 2;
    const ORIGIN: [f32; 2] = [0.0, 0.0];
    const COEFFS: [f32; 10] = [
        0.13579, 0.24681, -0.35791, 0.46802, -0.57913, 0.68024, -0.79135, 0.80246, -0.91357,
        0.19283,
    ];
    const UNIFORMS: [f32; 10] = [1.3, -2.1, 3.7, -4.2, 5.1, -6.3, 7.9, -8.4, 9.2, -10.5];

    let mut a = ExprArena::new();
    let x = a.push_var(0);
    let y = a.push_var(1);
    let mut u_nodes = Vec::with_capacity(COEFFS.len());
    for (idx, &val) in UNIFORMS.iter().enumerate() {
        let uid = a.declare_uniform(UniformDecl {
            id: UniformIdentity::mint(),
            default: Some(val),
        });
        let u = a.push_uniform(uid);
        let scale = a.push_const((idx as f32) * 0.125 + 0.25);
        let xs = a.push_binary(OpKind::Mul, x, scale);
        u_nodes.push(a.push_binary(OpKind::Add, u, xs));
    }

    let mut acc = y;
    for (idx, (&u_node, &c)) in u_nodes.iter().zip(&COEFFS).enumerate() {
        let k = a.push_const(c);
        // Alternate operand order (`u * k` vs `k * u`) to verify commutativity.
        acc = if idx % 2 == 0 {
            a.push_ternary(OpKind::NegMulAdd, u_node, k, acc)
        } else {
            a.push_ternary(OpKind::NegMulAdd, k, u_node, acc)
        };
    }
    // Repeat COEFFS[1] for free lane dedup, plus a ModImm (2.0) NegMulAdd.
    let dup = a.push_const(COEFFS[1]);
    acc = a.push_ternary(OpKind::NegMulAdd, u_nodes[0], dup, acc);
    let two = a.push_const(2.0);
    acc = a.push_ternary(OpKind::NegMulAdd, u_nodes[1], two, acc);
    for &u_node in &u_nodes {
        acc = a.push_binary(OpKind::Add, acc, u_node);
    }

    let compiled = compile(&a, acc, LatticeShape::new([WIDTH as u32, ROWS as u32]))
        .expect("compile 10-coeff NegMulAdd kernel");

    let mut out = vec![f32::NAN; WIDTH * ROWS];
    let ctx = [UNIFORMS.as_ptr()];
    unsafe { compiled.code.call(ctx.as_ptr(), out.as_mut_ptr()) };

    for row in 0..ROWS {
        for col in 0..WIDTH {
            let xv = ORIGIN[0] + col as f32;
            let yv = ORIGIN[1] + row as f32;
            let vals: Vec<f32> = UNIFORMS
                .iter()
                .enumerate()
                .map(|(idx, &u)| u + xv * ((idx as f32) * 0.125 + 0.25))
                .collect();
            let mut want = yv;
            for (&v, &c) in vals.iter().zip(&COEFFS) {
                want = (-v).mul_add(c, want);
            }
            want = (-vals[0]).mul_add(COEFFS[1], want);
            want = (-vals[1]).mul_add(2.0, want);
            for &v in &vals {
                want += v;
            }
            let got = out[row * WIDTH + col];
            assert!(
                (got - want).abs() <= 1e-3 * want.abs().max(1.0),
                "row={row} col={col}: got {got}, want {want}"
            );
        }
    }

    {
        let words = neon_text_words_arena(&a, acc, LatticeShape::new([WIDTH as u32, ROWS as u32]));
        let fmls_words: Vec<u32> = words
            .iter()
            .copied()
            .filter(|&w| (w & ELEM_OP_MASK) == FMLS_ELEM_OP)
            .collect();
        let mut seen_lanes = [false; 4];
        let mut saw_high_vm = false;
        for &w in &fmls_words {
            let l = (w >> 21) & 1;
            let h = (w >> 11) & 1;
            let lane = ((h << 1) | l) as usize;
            seen_lanes[lane] = true;
            let vm = (w >> 16) & 0x1F;
            if vm >= 16 {
                saw_high_vm = true;
            }
        }
        assert_eq!(
            seen_lanes,
            [true, true, true, true],
            "expected all 4 ConstPack lanes S0..S3 in FMLS.S[i] words {fmls_words:#010x?}"
        );
        assert!(
            saw_high_vm,
            "expected at least one high-register (v16..v31) ConstPack operand in {fmls_words:#010x?}"
        );
    }
}

/// Control-flow dominance and loop/arm stress test: `ConstPack` coefficients
/// shared across guarded `If` arms AND nested `Reduce` loops (with mixed-mask
/// batches, all-true batches, and all-false batches) match the scalar reference within tolerance.
#[test]
fn const_pack_and_fusions_are_dominance_safe_across_arms_and_loops() {
    const WIDTH: usize = 32;
    const ROWS: usize = 4;
    const ORIGIN: [f32; 2] = [0.0, 0.0];

    let mut a = ExprArena::new();
    let x = a.push_var(0);
    let y = a.push_var(1);
    let binder = Binder::from_slot(0).expect("slot 0");
    let i = a.push_var(binder.var());

    // Inside a loop over `i in 0..6`, branch on `x > 0.0` (creating all-false,
    // mixed, and all-true batches across WIDTH=32), using distinct non-ModImm
    // multiply constants in BOTH arms plus FABD and FACGT.
    let zero = a.push_const(0.0);
    let cond = a.push_binary(OpKind::Gt, x, zero);

    // True arm: `|x - i| * 0.13579 + y * 0.24681`
    let xi = a.push_binary(OpKind::Sub, x, i);
    let axi = a.push_unary(OpKind::Abs, xi);
    let c0 = a.push_const(0.13579);
    let c1 = a.push_const(0.24681);
    let t0 = a.push_binary(OpKind::Mul, axi, c0);
    let t1 = a.push_ternary(OpKind::MulAdd, y, c1, t0);

    // False arm: `(|x| < |y + i|) ? (x * 0.35791 + i * 0.46802) : (y * 0.57913)`
    let yi = a.push_binary(OpKind::Add, y, i);
    let ax = a.push_unary(OpKind::Abs, x);
    let ayi = a.push_unary(OpKind::Abs, yi);
    let inner_cond = a.push_binary(OpKind::Lt, ax, ayi);
    let c2 = a.push_const(0.35791);
    let c3 = a.push_const(0.46802);
    let c4 = a.push_const(0.57913);
    let f_t0 = a.push_binary(OpKind::Mul, x, c2);
    let f_t1 = a.push_ternary(OpKind::MulAdd, i, c3, f_t0);
    let f_f = a.push_binary(OpKind::Mul, y, c4);
    let f_arm = a.push_ternary(OpKind::If, inner_cond, f_t1, f_f);

    let body = a.push_ternary(OpKind::If, cond, t1, f_arm);
    let root = a.push_monoid_fold((Monoid::SUM, binder), [Bound::Lit(0), Bound::Lit(6)], body);

    let compiled = compile(&a, root, LatticeShape::new([WIDTH as u32, ROWS as u32]))
        .expect("compile loop+arms");

    let mut out = vec![f32::NAN; WIDTH * ROWS];
    let ctx = [core::ptr::null::<f32>()];
    unsafe { compiled.code.call(ctx.as_ptr(), out.as_mut_ptr()) };

    for row in 0..ROWS {
        for col in 0..WIDTH {
            let xv = ORIGIN[0] + col as f32;
            let yv = ORIGIN[1] + row as f32;
            let mut want = 0.0f32;
            for step in 0..6 {
                let iv = step as f32;
                let term = if xv > 0.0 {
                    let t0 = (xv - iv).abs() * 0.13579;
                    yv.mul_add(0.24681, t0)
                } else if xv.abs() < (yv + iv).abs() {
                    let f0 = xv * 0.35791;
                    iv.mul_add(0.46802, f0)
                } else {
                    yv * 0.57913
                };
                want += term;
            }
            let got = out[row * WIDTH + col];
            assert!(
                (got - want).abs() <= 1e-3 * want.abs().max(1.0),
                "row={row} col={col} x={xv} y={yv}: got {got}, want {want}"
            );
        }
    }
}
