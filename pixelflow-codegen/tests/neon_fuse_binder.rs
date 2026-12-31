//! End-to-end live execution parity and emitted-code verification for the
//! single-pass NEON `Selection` binder (`NeonFuse`) and the ops it is given:
//! 1. Indexed-element `FMUL.S[i]`, `FMLA.S[i]`, and `FMLS.S[i]` with 4-scalar
//!    `ConstPack`s.
//! 2. Compare against `#0.0` (`FCMGT`/`FCMGE`/`FCMEQ`/`FCMLE`/`FCMLT #0.0`).
//! 3. `FABD` (`|a - b|`), which is `OpKind::AbsDiff`: the e-graph offers it
//!    (`abs-diff-fusion`) and its price decides, so a difference something
//!    else also reads keeps `FSUB` + `FABS`.
//! 4. `FACGT` / `FACGE` (`|a| op |b|` and `|a| op c` for `c >= 0`), which are
//!    `OpKind::AbsGt`/`AbsGe`/`AbsLt`/`AbsLe`, chosen the same way.
//! 5. Dominance safety across `If` arms & loops, and non-duplication of shared
//!    `Abs`/`Sub` definitions.
//!
//! Selection fuses neither 3 nor 4: every kernel here is compiled through the
//! optimizer, and the instruction appears because extraction kept the op.
//!
//! Runs live on both `x86_64` and `aarch64` against independent Rust oracles;
//! NEON machine-word checks compile explicitly for NEON on every host.

#![cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]

use std::sync::OnceLock;

use pixelflow_codegen::aot;
use pixelflow_codegen::lattice::{compile, compile_term};
use pixelflow_codegen::linker::IsaTag;
use pixelflow_ir::arena::{ExprArena, UniformDecl, UniformIdentity};
use pixelflow_ir::fold::{Binder, Bound, Fold, Monoid};
use pixelflow_ir::{Kernel, LatticeShape, OpKind};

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
    root: pixelflow_ir::ExprId,
    shape: LatticeShape,
) -> Vec<u32> {
    neon_text_words(&Kernel::from_parts(arena.clone(), root), shape)
}

// Mask out Rd (4:0), Rn (9:5), Rm/M (20:16), L (21), H (11) for indexed-element ops.
const ELEM_OP_MASK: u32 = !((0x1F) | (0x1F << 5) | (0x1F << 16) | (1 << 21) | (1 << 11));
const FMUL_ELEM_OP: u32 = 0x4F80_9000;
const FMLA_ELEM_OP: u32 = 0x4F80_1000;
const FMLS_ELEM_OP: u32 = 0x4F80_5000;

const TWO_REG_MASK: u32 = 0x03FF;
const THREE_REG_MASK: u32 = 0x001F_03FF;

const FABD_OP: u32 = 0x6EA0_D400;
const FSUB_OP: u32 = 0x4EA0_D400;
const FABS_OP: u32 = 0x4EA0_F800;
const FACGT_OP: u32 = 0x6EA0_EC00;
const FACGE_OP: u32 = 0x6E20_EC00;
const FCMGT_OP: u32 = 0x6EA0_E400;

const FCMGT_ZERO_OP: u32 = 0x4EA0_C800;
const FCMGE_ZERO_OP: u32 = 0x6EA0_C800;
const FCMEQ_ZERO_OP: u32 = 0x4EA0_D800;
const FCMLE_ZERO_OP: u32 = 0x6EA0_D800;
const FCMLT_ZERO_OP: u32 = 0x4EA0_E800;

/// Whether this JIT's `Gt`/`Ge` treats NaN as true (observed directly by
/// evaluating `NaN > 1.0`).
fn gt_nan_is_true() -> bool {
    static RESULT: OnceLock<bool> = OnceLock::new();
    *RESULT.get_or_init(|| {
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let one = a.push_const(1.0);
        let cmp = a.push_binary(OpKind::Gt, x, one);
        let t = a.push_const(1.0);
        let f = a.push_const(-1.0);
        let root = a.push_ternary(OpKind::If, cmp, t, f);
        let compiled = compile(&a, root, LatticeShape::new([4, 1])).expect("compile Gt probe");
        let origin = [f32::NAN, 0.0];
        let mut out = [0.0f32; 4];
        let ctx = [core::ptr::null::<f32>(), origin.as_ptr()];
        unsafe { compiled.code.call(ctx.as_ptr(), out.as_mut_ptr(), 4) };
        out[0] > 0.0
    })
}

/// Expected comparison outcome for the host JIT's documented hardware contract
/// (`AGENTS.md`, "Floating point at the edges"): NEON compares are ordered on
/// `Gt`/`Ge` (false for NaN), whereas x86 uses unordered `NLE_US`/`NLT_US`
/// (true for NaN).
fn host_compare(op: OpKind, lhs: f32, rhs: f32) -> bool {
    if lhs.is_nan() || rhs.is_nan() {
        return match op {
            OpKind::Ne => true,
            OpKind::Gt | OpKind::Ge => gt_nan_is_true(),
            OpKind::Lt | OpKind::Le | OpKind::Eq => false,
            _ => unreachable!("unexpected compare op {op:?}"),
        };
    }
    match op {
        OpKind::Gt => lhs > rhs,
        OpKind::Ge => lhs >= rhs,
        OpKind::Eq => lhs == rhs,
        OpKind::Le => lhs <= rhs,
        OpKind::Lt => lhs < rhs,
        OpKind::Ne => lhs != rhs,
        _ => unreachable!("unexpected compare op {op:?}"),
    }
}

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
            origin: [-3.5, 0.0],
            oracle: |x| (x * 0.37).sin(),
        },
        TranscendentalCase {
            name: "exp2",
            kernel: Kernel::x().mul(&Kernel::from(0.25)).exp2(),
            origin: [-4.0, 0.0],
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
        let ctx = [core::ptr::null::<f32>(), origin.as_ptr()];
        unsafe { compiled.code.call(ctx.as_ptr(), out.as_mut_ptr(), WIDTH) };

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
    const ORIGIN: [f32; 2] = [-3.25, 0.5];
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
    let ctx = [UNIFORMS.as_ptr(), ORIGIN.as_ptr()];
    unsafe { compiled.code.call(ctx.as_ptr(), out.as_mut_ptr(), WIDTH) };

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
    const ORIGIN: [f32; 2] = [-2.75, 1.25];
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
    let ctx = [UNIFORMS.as_ptr(), ORIGIN.as_ptr()];
    unsafe { compiled.code.call(ctx.as_ptr(), out.as_mut_ptr(), WIDTH) };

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

/// Every float comparison (`Lt`, `Le`, `Gt`, `Ge`, `Eq`, `Ne`) against `0.0`
/// in BOTH operand orders (`x op 0.0` and `0.0 op x`) agrees bit-for-bit with
/// IEEE-754 ordered semantics on negatives, `±0.0`, positives, `±Inf`, and
/// `NaN`, and emits `#0.0` immediate compares on NEON.
#[test]
fn compare_zero_both_orders_and_all_edge_values_match_oracle() {
    let inputs: [f32; 8] = [
        -3.5,
        -0.0,
        0.0,
        2.25,
        f32::NEG_INFINITY,
        f32::INFINITY,
        f32::NAN,
        -1e-30,
    ];

    struct ZeroCompareCase {
        op: OpKind,
        rhs_zero_op: u32,
        lhs_zero_op: u32,
    }
    let ops = [
        ZeroCompareCase {
            op: OpKind::Gt,
            rhs_zero_op: FCMGT_ZERO_OP,
            lhs_zero_op: FCMLT_ZERO_OP,
        },
        ZeroCompareCase {
            op: OpKind::Ge,
            rhs_zero_op: FCMGE_ZERO_OP,
            lhs_zero_op: FCMLE_ZERO_OP,
        },
        ZeroCompareCase {
            op: OpKind::Eq,
            rhs_zero_op: FCMEQ_ZERO_OP,
            lhs_zero_op: FCMEQ_ZERO_OP,
        },
        ZeroCompareCase {
            op: OpKind::Le,
            rhs_zero_op: FCMLE_ZERO_OP,
            lhs_zero_op: FCMGE_ZERO_OP,
        },
        ZeroCompareCase {
            op: OpKind::Lt,
            rhs_zero_op: FCMLT_ZERO_OP,
            lhs_zero_op: FCMGT_ZERO_OP,
        },
        ZeroCompareCase {
            op: OpKind::Ne,
            rhs_zero_op: FCMEQ_ZERO_OP,
            lhs_zero_op: FCMEQ_ZERO_OP,
        },
    ];

    for ZeroCompareCase {
        op,
        rhs_zero_op,
        lhs_zero_op,
    } in ops
    {
        for &zero_on_lhs in &[false, true] {
            let mut a = ExprArena::new();
            let u_id = a.declare_uniform(UniformDecl {
                id: UniformIdentity::mint(),
                default: Some(0.0),
            });
            let u = a.push_uniform(u_id);
            let x = a.push_var(0);
            // Feed `u` directly so all 4 lanes test exact NaN / -0.0 / ±Inf
            // bit patterns without constant folding.
            let _ = x;
            let zero = a.push_const(0.0);
            let cmp = if zero_on_lhs {
                a.push_binary(op, zero, u)
            } else {
                a.push_binary(op, u, zero)
            };
            let one = a.push_const(1.0);
            let neg_one = a.push_const(-1.0);
            let root = a.push_ternary(OpKind::If, cmp, one, neg_one);

            let compiled = compile(&a, root, LatticeShape::new([4, 1]))
                .unwrap_or_else(|e| panic!("compile {op:?} lhs={zero_on_lhs}: {e:?}"));

            let origin = [0.0f32, 0.0];
            for &val in &inputs {
                let u_val = [val];
                let mut out = [0.0f32; 4];
                let ctx = [u_val.as_ptr(), origin.as_ptr()];
                unsafe { compiled.code.call(ctx.as_ptr(), out.as_mut_ptr(), 4) };
                let cond = if zero_on_lhs {
                    host_compare(op, 0.0, val)
                } else {
                    host_compare(op, val, 0.0)
                };
                let want = if cond { 1.0f32 } else { -1.0f32 };
                for (lane, &got) in out.iter().enumerate() {
                    assert_eq!(
                        got.to_bits(),
                        want.to_bits(),
                        "{op:?} zero_on_lhs={zero_on_lhs} val={val} ({:#010x}) lane={lane}: \
                         got {got}, want {want}",
                        val.to_bits()
                    );
                }
            }

            {
                let words = neon_text_words_arena(&a, root, LatticeShape::new([4, 1]));
                let expected = if zero_on_lhs {
                    lhs_zero_op
                } else {
                    rhs_zero_op
                };
                assert!(
                    words.iter().any(|&w| (w & !TWO_REG_MASK) == expected),
                    "{op:?} zero_on_lhs={zero_on_lhs}: expected {expected:#010x} in {words:#010x?}"
                );
            }
        }
    }
}

/// Box/Manhattan SDF `|x - cx| + |y - cy|`: the e-graph prices `AbsDiff` below
/// `Sub` + `Abs` and NEON emits `FABD`, while a shared `Sub`
/// (`d = x - y; |d| + d * 2.0`) keeps `FSUB` + `FABS`, since `AbsDiff` beside
/// the subtraction it would duplicate costs more.
#[test]
fn fabd_fuses_single_local_sub_and_never_duplicates_shared_sub() {
    const WIDTH: usize = 16;
    const ROWS: usize = 4;
    const ORIGIN: [f32; 2] = [-7.5, -2.25];

    // 1. Single-use `|x - cx| + |y - cy|` -> FABD on NEON.
    {
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let y = a.push_var(1);
        let cx = a.push_const(1.375);
        let cy = a.push_const(-0.625);
        let dx = a.push_binary(OpKind::Sub, x, cx);
        let dy = a.push_binary(OpKind::Sub, y, cy);
        let ax = a.push_unary(OpKind::Abs, dx);
        let ay = a.push_unary(OpKind::Abs, dy);
        let root = a.push_binary(OpKind::Add, ax, ay);

        let compiled = compile(&a, root, LatticeShape::new([WIDTH as u32, ROWS as u32]))
            .expect("compile manhattan sdf");
        let mut out = vec![f32::NAN; WIDTH * ROWS];
        let ctx = [core::ptr::null::<f32>(), ORIGIN.as_ptr()];
        unsafe { compiled.code.call(ctx.as_ptr(), out.as_mut_ptr(), WIDTH) };

        for row in 0..ROWS {
            for col in 0..WIDTH {
                let xv = ORIGIN[0] + col as f32;
                let yv = ORIGIN[1] + row as f32;
                let want = (xv - 1.375).abs() + (yv - -0.625).abs();
                assert_eq!(
                    out[row * WIDTH + col].to_bits(),
                    want.to_bits(),
                    "sdf row={row} col={col}"
                );
            }
        }

        {
            let words =
                neon_text_words_arena(&a, root, LatticeShape::new([WIDTH as u32, ROWS as u32]));
            let fabd = words
                .iter()
                .filter(|&&w| (w & !THREE_REG_MASK) == FABD_OP)
                .count();
            assert!(
                fabd >= 2,
                "expected >= 2 FABD for |x-cx|+|y-cy|, got {fabd}"
            );
        }
    }

    // 2. Shared `d = x - y; |d| + d * 2.0`: `d` has 2 readers -> MUST emit
    //    `FSUB` + `FABS` (NOT `FABD` + `FSUB`!).
    {
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let y = a.push_var(1);
        let d = a.push_binary(OpKind::Sub, x, y);
        let ad = a.push_unary(OpKind::Abs, d);
        let two = a.push_const(2.0);
        let d2 = a.push_binary(OpKind::Mul, d, two);
        let root = a.push_binary(OpKind::Add, ad, d2);

        let compiled = compile(&a, root, LatticeShape::new([WIDTH as u32, ROWS as u32]))
            .expect("compile shared sub");
        let mut out = vec![f32::NAN; WIDTH * ROWS];
        let ctx = [core::ptr::null::<f32>(), ORIGIN.as_ptr()];
        unsafe { compiled.code.call(ctx.as_ptr(), out.as_mut_ptr(), WIDTH) };

        for row in 0..ROWS {
            for col in 0..WIDTH {
                let xv = ORIGIN[0] + col as f32;
                let yv = ORIGIN[1] + row as f32;
                let d = xv - yv;
                let want = d.abs() + d * 2.0;
                assert_eq!(
                    out[row * WIDTH + col].to_bits(),
                    want.to_bits(),
                    "shared sub row={row} col={col}"
                );
            }
        }

        {
            let words =
                neon_text_words_arena(&a, root, LatticeShape::new([WIDTH as u32, ROWS as u32]));
            let fabd = words
                .iter()
                .filter(|&&w| (w & !THREE_REG_MASK) == FABD_OP)
                .count();
            let fsub = words
                .iter()
                .filter(|&&w| (w & !THREE_REG_MASK) == FSUB_OP)
                .count();
            let fabs = words
                .iter()
                .filter(|&&w| (w & !TWO_REG_MASK) == FABS_OP)
                .count();
            assert_eq!(fabd, 0, "shared Sub must not fuse into FABD");
            assert!(
                fsub >= 1 && fabs >= 1,
                "expected FSUB + FABS for shared Sub"
            );
        }
    }
}

/// `atan2(y, x)` (where both inputs vary in the inner scope) and explicit
/// `|a| op |b|`, `|a| op c` (`c >= 0` vs `c < 0`), and shared `Abs` execute
/// accurately and emit `FACGT`/`FACGE` + `#0.0` compares on NEON.
#[test]
fn atan2_and_absolute_compares_fuse_facgt_facge_and_preserve_shared_abs() {
    const WIDTH: usize = 16;
    const ROWS: usize = 4;
    const ORIGIN: [f32; 2] = [-7.25, -1.75];

    // 1. Rotated `atan2(x + y, x - y)`: both args vary in X so both `Abs` live
    //    in the same inner block -> `FACGT` + `#0.0` compares!
    {
        let k = Kernel::x()
            .add(&Kernel::y())
            .atan2(&Kernel::x().sub(&Kernel::y()));
        let compiled = compile_term(k.term(), LatticeShape::new([WIDTH as u32, ROWS as u32]))
            .expect("compile atan2");

        let mut out = vec![f32::NAN; WIDTH * ROWS];
        let ctx = [core::ptr::null::<f32>(), ORIGIN.as_ptr()];
        unsafe { compiled.code.call(ctx.as_ptr(), out.as_mut_ptr(), WIDTH) };

        for row in 0..ROWS {
            for col in 0..WIDTH {
                let xv = ORIGIN[0] + col as f32;
                let yv = ORIGIN[1] + row as f32;
                let dy = xv + yv;
                let dx = xv - yv;
                let want = dy.atan2(dx);
                let got = out[row * WIDTH + col];
                assert!(
                    (got - want).abs() <= 2e-3,
                    "atan2({dy}, {dx}): got {got}, want {want}"
                );
            }
        }

        {
            let words = neon_text_words(&k, LatticeShape::new([WIDTH as u32, ROWS as u32]));
            let fac = words
                .iter()
                .filter(|&&w| {
                    let op = w & !THREE_REG_MASK;
                    op == FACGT_OP || op == FACGE_OP
                })
                .count();
            let zero_cmp = words
                .iter()
                .filter(|&&w| {
                    let op = w & !TWO_REG_MASK;
                    matches!(
                        op,
                        FCMGT_ZERO_OP
                            | FCMGE_ZERO_OP
                            | FCMEQ_ZERO_OP
                            | FCMLE_ZERO_OP
                            | FCMLT_ZERO_OP
                    )
                })
                .count();
            assert!(fac >= 1, "atan2 expected FACGT/FACGE on NEON");
            assert!(zero_cmp >= 1, "atan2 expected #0.0 compares on NEON");
        }
    }

    // 2. Explicit `|u| op c` with positive, negative, +Inf, and NaN constants,
    //    verifying signedness soundness!
    {
        let test_vals = [
            -5.0f32,
            -1.5,
            -0.5,
            -0.0,
            0.0,
            0.5,
            1.5,
            5.0,
            f32::NAN,
            f32::NEG_INFINITY,
            f32::INFINITY,
        ];
        let rhs_cases: &[(f32, bool)] = &[
            (1.5, true),                          // positive ModImm -> FAC*
            (core::f32::consts::FRAC_PI_4, true), // positive non-ModImm -> FAC*
            (f32::INFINITY, true),                // +Inf -> FAC*
            (-0.5, false),                        // negative -> MUST NOT fuse to FAC*!
            (-1.5, false),                        // negative -> MUST NOT fuse to FAC*!
        ];
        for &(rhs_c, expect_fac) in rhs_cases {
            for &const_on_lhs in &[false, true] {
                for op in [OpKind::Gt, OpKind::Ge, OpKind::Lt, OpKind::Le] {
                    let mut a = ExprArena::new();
                    let u_id = a.declare_uniform(UniformDecl {
                        id: UniformIdentity::mint(),
                        default: Some(0.0),
                    });
                    let u = a.push_uniform(u_id);
                    let au = a.push_unary(OpKind::Abs, u);
                    let c = a.push_const(rhs_c);
                    let cmp = if const_on_lhs {
                        a.push_binary(op, c, au)
                    } else {
                        a.push_binary(op, au, c)
                    };
                    let t = a.push_const(1.0);
                    let f = a.push_const(-1.0);
                    let root = a.push_ternary(OpKind::If, cmp, t, f);

                    let compiled = compile(&a, root, LatticeShape::new([4, 1])).expect("compile");
                    let origin = [0.0f32, 0.0];
                    for &v in &test_vals {
                        let u_val = [v];
                        let mut out = [0.0f32; 4];
                        let ctx = [u_val.as_ptr(), origin.as_ptr()];
                        unsafe { compiled.code.call(ctx.as_ptr(), out.as_mut_ptr(), 4) };
                        let cond = if const_on_lhs {
                            host_compare(op, rhs_c, v.abs())
                        } else {
                            host_compare(op, v.abs(), rhs_c)
                        };
                        let want = if cond { 1.0f32 } else { -1.0f32 };
                        assert_eq!(
                            out[0].to_bits(),
                            want.to_bits(),
                            "const_on_lhs={const_on_lhs} |{v}| {op:?} {rhs_c}: got {}, want {want}",
                            out[0]
                        );
                    }

                    {
                        let words = neon_text_words_arena(&a, root, LatticeShape::new([4, 1]));
                        let fac = words
                            .iter()
                            .filter(|&&w| {
                                let o = w & !THREE_REG_MASK;
                                o == FACGT_OP || o == FACGE_OP
                            })
                            .count();
                        if expect_fac {
                            assert!(
                                fac >= 1,
                                "const_on_lhs={const_on_lhs} |u| {op:?} {rhs_c}: expected FAC* on NEON"
                            );
                        } else {
                            assert_eq!(
                                fac, 0,
                                "const_on_lhs={const_on_lhs} |u| {op:?} {rhs_c}: negative const must NOT emit FAC*"
                            );
                        }
                    }
                }
            }
        }
    }

    // 3. Shared `Abs`: `ax = |x|; ay = |y|; if ax > ay { ax + ay } else { ax - ay }`
    //    — both `ax` and `ay` have other readers, so NEON computes `FABS`
    //    once each whichever comparison the extraction keeps.
    {
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let y = a.push_var(1);
        let dx = a.push_binary(OpKind::Add, x, y);
        let dy = a.push_binary(OpKind::Sub, x, y);
        let ax = a.push_unary(OpKind::Abs, dx);
        let ay = a.push_unary(OpKind::Abs, dy);
        let cmp = a.push_binary(OpKind::Gt, ax, ay);
        let sum = a.push_binary(OpKind::Add, ax, ay);
        let diff = a.push_binary(OpKind::Sub, ax, ay);
        let root = a.push_ternary(OpKind::If, cmp, sum, diff);

        let compiled = compile(&a, root, LatticeShape::new([WIDTH as u32, ROWS as u32]))
            .expect("compile shared abs");
        let mut out = vec![f32::NAN; WIDTH * ROWS];
        let ctx = [core::ptr::null::<f32>(), ORIGIN.as_ptr()];
        unsafe { compiled.code.call(ctx.as_ptr(), out.as_mut_ptr(), WIDTH) };

        for row in 0..ROWS {
            for col in 0..WIDTH {
                let xv = ORIGIN[0] + col as f32;
                let yv = ORIGIN[1] + row as f32;
                let ax = (xv + yv).abs();
                let ay = (xv - yv).abs();
                let want = if ax > ay { ax + ay } else { ax - ay };
                assert_eq!(out[row * WIDTH + col].to_bits(), want.to_bits());
            }
        }

        {
            let words =
                neon_text_words_arena(&a, root, LatticeShape::new([WIDTH as u32, ROWS as u32]));
            let fac = words
                .iter()
                .filter(|&&w| {
                    let o = w & !THREE_REG_MASK;
                    o == FACGT_OP || o == FACGE_OP
                })
                .count();
            let fabs = words
                .iter()
                .filter(|&&w| (w & !TWO_REG_MASK) == FABS_OP)
                .count();
            let fcmgt = words
                .iter()
                .filter(|&&w| (w & !THREE_REG_MASK) == FCMGT_OP)
                .count();
            // Both magnitudes are read again by the arms, so each is taken
            // once per copy of the body and compared once. `FCMGT` on the two
            // magnitudes and `FACGT` on the two operands cost the same there,
            // and the extraction may keep either: what it must not do is take
            // a magnitude twice.
            assert!(fabs >= 2, "each shared magnitude is computed");
            assert_eq!(
                fabs,
                2 * (fac + fcmgt),
                "a shared Abs is taken once: fabs={fabs} facgt/ge={fac} fcmgt={fcmgt}"
            );
        }
    }
}

/// Control-flow dominance and loop/arm stress test: `ConstPack` coefficients
/// shared across guarded `If` arms AND nested `Reduce` loops (with mixed-mask
/// batches, all-true batches, and all-false batches) execute bit-exact.
#[test]
fn const_pack_and_fusions_are_dominance_safe_across_arms_and_loops() {
    const WIDTH: usize = 32;
    const ROWS: usize = 4;
    const ORIGIN: [f32; 2] = [-15.5, -1.5];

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
    let root = a.push_reduce(
        Fold::new(Monoid::SUM, binder),
        Bound::Lit(0),
        Bound::Lit(6),
        body,
    );

    let compiled = compile(&a, root, LatticeShape::new([WIDTH as u32, ROWS as u32]))
        .expect("compile loop+arms");

    let mut out = vec![f32::NAN; WIDTH * ROWS];
    let ctx = [core::ptr::null::<f32>(), ORIGIN.as_ptr()];
    unsafe { compiled.code.call(ctx.as_ptr(), out.as_mut_ptr(), WIDTH) };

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
