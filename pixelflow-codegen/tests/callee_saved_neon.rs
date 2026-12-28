//! Live AAPCS64 callee-saved register preservation verification on AArch64.
//!
//! Seeds every AAPCS64 callee-saved SIMD register (`d8..d15`) and general
//! register (`x19..x28`) with distinct 64-bit bit patterns in inline assembly,
//! captures `x29` and `sp`, invokes JIT-compiled kernels via `blr`, and asserts
//! bit-for-bit preservation alongside independent `f64` pixel parity across:
//! 1. Low-pressure standalone kernels (`<= 24` vector regs, verifying zero
//!    `STP D`/`STR D`/`LDP D`/`LDR D` prologue/epilogue overhead).
//! 2. Medium-pressure standalone kernels (`25..=31` vector regs, exercising
//!    lazy partial `STR D` / `STP D` saves with zero vector spills).
//! 3. High-pressure deep-frame standalone kernels (`> 32` vector regs and
//!    `> 64 KiB` spill frame, exercising all four `STP D`/`LDP D` pairs
//!    alongside deep spill addressing and stack probing).
//! 4. Linked batch-call outer entries (`CALLER_FILE` / `outer()` prologue).

#![cfg(target_arch = "aarch64")]

use core::arch::asm;
use pixelflow_codegen::emit::CompiledKernel;
use pixelflow_codegen::jit_cache;
use pixelflow_codegen::lattice::compile;
use pixelflow_ir::arena::{ExprArena, ExprId, UniformDecl, UniformIdentity};
use pixelflow_ir::{Kernel, LatticeShape, OpKind, Uniform};

mod rows {
    include!("support/deep_frame.rs");
}

const CANARY_D: [u64; 8] = [
    0xDEAD_BEEF_0008_8888,
    0xDEAD_BEEF_0009_9999,
    0xDEAD_BEEF_000A_AAAA,
    0xDEAD_BEEF_000B_BBBB,
    0xDEAD_BEEF_000C_CCCC,
    0xDEAD_BEEF_000D_DDDD,
    0xDEAD_BEEF_000E_EEEE,
    0xDEAD_BEEF_000F_FFFF,
];

const CANARY_X: [u64; 10] = [
    0xCAFE_BABE_0013_1313,
    0xCAFE_BABE_0014_1414,
    0xCAFE_BABE_0015_1515,
    0xCAFE_BABE_0016_1616,
    0xCAFE_BABE_0017_1717,
    0xCAFE_BABE_0018_1818,
    0xCAFE_BABE_0019_1919,
    0xCAFE_BABE_001A_1A1A,
    0xCAFE_BABE_001B_1B1B,
    0xCAFE_BABE_001C_1C1C,
];

struct ObservedAbi {
    d: [u64; 8],
    x: [u64; 10],
    sp_delta: u64,
    fp_delta: u64,
}

/// Invoke `kernel` directly under AAPCS64 while seeding `d8..d15` and
/// `x19..x28` with known canaries and measuring `sp`/`x29` deltas.
///
/// # Safety
/// `ctx`, `out`, and `pitch` must satisfy [`CompiledKernel::call`] for a
/// table-free kernel (`tables == 0`).
unsafe fn call_checking_abi(
    kernel: &CompiledKernel,
    ctx: *const *const f32,
    out: *mut f32,
    pitch: usize,
) -> ObservedAbi {
    let func = kernel.as_bytes().as_ptr();
    let mut obs = ObservedAbi {
        d: [0; 8],
        x: [0; 10],
        sp_delta: u64::MAX,
        fp_delta: u64::MAX,
    };
    let mut deltas = [u64::MAX; 2];

    // SAFETY: Saves Rust's own callee-saved registers (`x19..x28`, `x29`,
    // `x30`, `d8..d15`) and output pointers in a 16-byte-aligned 208-byte
    // frame, seeds canaries into `d8..d15` and `x19..x28`, calls `func`,
    // captures `d8..d15`, `x19..x28`, `sp`, and `x29` deltas, then restores
    // Rust's original callee-saved state cleanly.
    unsafe {
        asm!(
            "sub sp, sp, #208",
            "stp x12, x13, [sp, #0]",
            "mov x15, sp",
            "stp x14, x15, [sp, #16]",
            "stp x19, x20, [sp, #32]",
            "stp x21, x22, [sp, #48]",
            "stp x23, x24, [sp, #64]",
            "stp x25, x26, [sp, #80]",
            "stp x27, x28, [sp, #96]",
            "stp x29, x30, [sp, #112]",
            "stp d8,  d9,  [sp, #128]",
            "stp d10, d11, [sp, #144]",
            "stp d12, d13, [sp, #160]",
            "stp d14, d15, [sp, #176]",
            "str x29,      [sp, #192]",

            "ldp d8,  d9,  [x10, #0]",
            "ldp d10, d11, [x10, #16]",
            "ldp d12, d13, [x10, #32]",
            "ldp d14, d15, [x10, #48]",
            "ldp x19, x20, [x11, #0]",
            "ldp x21, x22, [x11, #16]",
            "ldp x23, x24, [x11, #32]",
            "ldp x25, x26, [x11, #48]",
            "ldp x27, x28, [x11, #64]",

            "blr x9",

            "ldp x12, x13, [sp, #0]",
            "ldp x14, x15, [sp, #16]",
            "ldr x17,      [sp, #192]",
            "mov x16, sp",
            "sub x16, x16, x15",
            "sub x17, x29, x17",
            "stp x16, x17, [x14, #0]",
            "stp d8,  d9,  [x12, #0]",
            "stp d10, d11, [x12, #16]",
            "stp d12, d13, [x12, #32]",
            "stp d14, d15, [x12, #48]",
            "stp x19, x20, [x13, #0]",
            "stp x21, x22, [x13, #16]",
            "stp x23, x24, [x13, #32]",
            "stp x25, x26, [x13, #48]",
            "stp x27, x28, [x13, #64]",

            "ldp d8,  d9,  [sp, #128]",
            "ldp d10, d11, [sp, #144]",
            "ldp d12, d13, [sp, #160]",
            "ldp d14, d15, [sp, #176]",
            "ldp x29, x30, [sp, #112]",
            "ldp x27, x28, [sp, #96]",
            "ldp x25, x26, [sp, #80]",
            "ldp x23, x24, [sp, #64]",
            "ldp x21, x22, [sp, #48]",
            "ldp x19, x20, [sp, #32]",
            "add sp, sp, #208",
            inout("x0") ctx => _,
            inout("x1") out => _,
            inout("x2") pitch => _,
            inout("x9") func => _,
            inout("x10") CANARY_D.as_ptr() => _,
            inout("x11") CANARY_X.as_ptr() => _,
            inout("x12") obs.d.as_mut_ptr() => _,
            inout("x13") obs.x.as_mut_ptr() => _,
            inout("x14") deltas.as_mut_ptr() => _,
            clobber_abi("C"),
        );
    }

    obs.sp_delta = deltas[0];
    obs.fp_delta = deltas[1];
    obs
}

fn assert_abi_preserved(obs: &ObservedAbi, label: &str) {
    assert_eq!(obs.sp_delta, 0, "{label}: stack pointer was not restored");
    assert_eq!(obs.fp_delta, 0, "{label}: frame pointer x29 was clobbered");
    for i in 0..8 {
        assert_eq!(
            obs.d[i],
            CANARY_D[i],
            "{label}: callee-saved d{} was clobbered (got {:#018x}, want {:#018x})",
            i + 8,
            obs.d[i],
            CANARY_D[i]
        );
    }
    for i in 0..10 {
        assert_eq!(
            obs.x[i],
            CANARY_X[i],
            "{label}: callee-saved x{} was clobbered (got {:#018x}, want {:#018x})",
            i + 19,
            obs.x[i],
            CANARY_X[i]
        );
    }
}

fn text_words(compiled: &pixelflow_codegen::emit::CompileResult) -> Vec<u32> {
    let text_bytes: usize = compiled
        .traffic
        .scopes
        .iter()
        .map(|s| s.bytes as usize)
        .sum();
    let (chunks, rest) = compiled.code.as_bytes()[..text_bytes].as_chunks::<4>();
    assert!(rest.is_empty(), "AArch64 text is 4-byte aligned");
    chunks.iter().map(|&c| u32::from_le_bytes(c)).collect()
}

fn is_d_save(w: u32) -> bool {
    (w & 0xFFC0_03E0) == 0x6D00_03E0 || (w & 0xFFC0_03E0) == 0xFD00_03E0
}

fn is_d_restore(w: u32) -> bool {
    (w & 0xFFC0_03E0) == 0x6D40_03E0 || (w & 0xFFC0_03E0) == 0xFD40_03E0
}

/// Build an arena with `n` distinct uniform-backed terms `x * u_i + y` all
/// defined before a balanced reduction tree so all `n` values are live
/// simultaneously inside the column body.
fn pressure_arena(n: usize) -> (ExprArena, ExprId, Vec<f32>) {
    let mut a = ExprArena::new();
    let x = a.push_var(0);
    let y = a.push_var(1);
    let mut uniforms = Vec::with_capacity(n);
    let mut terms = Vec::with_capacity(n);
    for i in 0..n {
        let u_val = 0.25 + (i as f32) * 0.125;
        uniforms.push(u_val);
        let id = a.declare_uniform(UniformDecl {
            id: UniformIdentity::mint(),
            default: Some(u_val),
        });
        let u = a.push_uniform(id);
        let prod = a.push_binary(OpKind::Mul, x, u);
        let term = a.push_binary(OpKind::Add, prod, y);
        terms.push(term);
    }
    while terms.len() > 1 {
        let mut next = Vec::with_capacity(terms.len().div_ceil(2));
        for pair in terms.chunks(2) {
            next.push(match pair {
                [l, r] => a.push_binary(OpKind::Add, *l, *r),
                [only] => *only,
                _ => unreachable!("chunks(2) yields 1 or 2"),
            });
        }
        terms = next;
    }
    (a, terms[0], uniforms)
}

#[test]
fn low_pressure_standalone_kernel_touches_no_callee_saved_registers() {
    let (arena, root, uniforms) = pressure_arena(8);
    let shape = LatticeShape::new([12, 2]);
    let compiled = compile(&arena, root, shape).expect("low-pressure compile");

    let words = text_words(&compiled);
    assert!(
        compiled.traffic.peak_vector <= 24,
        "expected <= 24 peak vector regs, got {}",
        compiled.traffic.peak_vector
    );
    assert!(
        !words.iter().any(|&w| is_d_save(w) || is_d_restore(w)),
        "low-pressure kernel must emit zero d8..d15 save/restore instructions"
    );

    let origin = [1.5f32, -2.0];
    let ctx = [uniforms.as_ptr(), origin.as_ptr()];
    let mut out = vec![f32::NAN; 24];
    let obs = unsafe { call_checking_abi(&compiled.code, ctx.as_ptr(), out.as_mut_ptr(), 12) };
    assert_abi_preserved(&obs, "low-pressure standalone");

    for row in 0..2 {
        let y = f64::from(origin[1] + row as f32);
        for col in 0..12 {
            let x = f64::from(origin[0] + col as f32);
            let want: f64 = uniforms.iter().map(|&u| x * f64::from(u) + y).sum();
            let got = f64::from(out[row * 12 + col]);
            assert!(
                (got - want).abs() <= 1e-4 * want.abs().max(1.0),
                "low-pressure ({col}, {row}): got {got}, want {want}"
            );
        }
    }
}

#[test]
fn medium_pressure_standalone_kernels_lazily_save_and_preserve_d8_through_d15() {
    // Exercise pressure levels that spill past the 24 volatile vector registers
    // into a partial subset of `v8..v15` (both odd `STR D` and paired `STP D`)
    // and up to the full 32-register bank.
    let mut saw_partial_lazy_save = false;
    let mut saw_str_d = false;
    let mut saw_stp_d = false;

    for n in 18usize..=32 {
        let (arena, root, uniforms) = pressure_arena(n);
        let shape = LatticeShape::new([8, 2]);
        let compiled = compile(&arena, root, shape).expect("medium-pressure compile");

        let words = text_words(&compiled);
        let saves: Vec<u32> = words.iter().copied().filter(|&w| is_d_save(w)).collect();
        let restores: Vec<u32> = words.iter().copied().filter(|&w| is_d_restore(w)).collect();
        assert_eq!(
            saves.len(),
            restores.len(),
            "n={n}: save/restore count mismatch"
        );
        if !saves.is_empty() && saves.len() < 4 {
            saw_partial_lazy_save = true;
        }
        if saves.iter().any(|&w| (w & 0xFFC0_03E0) == 0xFD00_03E0) {
            saw_str_d = true;
        }
        if saves.iter().any(|&w| (w & 0xFFC0_03E0) == 0x6D00_03E0) {
            saw_stp_d = true;
        }

        let origin = [0.75f32, -1.25];
        let ctx = [uniforms.as_ptr(), origin.as_ptr()];
        let mut out = vec![f32::NAN; 16];
        let obs = unsafe { call_checking_abi(&compiled.code, ctx.as_ptr(), out.as_mut_ptr(), 8) };
        assert_abi_preserved(&obs, &format!("medium-pressure n={n}"));

        for row in 0..2 {
            let y = f64::from(origin[1] + row as f32);
            for col in 0..8 {
                let x = f64::from(origin[0] + col as f32);
                let want: f64 = uniforms.iter().map(|&u| x * f64::from(u) + y).sum();
                let got = f64::from(out[row * 8 + col]);
                assert!(
                    (got - want).abs() <= 1e-4 * want.abs().max(1.0),
                    "n={n} ({col}, {row}): got {got}, want {want}"
                );
            }
        }
    }

    assert!(
        saw_partial_lazy_save,
        "expected pressure sweep to emit a strict partial (<4) lazy d8..d15 save"
    );
    assert!(
        saw_str_d,
        "expected pressure sweep to exercise odd-count STR D / LDR D save"
    );
    assert!(
        saw_stp_d,
        "expected pressure sweep to exercise paired STP D / LDP D save"
    );
}

#[test]
fn deep_frame_standalone_kernel_preserves_callee_saved_registers_across_spills() {
    const TERMS: usize = rows::DEEP_FRAME_TERMS + rows::DEEP_FRAME_TERMS / 8;
    const WIDTH: usize = 11;
    const ROWS: usize = 3;
    const ORIGIN: [f32; 2] = [2.0, 5.0];

    let (arena, root) = rows::deep_frame(TERMS);
    let shape = LatticeShape::new([WIDTH as u32, ROWS as u32]);
    let compiled = compile(&arena, root, shape).expect("deep-frame compile");

    let words = text_words(&compiled);
    let saves: Vec<u32> = words.iter().copied().filter(|&w| is_d_save(w)).collect();
    let restores: Vec<u32> = words.iter().copied().filter(|&w| is_d_restore(w)).collect();
    assert_eq!(
        saves.len(),
        4,
        "deep-frame kernel should use all 32 vector regs and emit 4 STP D pairs"
    );
    assert_eq!(restores.len(), 4);
    assert!(
        compiled.frame_bytes > 64 * 1024,
        "expected >64 KiB spill frame alongside d8..d15 saves, got {}",
        compiled.frame_bytes
    );

    let mut out = vec![f32::NAN; ROWS * WIDTH];
    let uniforms: [f32; 0] = [];
    let ctx = [uniforms.as_ptr(), ORIGIN.as_ptr()];
    let obs = unsafe { call_checking_abi(&compiled.code, ctx.as_ptr(), out.as_mut_ptr(), WIDTH) };
    assert_abi_preserved(&obs, "deep-frame standalone");

    let side = TERMS.isqrt() + 1;
    for row in 0..ROWS {
        let y = f64::from(ORIGIN[1] + row as f32);
        for col in 0..WIDTH {
            let x = f64::from(ORIGIN[0] + col as f32);
            let sum: f64 = (0..TERMS)
                .map(|k| {
                    let c = 0.25 + (k % side) as f32 * 0.125;
                    let d = 0.5 + (k / side) as f32 * 0.0625;
                    x * f64::from(c) + y * f64::from(d)
                })
                .sum();
            let want = sum * sum;
            let got = f64::from(out[row * WIDTH + col]);
            assert!(
                (got - want).abs() <= 1e-5 * want.abs(),
                "deep-frame ({col}, {row}): got {got}, want {want}"
            );
        }
    }
}

#[test]
fn linked_caller_kernel_preserves_all_callee_saved_registers() {
    let k = Uniform::new(5.0);
    let x = Kernel::x();
    let y = Kernel::y();
    let body = Kernel::sum_over(64, |i| i.mul(&x).add(&k.kernel()));
    let caller = body.by_ref().at(y.add(&Kernel::constant(1.0)), &x).add(&x);
    let shape = LatticeShape::new([16, 2]);
    let link = jit_cache::compile(&caller, shape).expect("linked caller compile");

    let block = [5.0_f32];
    let origin = [3.0_f32, 6.0];
    let ctx = [block.as_ptr(), origin.as_ptr()];
    let mut out = [0.0_f32; 32];
    let obs = unsafe { call_checking_abi(&link.kernel, ctx.as_ptr(), out.as_mut_ptr(), 16) };
    assert_abi_preserved(&obs, "linked caller");

    for (i, v) in out.into_iter().enumerate() {
        let expected = 2016.0 * (7 + i / 16) as f32 + 64.0 * 5.0 + (3 + i % 16) as f32;
        assert_eq!(v, expected, "linked caller lane {i}");
    }
}
