//! `MulAdd`'s rounding form, asserted through compiled code.
//!
//! AGENTS.md's platform-divergence table has a `MulAdd` row: one rounding
//! from the hardware's FMA, on every tier — the floor is AVX2+FMA — whatever
//! the register pressure. A multiply then an add rounds twice, and the two
//! disagree on inputs like `mul_add(1.0000001, 4097.0, 4097.0)`. The folder
//! rounds once too, so a node means the same value folded or emitted.
//!
//! A JIT-vs-reference test that compares within a tolerance cannot see this:
//! one-rounding vs. two is a last-bit difference, and fits inside any ULP
//! budget. So a backend that emitted a multiply and an add would keep such a
//! test green. These assert the *bits*, on inputs chosen so the two forms
//! cannot agree.
//!
//! x86-64 only, because it executes.

use crate::codegen::emit::CompiledKernel;
use crate::codegen::jit_cache::FrameImages;
use crate::ir::arena::{ExprArena, ExprId};
use crate::ir::{Lit, OpKind};

/// One point of a kernel compiled at [`crate::ir::LatticeShape::POINT`],
/// the one sample read back. `CompiledKernel::call` is the collapse driver's
/// entry; a test that wants one number owns this loop rather than the crate
/// growing a point API for it.
///
/// `block` holds the kernel's arguments in link order — the addend and the
/// wall's multiplier, which used to be the Z and W coordinates — and is the
/// uniform block the context passes it in, since these arenas declare no
/// buffer.
fn eval_point(jit: &CompiledKernel, x: f32, y: f32, block: &[f32]) -> f32 {
    let mut out = [0.0f32; 1];
    let mut uniforms = Vec::with_capacity(2 + block.len());
    uniforms.push(x);
    uniforms.push(y);
    uniforms.extend_from_slice(block);
    // SAFETY: `ctx[0]` is the uniform block — `(ux, uy)` followed by the
    // kernel's arguments in declaration order — and `out` holds the one sample
    // a single-point lattice writes.
    let ctx: [*const f32; 1] = [uniforms.as_ptr()];
    unsafe {
        jit.call(ctx.as_ptr(), out.as_mut_ptr(), 1);
    }
    out[0]
}

/// Declare an argument in `a` and return its leaf.
fn arg_leaf(a: &mut ExprArena) -> ExprId {
    let slot = a.declare_uniform(crate::ir::Uniform::new(0.0).decl());
    a.push_uniform(slot)
}

// ── The two rounding forms, as scalar references ─────────────────────────────

/// `a*b + c` with **one** rounding — what an FMA instruction computes.
fn fused(a: f32, b: f32, c: f32) -> f32 {
    a.mul_add(b, c)
}

/// `a*b + c` with **two** roundings — a multiply, rounded, then an add.
///
/// `black_box` is load-bearing: under `+fma` LLVM contracts a plain `a*b + c`
/// into a single `fma` instruction, and this function's whole job is to be the
/// answer that contraction destroys.
fn decomposed(a: f32, b: f32, c: f32) -> f32 {
    core::hint::black_box(a * b) + c
}

/// An input where the two forms differ, so an assertion against one of them
/// genuinely rejects the other. `1.0000001 * 4097.0` needs more mantissa bits
/// than an `f32` has, and rounding it before the add loses the bit that the
/// add would otherwise have kept.
const A: f32 = 1.000_000_1;
const B: f32 = 4097.0;
const C: f32 = 4097.0;

/// `A`/`B` halved: `X + X` and `Y + Y` reconstruct them exactly (doubling only
/// touches the exponent), which is how the spilled scenario below gets a
/// divergent product out of operands that are computed values rather than
/// coordinates — a coordinate is precolored into an input register and never
/// spills.
const HALF_A: f32 = 0.500_000_06;
const HALF_B: f32 = 2048.5;

// ── JIT invocation at this build's width ─────────────────────────────────────

fn assert_bits(tag: &str, got: f32, want: f32) {
    assert_eq!(
        got.to_bits(),
        want.to_bits(),
        "{tag}: JIT {got} ({:#010x}) is not {want} ({:#010x})",
        got.to_bits(),
        want.to_bits()
    );
}

/// The two forms must actually disagree on `A`/`B`/`C`, or every assertion
/// below is vacuous.
#[test]
fn the_reference_forms_disagree_on_these_inputs() {
    assert_ne!(
        fused(A, B, C).to_bits(),
        decomposed(A, B, C).to_bits(),
        "the chosen inputs no longer separate one rounding from two, so the \
         rest of this file proves nothing"
    );
    assert_eq!(
        OpKind::MulAdd.eval_ternary(Lit::Real(A), Lit::Real(B), Lit::Real(C)),
        Some(Lit::Real(fused(A, B, C))),
        "the folder rounds once, and does so whatever profile built it"
    );
    // The halved constants must double back exactly.
    assert_eq!((HALF_A + HALF_A).to_bits(), A.to_bits());
    assert_eq!((HALF_B + HALF_B).to_bits(), B.to_bits());
}

/// An unspilled `MulAdd(X, Y, Z)` compiles to the hardware's FMA: one
/// rounding, on every tier the JIT can select (AVX2 requires FMA3; AVX-512
/// has it; NEON has `FMLA`).
#[test]
fn an_unspilled_muladd_rounds_once() {
    let mut a = ExprArena::new();
    let ux = arg_leaf(&mut a);
    let uy = arg_leaf(&mut a);
    let z = arg_leaf(&mut a);
    let x0 = a.push_var(0);
    let y0 = a.push_var(1);
    let x = a.push_binary(OpKind::Add, x0, ux);
    let y = a.push_binary(OpKind::Add, y0, uy);
    let root = a.push_ternary(OpKind::MulAdd, x, y, z);

    let result = FrameImages::new(None)
        .profile_extracted(a.term(root), crate::ir::LatticeShape::POINT)
        .expect("compile MulAdd(X, Y, U)");
    // `result.spill_count` is not asserted: it counts the frame's slots, and is
    // nonzero for every kernel at a one-point lattice.
    // Only the fused, single-rounding form produces `fused(A, B, C)`.
    let got = eval_point(&result.code, A, B, &[C]);
    assert_bits("fused MulAdd", got, fused(A, B, C));
}

/// Under enough register pressure that `a` and `b` cannot both stay in
/// registers, the node still rounds once: both multiplicands are reloaded
/// for the FMA.
///
/// The wall below is sized past every tier's whole pool, so the production
/// compile reaches the pressure at every width rather than at whichever one
/// the scenario happened to suit.
///
/// Three things the scenario has to get right, and each has been the reason
/// an earlier version of it quietly tested a `MulAdd` whose multiplicands were
/// in registers instead:
///
/// - **Both multiplicands vary along the column.** A value the lattice's
///   column fold does not vary — `Y + Y`, a uniform — is a root the emitter
///   computes once outside that fold and hands in, carried in a register or
///   reloaded at the fold's head, and either way *in* a register at the
///   `MulAdd`. So `b` is `Y + Y` plus `X · U` at `U = 0`: exactly `B`, and
///   column-varying. `a` is `X + X`; doubling is the cheapest computation that
///   is also exact, which is why the inputs are `A`/`B` halved.
/// - **The multiplicands are Belady's first victims.** The allocator evicts
///   the value read furthest ahead, so what decides the multiplicands' fate is
///   not how small the pool is but where their last read falls relative to
///   everything competing with them.
///   They are defined first and read last, by the `MulAdd` at the root — and
///   nothing else may be read *after* the `MulAdd`, or that is what gets
///   evicted in their place.
/// - **The wall is read twice, both times before the `MulAdd`.** The schedule
///   is the legalized arena's order, which is post-order from the root: a
///   term consumed once is defined where it is consumed, and any number of
///   such terms hold one register between them however they were pushed. So every term
///   is summed twice, in opposite orders (the same order would be the same
///   nodes): each is live from its first sum to its second, the pool
///   overflows, and the multiplicands — read further ahead than any term —
///   are what it sheds. A value is brought back to a register and kept only
///   when it will be read again after that; the multiplicands have one read,
///   so they are reloaded for the `MulAdd` alone.
///   Each term is `(X + i) · U`, exactly +0.0 at `U = 0`, so the addend is
///   bit-for-bit `z` and the rounding under test is the `MulAdd`'s alone. It
///   is built from a uniform because the folder sees through any zero it can
///   evaluate: `(l − r) − (l − r)` was folded to one constant and left no
///   wall at all.
#[test]
fn a_spilled_muladd_rounds_once_on_every_target() {
    /// Terms in the wall: each is live from its first sum to its second, so
    /// this many outlast the widest tier's whole register pool (AVX-512's
    /// thirty-two `zmm`s).
    const WALL_TERMS: u32 = 48;

    fn chain(a: &mut ExprArena, terms: &[ExprId]) -> ExprId {
        terms[1..]
            .iter()
            .fold(terms[0], |acc, &t| a.push_binary(OpKind::Add, acc, t))
    }

    /// The wall and the multiplicands, as one arena, and the `MulAdd` root.
    fn scenario() -> (ExprArena, ExprId) {
        let mut a = ExprArena::new();
        let ux = arg_leaf(&mut a);
        let uy = arg_leaf(&mut a);
        let z = arg_leaf(&mut a);
        let w = arg_leaf(&mut a);
        let x0 = a.push_var(0);
        let y0 = a.push_var(1);
        let x = a.push_binary(OpKind::Add, x0, ux);
        let y = a.push_binary(OpKind::Add, y0, uy);

        let ma = a.push_binary(OpKind::Add, x, x);
        let yy = a.push_binary(OpKind::Add, y, y);
        let xw = a.push_binary(OpKind::Mul, x, w);
        let mb = a.push_binary(OpKind::Add, yy, xw);

        let wall: Vec<ExprId> = (1..=WALL_TERMS)
            .map(|i| {
                let c = a.push_const(i as f32);
                let xi = a.push_binary(OpKind::Add, x, c);
                a.push_binary(OpKind::Mul, xi, w)
            })
            .collect();
        let forward = chain(&mut a, &wall);
        let reversed: Vec<ExprId> = wall.iter().rev().copied().collect();
        let backward = chain(&mut a, &reversed);
        let addend = a.push_binary(OpKind::Add, z, forward);
        let addend = a.push_binary(OpKind::Add, addend, backward);
        let muladd = a.push_ternary(OpKind::MulAdd, ma, mb, addend);
        (a, muladd)
    }

    let shape = crate::ir::LatticeShape::POINT;
    let (a, muladd) = scenario();
    let result = FrameImages::new(None)
        .profile_extracted(a.term(muladd), shape)
        .expect("compile spilled MulAdd");
    let got = eval_point(&result.code, HALF_A, HALF_B, &[C, 0.0]);
    assert_bits("spilled MulAdd", got, fused(A, B, C));
}
