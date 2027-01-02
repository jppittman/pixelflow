//! Lane-exact evaluation of an integer-domain kernel, by both routes, for the
//! tests that check one against Rust's own integer arithmetic.
//!
//! An operand arrives as a gather over a buffer, so its pattern is loaded
//! unchanged and the emitter cannot fold it away; the output is read back as
//! bits. Nothing here names an architecture.

use std::sync::Arc;

use crate::codegen::emit::CompiledKernel;
use crate::codegen::jit_cache;
use crate::codegen::jit_cache::FrameImages;
use crate::ir::arena::{BufferDecl, BufferIdentity};
use crate::ir::{ExprArena, ExprId, Kernel, LatticeShape, OpKind};

/// Lanes per row: deliberately not a multiple of any tier's batch, so every
/// row ends in a remainder.
const WIDTH: usize = 37;

/// Both routes a kernel is compiled by: the emitter alone, and the optimizing
/// entry that runs the e-graph first.
#[derive(Clone, Copy, Debug)]
enum Route {
    Emitted,
    Optimized,
}

const ROUTES: [Route; 2] = [Route::Emitted, Route::Optimized];

/// Compile the kernel `build` makes by `route`, over `operands` gathered
/// buffers, and return each output lane's bit pattern. Operand `k` of lane `i`
/// is `inputs[i].0` for `k == 0` and `inputs[i].1` for `k == 1`.
fn evaluate(
    route: Route,
    operands: usize,
    build: impl Fn(&mut ExprArena, &[ExprId]) -> ExprId,
    inputs: &[(u32, u32)],
) -> Vec<u32> {
    let rows = inputs.len().div_ceil(WIDTH);
    let mut padded = inputs.to_vec();
    padded.resize(rows * WIDTH, (0, 0));
    let lanes: Vec<Vec<f32>> = (0..operands)
        .map(|k| {
            padded
                .iter()
                .map(|p| f32::from_bits(if k == 0 { p.0 } else { p.1 }))
                .collect()
        })
        .collect();
    let ids: Vec<BufferIdentity> = (0..operands).map(|_| BufferIdentity::mint()).collect();

    let mut arena = ExprArena::new();
    let x = arena.push_var(0);
    let y = arena.push_var(1);
    let gathers: Vec<ExprId> = ids
        .iter()
        .map(|&id| {
            let buffer = arena.declare_buffer(BufferDecl {
                id,
                width: WIDTH as u32,
                height: rows as u32,
            });
            arena.push_gather(buffer, x, y)
        })
        .collect();
    let root = build(&mut arena, &gathers);

    let shape = LatticeShape::new([WIDTH as u32, rows as u32]);
    // Buffers in the order the kernel binds them, then the uniform block, then
    // the origin. The optimizing entry may reorder or drop buffers, so its
    // binding comes from the link, not from the declaration order.
    let (jit, mut ctx): (Arc<CompiledKernel>, Vec<*const f32>) = match route {
        Route::Emitted => (
            Arc::new(
                FrameImages::new(None)
                    .profile_extracted(arena.term(root), shape)
                    .expect("the kernel compiles")
                    .code,
            ),
            lanes.iter().map(|lane| lane.as_ptr()).collect(),
        ),
        Route::Optimized => {
            let linked = jit_cache::compile(&Kernel::from_parts(arena, root), shape)
                .expect("the optimized kernel compiles");
            let slots = linked
                .buffers
                .iter()
                .map(|decl| {
                    let k = ids
                        .iter()
                        .position(|&id| id == decl.id)
                        .expect("the link names a buffer this kernel declared");
                    lanes[k].as_ptr()
                })
                .collect();
            (linked.kernel, slots)
        }
    };
    let origin = [0.0f32, 0.0];
    let no_uniforms: [f32; 0] = [];
    ctx.push(no_uniforms.as_ptr());
    ctx.push(origin.as_ptr());

    let mut out = vec![f32::NAN; rows * WIDTH];
    // SAFETY: each buffer holds `rows * WIDTH` samples and is read at the
    // lattice's own positions; the uniform block is never read (none is
    // declared); the origin is two floats; `out` holds `rows * WIDTH` with
    // pitch `WIDTH`.
    unsafe { jit.call(ctx.as_ptr(), out.as_mut_ptr()) };
    out.truncate(inputs.len());
    out.into_iter().map(f32::to_bits).collect()
}

/// Every route's output must equal the integer oracle's bits for every input.
pub fn check(
    name: &str,
    operands: usize,
    build: impl Fn(&mut ExprArena, &[ExprId]) -> ExprId,
    inputs: &[(u32, u32)],
    oracle: impl Fn(u32, u32) -> u32,
) {
    for route in ROUTES {
        let got = evaluate(route, operands, &build, inputs);
        for (&(x, y), got) in inputs.iter().zip(got) {
            let want = oracle(x, y);
            assert_eq!(
                got, want,
                "{name} on {route:?}: x={x:#010x}, y={y:#010x}: got {got:#010x}, want {want:#010x}",
            );
        }
    }
}

/// A binary op over operands 0 and 1, reinterpreting real buffer reads as words
/// when `op` operates in the integer/bitwise domain.
pub fn binary(op: OpKind) -> impl Fn(&mut ExprArena, &[ExprId]) -> ExprId + Copy {
    move |arena, ops| {
        let needs_int = matches!(
            op.signature(),
            crate::ir::Signature::Bitwise
                | crate::ir::Signature::Fixed {
                    params: &[crate::ir::Sort::Int, crate::ir::Sort::Int],
                    ..
                }
        );
        if needs_int {
            let a = arena.push_unary(OpKind::Bits, ops[0]);
            let b = arena.push_unary(OpKind::Bits, ops[1]);
            arena.push_binary(op, a, b)
        } else {
            arena.push_binary(op, ops[0], ops[1])
        }
    }
}

/// Operand 0 shifted by the `Const` `count`, as the arena spells it.
pub fn shift_by(op: OpKind, count: u32) -> impl Fn(&mut ExprArena, &[ExprId]) -> ExprId + Copy {
    move |arena, ops| {
        let word = arena.push_unary(OpKind::Bits, ops[0]);
        let c = arena.push_const(count as f32);
        arena.push_binary(op, word, c)
    }
}

/// xorshift64: a fixed sequence, so every run checks the same inputs.
pub fn xorshift(state: &mut u64) -> u32 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    (*state >> 32) as u32
}

pub const SEED: u64 = 0x9e37_79b9_7f4a_7c15;
pub const SAMPLES: usize = 512;

/// Every kind of pattern a lane can hold, including the ones a *number* would
/// not survive a round trip through: both NaN signs, both infinities, `-0.0`,
/// all-ones, a denormal, and the bit patterns `expand_exp2`/`expand_log2`
/// build their exponent fields from.
pub fn every_kind_of_pattern() -> Vec<(u32, u32)> {
    const SPECIALS: &[u32] = &[
        0x0000_0000,
        0x8000_0000,
        0x3F80_0000,
        0xBF80_0000,
        0x7F80_0000,
        0xFF80_0000,
        0x7FC0_0000,
        0xFFC0_0000,
        0xFFFF_FFFF,
        0x0000_0001,
        0x007F_FFFF,
        0x7F7F_FFFF,
        127,
        23,
    ];
    let mut inputs: Vec<(u32, u32)> = SPECIALS.iter().map(|&b| (b, 0)).collect();
    let mut state = SEED;
    for _ in 0..SAMPLES {
        inputs.push((xorshift(&mut state), 0));
    }
    inputs
}
