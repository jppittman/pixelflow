//! Live native JIT execution tests for the pre-platform ISA ops:
//! `OpKind::NegMulAdd` (`NegFmaFusion`), `LaneOp::BitAndNot` / `BitOrNot`,
//! and `ScheduledOp::LoadContiguous` (plus fallback soundness).
#![cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]

use pixelflow_codegen::emit::CompiledKernel;
use pixelflow_codegen::jit_cache::FrameImages;
use pixelflow_ir::arena::{BufferDecl, BufferIdentity, ExprArena, ExprId};
use pixelflow_ir::{Kernel, LatticeShape, Lit, Monoid, OpKind, Uniform};

fn eval_point(jit: &CompiledKernel, x: f32, y: f32, block: &[f32]) -> f32 {
    let mut out = [0.0f32; 1];
    let origin = [x, y];
    let ctx: [*const f32; 2] = [block.as_ptr(), origin.as_ptr()];
    // SAFETY: `ctx[0]` is the uniform block, `ctx[1]` is the origin block,
    // and `out` holds one sample for `LatticeShape::POINT`.
    unsafe {
        jit.call(ctx.as_ptr(), out.as_mut_ptr(), 1);
    }
    out[0]
}

fn eval_grid(
    jit: &CompiledKernel,
    extent: [usize; 2],
    origin: [f32; 2],
    buffers: &[&[f32]],
    uniforms: &[f32],
) -> Vec<f32> {
    let [w, h] = extent;
    let mut out = vec![f32::NAN; w * h];
    let mut ctx: Vec<*const f32> = buffers.iter().map(|b| b.as_ptr()).collect();
    ctx.push(uniforms.as_ptr());
    ctx.push(origin.as_ptr());
    // SAFETY: `ctx` matches the compiled kernel's buffer/uniform/origin directory
    // and `out` has `w * h` elements with pitch `w`.
    unsafe {
        jit.call(ctx.as_ptr(), out.as_mut_ptr(), w);
    }
    out
}

fn arg_leaf(a: &mut ExprArena) -> ExprId {
    let slot = a.declare_uniform(Uniform::new(0.0).decl());
    a.push_uniform(slot)
}

fn fused_neg(a: f32, b: f32, c: f32) -> f32 {
    (-a).mul_add(b, c)
}

fn decomposed_neg(a: f32, b: f32, c: f32) -> f32 {
    c - core::hint::black_box(a * b)
}

const A: f32 = 1.000_000_1;
const B: f32 = 4097.0;
const C: f32 = 4097.0;
const HALF_A: f32 = 0.500_000_06;
const HALF_B: f32 = 2048.5;

fn assert_bits(tag: &str, got: f32, want: f32) {
    assert_eq!(
        got.to_bits(),
        want.to_bits(),
        "{tag}: got {got} ({:#010x}), want {want} ({:#010x})",
        got.to_bits(),
        want.to_bits()
    );
}

#[test]
fn neg_mul_add_rounds_once_unspilled_and_spilled() {
    assert_ne!(
        fused_neg(A, B, C).to_bits(),
        decomposed_neg(A, B, C).to_bits(),
        "test inputs must separate single rounding from two roundings"
    );
    assert_eq!(
        OpKind::NegMulAdd.eval_ternary(Lit::Real(A), Lit::Real(B), Lit::Real(C)),
        Some(Lit::Real(fused_neg(A, B, C)))
    );

    // 1. Unspilled `NegMulAdd(X, Y, U)`.
    let mut a = ExprArena::new();
    let x = a.push_var(0);
    let y = a.push_var(1);
    let z = arg_leaf(&mut a);
    let root = a.push_ternary(OpKind::NegMulAdd, x, y, z);

    let result = FrameImages::new(None)
        .profile_extracted(a.term(root), LatticeShape::POINT)
        .expect("compile unspilled NegMulAdd");
    assert_bits(
        "unspilled NegMulAdd",
        eval_point(&result.code, A, B, &[C]),
        fused_neg(A, B, C),
    );

    // 2. Spilled `NegMulAdd` behind a 48-term live wall exceeding every register file.
    const WALL_TERMS: u32 = 48;
    fn chain(a: &mut ExprArena, terms: &[ExprId]) -> ExprId {
        terms[1..]
            .iter()
            .fold(terms[0], |acc, &t| a.push_binary(OpKind::Add, acc, t))
    }

    let mut a = ExprArena::new();
    let x = a.push_var(0);
    let y = a.push_var(1);
    let z = arg_leaf(&mut a);
    let w = arg_leaf(&mut a);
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
    let root = a.push_ternary(OpKind::NegMulAdd, ma, mb, addend);

    let result = FrameImages::new(None)
        .profile_extracted(a.term(root), LatticeShape::POINT)
        .expect("compile spilled NegMulAdd");
    assert_bits(
        "spilled NegMulAdd",
        eval_point(&result.code, HALF_A, HALF_B, &[C, 0.0]),
        fused_neg(A, B, C),
    );
}

#[test]
fn neg_fma_fusion_compiles_sub_mul_to_single_rounding_jit() {
    let u = Uniform::new(0.0);
    let k = u.kernel().sub(&Kernel::x().mul(&Kernel::y()));
    let compiled =
        pixelflow_codegen::jit_cache::compile(&k, LatticeShape::POINT).expect("compile c - x * y");
    let got = eval_point(&compiled.kernel, A, B, &[C]);
    assert_bits("NegFmaFusion end-to-end", got, fused_neg(A, B, C));
}

#[test]
fn mixed_polarity_demand_union_executes_bitornot_bit_exact() {
    let table: Vec<f32> = (0..24).map(|i| 10.0 + i as f32 * 0.5).collect();
    let mut a = ExprArena::new();
    let buf = a.declare_buffer(BufferDecl {
        id: BufferIdentity::mint(),
        width: table.len() as u32,
        height: 1,
    });
    let x = a.push_var(0);
    let zero = a.push_const(0.0);
    let four = a.push_const(4.0);
    let ten = a.push_const(10.0);
    let value = a.push_gather(buf, x, zero);
    // Demand union: `(x < 4) | !(x < 10)` -> `LaneOp::BitOrNot`.
    let c1 = a.push_binary(OpKind::Lt, x, four);
    let c2 = a.push_binary(OpKind::Lt, x, ten);
    let first = a.push_ternary(OpKind::If, c1, value, zero);
    let second = a.push_ternary(OpKind::If, c2, zero, value);
    let root = a.push_binary(OpKind::Add, first, second);

    let result = FrameImages::new(None)
        .profile_extracted(a.term(root), LatticeShape::new([19, 1]))
        .expect("compile BitOrNot demand union");
    let out = eval_grid(&result.code, [19, 1], [0.0, 0.0], &[&table], &[]);
    for col in 0..19 {
        let xf = col as f32;
        let want = if xf < 4.0 || xf >= 10.0 {
            table[col]
        } else {
            0.0
        };
        assert_bits(&format!("col {col}"), out[col], want);
    }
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
    let compiled = pixelflow_codegen::jit_cache::compile(&k, LatticeShape::new([16, 2]))
        .expect("compile product fold with nested false arms");
    let out = eval_grid(&compiled.kernel, extent, [0.0, 0.0], &[], &[]);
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

#[test]
fn gather_boundary_clamping_and_fractional_origin_remain_sound() {
    // 2D 8x3 table evaluated at ragged width 10 and tricky origins (negative,
    // near-integer `1.0.next_down()`, and near right edge) verifying fallback
    // stays exact and never reads out of bounds.
    let (tw, th) = (8usize, 3usize);
    let table: Vec<f32> = (0..(tw * th)).map(|i| (i as f32) * 3.0 + 1.0).collect();
    let mut a = ExprArena::new();
    let buf = a.declare_buffer(BufferDecl {
        id: BufferIdentity::mint(),
        width: tw as u32,
        height: th as u32,
    });
    let x = a.push_var(0);
    let y = a.push_var(1);
    let root = a.push_gather(buf, x, y);

    let result = FrameImages::new(None)
        .profile_extracted(a.term(root), LatticeShape::new([10, 3]))
        .expect("compile 2D gather");

    for origin in [
        [-1.5_f32, -0.5],
        [1.0_f32.next_down(), 0.0],
        [5.0, 1.0],
        [0.0, 0.0],
    ] {
        let out = eval_grid(&result.code, [10, 3], origin, &[&table], &[]);
        for row in 0..3 {
            for col in 0..10 {
                let xf = origin[0] + col as f32;
                let yf = origin[1] + row as f32;
                let xi = xf.floor().clamp(0.0, (tw - 1) as f32) as usize;
                let yi = yf.floor().clamp(0.0, (th - 1) as f32) as usize;
                let want = table[yi * tw + xi];
                assert_bits(
                    &format!("origin={origin:?} ({col},{row})"),
                    out[row * 10 + col],
                    want,
                );
            }
        }
    }
}

#[test]
fn compile_grid_emits_and_executes_load_contiguous_from_kernel() {
    use pixelflow_codegen::isa::Isa;
    use pixelflow_codegen::jit_cache::grid::{Grid, GridInputs, compile_grid};

    let (w, h) = (16usize, 4usize);
    let table: Vec<f32> = (0..(w * h)).map(|i| 10.0 + i as f32 * 0.5).collect();

    let mut a = ExprArena::new();
    let buf = a.declare_buffer(BufferDecl {
        id: BufferIdentity::mint(),
        width: w as u32,
        height: h as u32,
    });
    let x = a.push_var(0);
    let y = a.push_var(1);
    let root = a.push_gather(buf, x, y);
    let kernel = Kernel::from_parts(a, root);
    let shape = LatticeShape::new([w as u32, h as u32]);
    let model = pixelflow_codegen::platform_search_model();

    // Exact integer `[0, 0]` and pixel-center `[0.5, 0.5]` grids must emit
    // contiguous vector loads (no scalar gather on NEON) and execute exact.
    for origin in [[0.0f32, 0.0], [0.5, 0.5]] {
        let linked =
            compile_grid(&kernel, Grid { shape, origin }, model).expect("compile_grid contiguous");

        if pixelflow_codegen::isa::target().isa() == Isa::Neon {
            let (chunks, rest) = linked.kernel.as_bytes().as_chunks::<4>();
            assert!(rest.is_empty());
            let words: Vec<u32> = chunks.iter().map(|&c| u32::from_le_bytes(c)).collect();
            const THREE_REG_MASK: u32 = 0x001F_03FF;
            const LDR_Q_ZERO_MASK: u32 = 0x03FF;
            // Zero scalar `ldr s, [x, w, uxtw #2]` (`0xBC60_5800`) gathers.
            assert!(
                !words
                    .iter()
                    .any(|&word| (word & !THREE_REG_MASK) == 0xBC60_5800),
                "origin={origin:?}: expected contiguous load with zero LdrSIndexed"
            );
            // Present `add x, x, x, lsl #2` (`0x8B00_0800`) + `ldr q, [x]` (`0x3DC0_0000`).
            assert!(
                words
                    .iter()
                    .any(|&word| (word & !THREE_REG_MASK) == 0x8B00_0800),
                "origin={origin:?}: expected AddLsl2 for LoadContiguous"
            );
            assert!(
                words
                    .iter()
                    .any(|&word| (word & !LDR_Q_ZERO_MASK) == 0x3DC0_0000),
                "origin={origin:?}: expected LdrQ for LoadContiguous"
            );
        }

        let mut out = vec![f32::NAN; w * h];
        let tables = [table.as_ptr()];
        unsafe {
            linked.kernel.call(
                GridInputs {
                    tables: tables.as_ptr(),
                    uniforms: core::ptr::null(),
                },
                out.as_mut_ptr(),
                w,
            );
        }
        for i in 0..(w * h) {
            assert_bits(&format!("origin={origin:?} idx={i}"), out[i], table[i]);
        }
    }

    // Clamping or non-exact origins must fall back safely and match the 2D
    // clamped oracle bit-for-bit.
    for origin in [
        [1.0f32, 0.0],
        [0.25, 0.0],
        [-0.5, 0.0],
        [1.0_f32.next_down(), 0.0],
    ] {
        let linked =
            compile_grid(&kernel, Grid { shape, origin }, model).expect("compile_grid fallback");
        let mut out = vec![f32::NAN; w * h];
        let tables = [table.as_ptr()];
        unsafe {
            linked.kernel.call(
                GridInputs {
                    tables: tables.as_ptr(),
                    uniforms: core::ptr::null(),
                },
                out.as_mut_ptr(),
                w,
            );
        }
        for row in 0..h {
            for col in 0..w {
                let xi = (origin[0] + col as f32).floor().clamp(0.0, (w - 1) as f32) as usize;
                let yi = (origin[1] + row as f32).floor().clamp(0.0, (h - 1) as f32) as usize;
                let want = table[yi * w + xi];
                assert_bits(
                    &format!("fallback origin={origin:?} row={row} col={col}"),
                    out[row * w + col],
                    want,
                );
            }
        }
    }
}

#[test]
fn grid_read_keeps_shared_fractional_samples_and_partial_stores() {
    use pixelflow_codegen::jit_cache::grid::{Grid, GridInputs, compile_grid};

    // All tiers have a partial last batch. The padded table can supply its
    // entire vector. The tight one must respect the upper clamp.
    const WIDTH: usize = 17;
    const PITCH: usize = WIDTH + 3;
    const HEIGHT: usize = 2;
    const GUARD: f32 = -1.;
    for len in [WIDTH, 32] {
        let mut a = ExprArena::new();
        let buf = a.declare_buffer(BufferDecl {
            id: BufferIdentity::mint(),
            width: len as u32,
            height: 1,
        });
        let x = a.push_var(0);
        let zero = a.push_const(0.);
        let read = a.push_gather(buf, x, zero);
        let root = a.push_binary(OpKind::Add, read, x);
        let kernel = Kernel::from_parts(a, root);
        let table: Vec<_> = (0..len).map(|i| 4. * i as f32).collect();
        let tables = [table.as_ptr()];
        for x0 in [0., 0.5, 1.5] {
            let grid = Grid {
                shape: LatticeShape::new([WIDTH as u32, HEIGHT as u32]),
                origin: [x0, 0.],
            };
            let linked = compile_grid(&kernel, grid, pixelflow_codegen::platform_search_model())
                .expect("compile a shared grid read");
            let mut out = [GUARD; HEIGHT * PITCH];
            // SAFETY: the single live table matches the declaration, the
            // kernel uses no uniforms, and each output row has PITCH words.
            unsafe {
                linked.kernel.call(
                    GridInputs {
                        tables: tables.as_ptr(),
                        uniforms: core::ptr::null(),
                    },
                    out.as_mut_ptr(),
                    PITCH,
                );
            }
            for row in out.as_chunks::<PITCH>().0 {
                for (i, &value) in row[..WIDTH].iter().enumerate() {
                    let x = i as f32 + x0;
                    let expected = table[(x as usize).min(len - 1)] + x;
                    assert_bits(&format!("len={len} x0={x0} i={i}"), value, expected);
                }
                assert!(row[WIDTH..].iter().all(|&v| v == GUARD));
            }
        }
    }
}
