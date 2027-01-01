//! A rectangular contraction using only existing IR. A and B are stored
//! in strips of eight rows, four columns per little-endian word.
use crate::codegen::jit_cache;
use crate::ir::arena::{BufferDecl, BufferIdentity};
use crate::ir::{
    Contraction,
    contraction::{Blocks, Boolean, Gf2},
};

#[test]
fn rectangular_gf2_and_boolean_products() {
    // A 24x40 times B 40x68. Seventeen output words exercise the SIMD tail.
    const M: usize = 24;
    const K: usize = 40;
    const N: usize = 68;
    let decl = |m: usize, n: usize| BufferDecl {
        id: BufferIdentity::mint(),
        width: (n / 4) as u32,
        height: (m / 8) as u32,
    };
    let a = decl(M, K);
    let b = decl(K, N);
    let mut seed = 513u32;
    let mut data = |len: usize| {
        (0..len)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                f32::from_bits(seed & seed.rotate_left(9))
            })
            .collect::<Vec<_>>()
    };
    let left = data(M * K / 32);
    let right = data(K * N / 32);
    let bit = |v: &[f32], width: usize, i: usize, j: usize| {
        (v[(i / 8) * (width / 4) + j / 4].to_bits() >> (8 * (j % 4) + i % 8)) & 1
    };
    for parity in [true, false] {
        let product = if parity {
            Contraction::<Blocks<Gf2>>::from_strips(a, b)
                .unwrap()
                .canonical()
                .clone()
        } else {
            Contraction::<Blocks<Boolean>>::from_strips(a, b)
                .unwrap()
                .canonical()
                .clone()
        };
        let shape = LatticeShape::new([(N / 4) as u32, (M / 8) as u32]);
        let linked = jit_cache::compile(&product, shape).unwrap();
        let mut ctx: Vec<_> = linked
            .buffers
            .iter()
            .map(|d| {
                if d.id == a.id {
                    left.as_ptr()
                } else {
                    assert_eq!(d.id, b.id);
                    right.as_ptr()
                }
            })
            .collect();
        let origin = [0f32; 2];
        ctx.extend([origin.as_ptr(), origin.as_ptr()]);
        let mut out = vec![0f32; M * N / 32];
        // SAFETY: complete input strips, no uniforms, two origin values, and
        // exactly M/8 rows of N/4 output words with matching pitch.
        unsafe {
            linked.kernel.call(ctx.as_ptr(), out.as_mut_ptr(), N / 4);
        }
        for i in 0..M {
            for j in 0..N {
                let count: u32 = (0..K)
                    .map(|k| bit(&left, K, i, k) & bit(&right, N, k, j))
                    .sum();
                assert_eq!(
                    bit(&out, N, i, j),
                    if parity {
                        count % 2
                    } else {
                        u32::from(count != 0)
                    },
                    "{i},{j} parity={parity}"
                );
            }
        }
    }
}

use crate::ir::{
    Bits, Cost, Int, Kernel, LatticeShape,
    contraction::{Algebra, MinPlus, Real, Wrapping},
};

fn check_point<A: Algebra>(product: &Contraction<A>, expected: u32) {
    assert_eq!(product.shape(), LatticeShape::POINT);
    let linked = jit_cache::compile(product.canonical(), product.shape()).unwrap();
    assert!(linked.buffers.is_empty() && linked.uniforms.is_empty());
    let origin = [0f32; 2];
    let ctx = [origin.as_ptr(), origin.as_ptr()];
    let mut out = [0f32];
    // SAFETY: no parameters, two origin values, exactly one output.
    unsafe {
        linked.kernel.call(ctx.as_ptr(), out.as_mut_ptr(), 1);
    }
    assert_eq!(out[0].to_bits(), expected);
}

#[test]
fn nested_binders_and_odd_extents_compile_through_the_fold_pipeline() {
    let p = Contraction::<Wrapping>::contract(
        crate::ir::contraction::Domain {
            shape: LatticeShape::POINT,
            inner: 19,
        },
        |k| {
            Int::sum_over(0..3, |j| {
                k.trunc_to_int().int().add(&j.trunc_to_int().int())
            })
        },
        |k| k.trunc_to_int().int().mul(&Int::constant(-5)),
    );
    let expected: i32 = (0..19).map(|k| (3 * k + 3) * (-5 * k)).sum();
    check_point(&p, expected as u32);
}

#[test]
fn algebra_controls_multiply_and_identity() {
    let p = Contraction::<Real>::matmul([1, 11, 1], |_, k| k.clone(), |_, _| Kernel::constant(2.0));
    check_point(&p, 110f32.to_bits());
    let empty = Contraction::<MinPlus>::contract(
        crate::ir::contraction::Domain {
            shape: LatticeShape::POINT,
            inner: 0,
        },
        |_| unreachable!(),
        |_| unreachable!(),
    );
    check_point(&empty, u32::MAX);
    let min = Contraction::<MinPlus>::contract(
        crate::ir::contraction::Domain {
            shape: LatticeShape::POINT,
            inner: 11,
        },
        |k| k.trunc_to_int().cost(),
        |_| Cost::constant(u32::MAX - 2),
    );
    check_point(&min, u32::MAX - 2);
    let operand = |_: &Kernel| Bits::constant(0xa51d_73ab);
    check_point(
        &Contraction::<Gf2>::contract(
            crate::ir::contraction::Domain {
                shape: LatticeShape::POINT,
                inner: 18,
            },
            operand,
            operand,
        ),
        0,
    );
    check_point(
        &Contraction::<Boolean>::contract(
            crate::ir::contraction::Domain {
                shape: LatticeShape::POINT,
                inner: 18,
            },
            operand,
            operand,
        ),
        0xa51d_73ab,
    );
}

#[test]
fn strip_constructor_rejects_mismatched_self_alias() {
    let a = BufferDecl {
        id: BufferIdentity::mint(),
        width: 3,
        height: 1,
    };
    assert!(Contraction::<Blocks<Gf2>>::from_strips(a, a).is_none());
}

#[test]
fn procedural_matmul_composes_without_a_buffer() {
    let a = Contraction::<Wrapping>::matmul(
        [2, 3, 5],
        |row, k| row.mul(&Kernel::constant(3.)).add(k).trunc_to_int().int(),
        |k, col| k.add(col).trunc_to_int().int(),
    );
    let b = Contraction::<Wrapping>::matmul(
        [2, 5, 3],
        |row, k| a.at(row, k),
        |k, col| k.add(col).trunc_to_int().int(),
    );
    let linked = jit_cache::compile(b.canonical(), b.shape()).unwrap();
    assert!(linked.buffers.is_empty() && linked.uniforms.is_empty());
    let origin = [0f32; 2];
    let ctx = [origin.as_ptr(), origin.as_ptr()];
    let mut out = [0f32; 6];
    // SAFETY: no parameters, two origin values, two rows of three words.
    unsafe {
        linked.kernel.call(ctx.as_ptr(), out.as_mut_ptr(), 3);
    }
    for i in 0..2 {
        for j in 0..3 {
            let expected: usize = (0..5)
                .map(|k| {
                    let left: usize = (0..3).map(|l| (3 * i + l) * (l + k)).sum();
                    left * (k + j)
                })
                .sum();
            assert_eq!(out[i * 3 + j].to_bits(), expected as u32);
        }
    }
}

#[test]
fn byte_dot_product_contractions_match_exact_arithmetic() {
    use crate::ir::contraction::{Domain, DotSigned, DotUnsigned, DotUnsignedSigned};
    use crate::ir::{Bits, Kernel, LatticeShape};

    let a_word: u32 = 0xFF80_7F01;
    let b_word: u32 = 0xFE81_80FF;
    let inner = 7u32;

    let domain = Domain {
        shape: LatticeShape::POINT,
        inner,
    };
    let lhs = |_: &Kernel| Bits::constant(a_word);
    let rhs = |_: &Kernel| Bits::constant(b_word);

    fn run<A: crate::ir::contraction::Algebra>(c: &Contraction<A>) -> i32 {
        let linked = jit_cache::compile(c.canonical(), c.shape()).unwrap();
        let origin = [0f32; 2];
        let ctx = [origin.as_ptr(), origin.as_ptr()];
        let mut out = [0f32; 1];
        // SAFETY: no parameters, two origin values, 1x1 point output.
        unsafe {
            linked.kernel.call(ctx.as_ptr(), out.as_mut_ptr(), 1);
        }
        out[0].to_bits() as i32
    }

    let signed_term: i32 = a_word
        .to_le_bytes()
        .into_iter()
        .zip(b_word.to_le_bytes())
        .map(|(a, b)| i32::from(a as i8) * i32::from(b as i8))
        .sum();
    let unsigned_term: i32 = a_word
        .to_le_bytes()
        .into_iter()
        .zip(b_word.to_le_bytes())
        .map(|(a, b)| i32::from(a) * i32::from(b))
        .sum();
    let mixed_term: i32 = a_word
        .to_le_bytes()
        .into_iter()
        .zip(b_word.to_le_bytes())
        .map(|(a, b)| i32::from(a) * i32::from(b as i8))
        .sum();

    assert_eq!(
        run(&Contraction::<DotSigned>::contract(domain, lhs, rhs)),
        signed_term.wrapping_mul(inner as i32)
    );
    assert_eq!(
        run(&Contraction::<DotUnsigned>::contract(domain, lhs, rhs)),
        unsigned_term.wrapping_mul(inner as i32)
    );
    assert_eq!(
        run(&Contraction::<DotUnsignedSigned>::contract(
            domain, lhs, rhs
        )),
        mixed_term.wrapping_mul(inner as i32)
    );
}

#[test]
fn packed_bytes_matmul_handles_arbitrary_odd_shapes_for_all_three_algebras() {
    use crate::ir::contraction::{DotSigned, DotUnsigned, DotUnsignedSigned};

    // Odd/prime dimensions (13 × 17 packed words = 68 bytes inner dim × 19 cols)
    // exercise both SIMD width tails and contraction group epilogues.
    const M: usize = 13;
    const K: usize = 17;
    const N: usize = 19;

    let a = BufferDecl {
        id: BufferIdentity::mint(),
        width: K as u32,
        height: M as u32,
    };
    let b = BufferDecl {
        id: BufferIdentity::mint(),
        width: N as u32,
        height: K as u32,
    };
    let mut seed = 0x517cc1b7u32;
    let mut fill = |len: usize| -> Vec<f32> {
        (0..len)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                f32::from_bits(seed)
            })
            .collect()
    };
    let left = fill(M * K);
    let right = fill(K * N);

    fn run_buf<A>(
        c: &Contraction<A>,
        a: BufferDecl,
        b: BufferDecl,
        left: &[f32],
        right: &[f32],
    ) -> Vec<i32>
    where
        A: crate::ir::contraction::Algebra,
    {
        let linked = jit_cache::compile(c.canonical(), c.shape()).unwrap();
        let mut ctx: Vec<_> = linked
            .buffers
            .iter()
            .map(|d| {
                if d.id == a.id {
                    left.as_ptr()
                } else {
                    assert_eq!(d.id, b.id);
                    right.as_ptr()
                }
            })
            .collect();
        let origin = [0f32; 2];
        ctx.extend([origin.as_ptr(), origin.as_ptr()]);
        let mut out = vec![0f32; M * N];
        // SAFETY: complete input buffers, no uniforms, two origin values, M rows of N words.
        unsafe {
            linked.kernel.call(ctx.as_ptr(), out.as_mut_ptr(), N);
        }
        out.into_iter().map(|v| v.to_bits() as i32).collect()
    }

    let got_s = run_buf(
        &Contraction::<DotSigned>::packed_bytes(a, b).unwrap(),
        a,
        b,
        &left,
        &right,
    );
    let got_u = run_buf(
        &Contraction::<DotUnsigned>::packed_bytes(a, b).unwrap(),
        a,
        b,
        &left,
        &right,
    );
    let got_us = run_buf(
        &Contraction::<DotUnsignedSigned>::packed_bytes(a, b).unwrap(),
        a,
        b,
        &left,
        &right,
    );

    for i in 0..M {
        for j in 0..N {
            let (mut exp_s, mut exp_u, mut exp_us) = (0i32, 0i32, 0i32);
            for k in 0..K {
                let aw = left[i * K + k].to_bits().to_le_bytes();
                let bw = right[k * N + j].to_bits().to_le_bytes();
                for lane in 0..4 {
                    exp_s =
                        exp_s.wrapping_add(i32::from(aw[lane] as i8) * i32::from(bw[lane] as i8));
                    exp_u = exp_u.wrapping_add(i32::from(aw[lane]) * i32::from(bw[lane]));
                    exp_us = exp_us.wrapping_add(i32::from(aw[lane]) * i32::from(bw[lane] as i8));
                }
            }
            assert_eq!(got_s[i * N + j], exp_s, "DotSigned at ({i},{j})");
            assert_eq!(got_u[i * N + j], exp_u, "DotUnsigned at ({i},{j})");
            assert_eq!(got_us[i * N + j], exp_us, "DotUnsignedSigned at ({i},{j})");
        }
    }
}

#[test]
fn real_matmul_lowers_to_2d_outer_product_tile_and_matches_oracle() {
    const M: usize = 16;
    const K: usize = 64;
    const N: usize = 64;
    const PITCH: usize = N + 3;

    let a_decl = BufferDecl {
        id: BufferIdentity::mint(),
        width: K as u32,
        height: M as u32,
    };
    let b_decl = BufferDecl {
        id: BufferIdentity::mint(),
        width: N as u32,
        height: K as u32,
    };
    let read = |buf: BufferDecl, x: &Kernel, y: &Kernel| {
        let mut arena = crate::ir::ExprArena::new();
        let id = arena.declare_buffer(buf);
        let x = arena.splice_term(x.term());
        let y = arena.splice_term(y.term());
        let g = arena.push_gather(id, x, y);
        Kernel::from_parts(arena, g)
    };
    let product = Contraction::<Real>::matmul(
        [M as u32, K as u32, N as u32],
        |row, k| read(a_decl, k, row),
        |k, col| read(b_decl, col, k),
    );
    let selected = crate::search::runtime::optimize_columns(
        product.canonical().term(),
        product.shape(),
        core::num::NonZeroU32::new(4).unwrap(),
    )
    .unwrap();
    let fold = selected.product.unwrap_or_else(|| {
        panic!(
            "matmul must select a tiled fold; got term: {}",
            selected.term.0.display(selected.term.1)
        )
    });
    assert!(
        fold.axis_factor(0) > 1 && fold.axis_factor(1) > 1,
        "matmul must select a 2-D outer-product tile (row x col), got {:?}",
        fold.axes()
    );
    let (arena, root) = selected.term.as_ref();
    assert!(
        arena
            .at(*root)
            .descendants()
            .any(|n| n.kind() == crate::ir::OpKind::MulAdd),
        "matmul fold step must fuse Add(Mul(a, b), acc) into MulAdd(a, b, acc): {}",
        arena.display(*root)
    );

    let linked = jit_cache::compile(product.canonical(), product.shape()).unwrap();
    // Exact small integers so f32 FMA and scalar sum agree bit-for-bit.
    let left: Vec<f32> = (0..M * K)
        .map(|idx| ((idx * 7 + 3) % 11) as f32 - 5.0)
        .collect();
    let right: Vec<f32> = (0..K * N)
        .map(|idx| ((idx * 5 + 1) % 9) as f32 - 4.0)
        .collect();
    let mut ctx: Vec<_> = linked
        .buffers
        .iter()
        .map(|d| {
            if d.id == a_decl.id {
                left.as_ptr()
            } else {
                assert_eq!(d.id, b_decl.id);
                right.as_ptr()
            }
        })
        .collect();
    let origin = [0f32; 2];
    ctx.extend([origin.as_ptr(), origin.as_ptr()]);
    let mut out = vec![-999.0f32; M * PITCH];
    // SAFETY: input buffers, origin, and pitched output outlive the call.
    unsafe {
        linked.kernel.call(ctx.as_ptr(), out.as_mut_ptr(), PITCH);
    }
    for i in 0..M {
        for j in 0..PITCH {
            if j >= N {
                assert_eq!(out[i * PITCH + j], -999.0, "padding clobbered at ({i},{j})");
                continue;
            }
            let expected: f32 = (0..K).map(|k| left[i * K + k] * right[k * N + j]).sum();
            assert_eq!(
                out[i * PITCH + j].to_bits(),
                expected.to_bits(),
                "matmul mismatch at ({i},{j}): got {} expected {expected}",
                out[i * PITCH + j]
            );
        }
    }
}

#[test]
fn non_associative_fold_over_horner_and_porter_duff_match_oracle() {
    use crate::codegen::jit_cache;
    use crate::ir::{Kernel, LatticeShape};

    const W: usize = 16;
    const H: usize = 4;
    let shape = LatticeShape::new([W as u32, H as u32]);

    // 1. Horner's rule: p(x, y) = foldl (|acc, k| acc * (x * 0.0625) + (k + 1) + y * 0.125) 0.0 [0..12)
    // Non-associative in `acc`, and fuses `acc * t + c` into `MulAdd`.
    let horner = Kernel::fold_over(&Kernel::constant(0.0), 0..12, |k, acc| {
        let t = Kernel::x().mul(&Kernel::constant(0.0625));
        let coeff = k
            .add(&Kernel::constant(1.0))
            .add(&Kernel::y().mul(&Kernel::constant(0.125)));
        acc.mul(&t).add(&coeff)
    });
    let linked = jit_cache::compile(&horner, shape).expect("compile horner fold_over");
    let origin = [0.0f32; 2];
    let ctx = [origin.as_ptr(), origin.as_ptr()];
    let mut out = vec![0.0f32; W * H];
    // SAFETY: origin and out live for the duration of the call.
    unsafe {
        linked.kernel.call(ctx.as_ptr(), out.as_mut_ptr(), W);
    }
    for row in 0..H {
        for col in 0..W {
            let x = col as f32;
            let y = row as f32;
            let t = x * 0.0625;
            let mut acc = 0.0f32;
            for k in 0..12 {
                let coeff = (k as f32 + 1.0) + y * 0.125;
                acc = acc.mul_add(t, coeff);
            }
            let got = out[row * W + col];
            assert!(
                (got - acc).abs() <= 1e-3 * acc.abs().max(1.0),
                "horner mismatch at ({row},{col}): got {got}, expected {acc}"
            );
        }
    }

    // 2. Porter-Duff over compositing: acc = c_k + (1 - a_k) * acc over 32 layers.
    let composited = Kernel::fold_over(&Kernel::constant(0.0), 0..32, |k, acc| {
        let alpha = k
            .add(&Kernel::constant(1.0))
            .mul(&Kernel::constant(0.02))
            .add(&Kernel::y().mul(&Kernel::constant(0.01)));
        let color = Kernel::x()
            .mul(&Kernel::constant(0.03))
            .add(&k.mul(&Kernel::constant(0.01)));
        let one_minus_a = Kernel::constant(1.0).sub(&alpha);
        color.add(&one_minus_a.mul(acc))
    });
    let linked = jit_cache::compile(&composited, shape).expect("compile porter-duff fold_over");
    let mut out = vec![0.0f32; W * H];
    // SAFETY: origin and out live for the duration of the call.
    unsafe {
        linked.kernel.call(ctx.as_ptr(), out.as_mut_ptr(), W);
    }
    for row in 0..H {
        for col in 0..W {
            let x = col as f32;
            let y = row as f32;
            let mut acc = 0.0f32;
            for k in 0..32 {
                let alpha = (k as f32 + 1.0) * 0.02 + y * 0.01;
                let color = x * 0.03 + (k as f32) * 0.01;
                acc = (1.0 - alpha).mul_add(acc, color);
            }
            let got = out[row * W + col];
            assert!(
                (got - acc).abs() <= 1e-4,
                "porter-duff mismatch at ({row},{col}): got {got}, expected {acc}"
            );
        }
    }
}

#[test]
fn word_domain_contractions_match_exact_semiring_arithmetic() {
    use crate::ir::contraction::{DotSigned, DotUnsigned, DotUnsignedSigned};

    const M: usize = 16;
    const K: usize = 32;
    const N: usize = 32;
    const PITCH: usize = N + 3;

    let a_decl = BufferDecl {
        id: BufferIdentity::mint(),
        width: K as u32,
        height: M as u32,
    };
    let b_decl = BufferDecl {
        id: BufferIdentity::mint(),
        width: N as u32,
        height: K as u32,
    };
    let read_bits = |buf: BufferDecl, x: &Kernel, y: &Kernel| {
        let mut arena = crate::ir::ExprArena::new();
        let id = arena.declare_buffer(buf);
        let x = arena.splice_term(x.term());
        let y = arena.splice_term(y.term());
        let g = arena.push_gather(id, x, y);
        Kernel::from_parts(arena, g).bits()
    };

    let mut seed = 0x9e37_79b9u32;
    let mut fill_u32 = |len: usize| -> Vec<f32> {
        (0..len)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                f32::from_bits(seed)
            })
            .collect()
    };
    let left = fill_u32(M * K);
    let right = fill_u32(K * N);

    let run = |kernel: &Kernel, shape: LatticeShape| -> Vec<u32> {
        let linked = jit_cache::compile(kernel, shape).unwrap();
        let mut ctx: Vec<_> = linked
            .buffers
            .iter()
            .map(|d| {
                if d.id == a_decl.id {
                    left.as_ptr()
                } else {
                    assert_eq!(d.id, b_decl.id);
                    right.as_ptr()
                }
            })
            .collect();
        let origin = [0f32; 2];
        ctx.extend([origin.as_ptr(), origin.as_ptr()]);
        let sentinel = f32::from_bits(0xDEAD_BEEF);
        let mut out = vec![sentinel; M * PITCH];
        // SAFETY: buffers, origin, and pitched output outlive the call.
        unsafe {
            linked.kernel.call(ctx.as_ptr(), out.as_mut_ptr(), PITCH);
        }
        let mut res = Vec::with_capacity(M * N);
        for i in 0..M {
            for j in 0..PITCH {
                if j >= N {
                    assert_eq!(out[i * PITCH + j].to_bits(), 0xDEAD_BEEF);
                } else {
                    res.push(out[i * PITCH + j].to_bits());
                }
            }
        }
        res
    };

    let min_plus = Contraction::<MinPlus>::matmul(
        [M as u32, K as u32, N as u32],
        |row, k| read_bits(a_decl, k, row).cost(),
        |k, col| read_bits(b_decl, col, k).cost(),
    );
    let boolean = Contraction::<Boolean>::matmul(
        [M as u32, K as u32, N as u32],
        |row, k| read_bits(a_decl, k, row),
        |k, col| read_bits(b_decl, col, k),
    );
    let gf2 = Contraction::<Gf2>::word_planes(a_decl, b_decl).unwrap();
    let dot_s = Contraction::<DotSigned>::packed_bytes(a_decl, b_decl).unwrap();
    let dot_u = Contraction::<DotUnsigned>::packed_bytes(a_decl, b_decl).unwrap();
    let dot_us = Contraction::<DotUnsignedSigned>::packed_bytes(a_decl, b_decl).unwrap();

    let got_min = run(min_plus.canonical(), min_plus.shape());
    let got_bool = run(boolean.canonical(), boolean.shape());
    let got_gf2 = run(gf2.canonical(), gf2.shape());
    let got_s = run(dot_s.canonical(), dot_s.shape());
    let got_u = run(dot_u.canonical(), dot_u.shape());
    let got_us = run(dot_us.canonical(), dot_us.shape());

    for i in 0..M {
        for j in 0..N {
            let mut exp_min = u32::MAX;
            let mut exp_bool = 0u32;
            let mut exp_gf2 = 0u32;
            let (mut exp_s, mut exp_u, mut exp_us) = (0i32, 0i32, 0i32);
            for k in 0..K {
                let aw = left[i * K + k].to_bits();
                let bw = right[k * N + j].to_bits();
                exp_min = exp_min.min(aw.saturating_add(bw));
                exp_bool |= aw & bw;
                exp_gf2 ^= aw & bw;
                let ab = aw.to_le_bytes();
                let bb = bw.to_le_bytes();
                for lane in 0..4 {
                    exp_s =
                        exp_s.wrapping_add(i32::from(ab[lane] as i8) * i32::from(bb[lane] as i8));
                    exp_u = exp_u.wrapping_add(i32::from(ab[lane]) * i32::from(bb[lane]));
                    exp_us = exp_us.wrapping_add(i32::from(ab[lane]) * i32::from(bb[lane] as i8));
                }
            }
            let idx = i * N + j;
            assert_eq!(got_min[idx], exp_min, "MinPlus at ({i},{j})");
            assert_eq!(got_bool[idx], exp_bool, "Boolean at ({i},{j})");
            assert_eq!(got_gf2[idx], exp_gf2, "Gf2 at ({i},{j})");
            assert_eq!(got_s[idx], exp_s as u32, "DotSigned at ({i},{j})");
            assert_eq!(got_u[idx], exp_u as u32, "DotUnsigned at ({i},{j})");
            assert_eq!(got_us[idx], exp_us as u32, "DotUnsignedSigned at ({i},{j})");
        }
    }
}

#[test]
fn multi_fold_and_guarded_layers_match_reference() {
    const W: usize = 32;
    const H: usize = 8;
    const N_PIECES: usize = 16;

    let table = BufferDecl {
        id: BufferIdentity::mint(),
        width: 1,
        height: N_PIECES as u32,
    };
    let read_coeff = |k: &Kernel| {
        let mut arena = crate::ir::ExprArena::new();
        let id = arena.declare_buffer(table);
        let zero = arena.push_lit(crate::ir::Lit::Real(0.0));
        let idx = arena.splice_term(k.term());
        let g = arena.push_gather(id, zero, idx);
        Kernel::from_parts(arena, g)
    };
    let coeffs: Vec<f32> = (0..N_PIECES).map(|k| (k as f32 + 1.0) * 0.25).collect();

    // Two Loop-Blinn-style layers with per-piece If guards over an index-only table read,
    // combined via a chained fold_over (Porter-Duff style).
    let layer_a = Kernel::sum_over(N_PIECES as u32, |k| {
        let c = read_coeff(k);
        let cond = Kernel::x().add(&Kernel::y()).gt(k);
        let contribution = c.mul(
            &Kernel::x()
                .mul(&Kernel::constant(0.125))
                .add(&Kernel::constant(1.0)),
        );
        cond.select(&contribution, Kernel::constant(0.0))
    });
    let layer_b = Kernel::fold_over(&layer_a, 0..8, |k, acc| {
        let c = read_coeff(k);
        let alpha = c.mul(&Kernel::constant(0.05));
        let one_minus_a = Kernel::constant(1.0).sub(&alpha);
        let shade = Kernel::y().mul(&Kernel::constant(0.0625)).add(&c);
        shade.add(&one_minus_a.mul(acc))
    });

    let shape = LatticeShape::new([W as u32, H as u32]);
    let linked = jit_cache::compile(&layer_b, shape).unwrap();
    let origin = [0f32; 2];
    let ctx = [coeffs.as_ptr(), origin.as_ptr(), origin.as_ptr()];
    let mut out = vec![0.0f32; W * H];
    // SAFETY: coeffs, origin, and out live for the duration of the call.
    unsafe {
        linked.kernel.call(ctx.as_ptr(), out.as_mut_ptr(), W);
    }

    for row in 0..H {
        for col in 0..W {
            let x = col as f32;
            let y = row as f32;
            let mut acc = 0.0f32;
            for (k, &c) in coeffs.iter().enumerate() {
                if x + y > k as f32 {
                    acc += c * (x * 0.125 + 1.0);
                }
            }
            for &c in coeffs.iter().take(8) {
                let alpha = c * 0.05;
                let shade = y * 0.0625 + c;
                acc = (1.0 - alpha).mul_add(acc, shade);
            }
            let got = out[row * W + col];
            assert!(
                (got - acc).abs() <= 1e-3 * acc.abs().max(1.0),
                "multi-fold mismatch at ({row},{col}): got {got}, expected {acc}"
            );
        }
    }
}
