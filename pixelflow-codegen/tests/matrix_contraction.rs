//! A rectangular contraction using only existing IR. A and B are stored
//! in strips of eight rows, four columns per little-endian word.
use pixelflow_codegen::jit_cache;
use pixelflow_ir::arena::{BufferDecl, BufferIdentity};
use pixelflow_ir::{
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
        let linked = if parity {
            jit_cache::compile_contraction(&Contraction::<Blocks<Gf2>>::from_strips(a, b).unwrap())
        } else {
            jit_cache::compile_contraction(
                &Contraction::<Blocks<Boolean>>::from_strips(a, b).unwrap(),
            )
        }
        .unwrap();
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

use pixelflow_ir::{
    Bits, Cost, Int, Kernel, LatticeShape,
    contraction::{Algebra, Group, MinPlus, Real, Wrapping},
};
use pixelflow_search::contraction::Weights;

fn check_point<A: Algebra>(product: &Contraction<A>, expected: u32) {
    assert_eq!(product.shape(), LatticeShape::POINT);
    for group in product.groups() {
        let term = product.lower(group).unwrap();
        let linked = jit_cache::compile(&term, product.shape()).unwrap();
        assert!(linked.buffers.is_empty() && linked.uniforms.is_empty());
        let origin = [0f32; 2];
        let ctx = [origin.as_ptr(), origin.as_ptr()];
        let mut out = [0f32];
        // SAFETY: no parameters, two origin values, exactly one output.
        unsafe {
            linked.kernel.call(ctx.as_ptr(), out.as_mut_ptr(), 1);
        }
        assert_eq!(out[0].to_bits(), expected, "{group:?}");
    }
}

#[test]
fn every_group_handles_remainders_and_nested_binders() {
    let p = Contraction::<Wrapping>::contract(
        pixelflow_ir::contraction::Domain {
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
    assert_eq!(p.groups().count(), 4);
    let expected: i32 = (0..19).map(|k| (3 * k + 3) * (-5 * k)).sum();
    check_point(&p, expected as u32);
}

#[test]
fn algebra_controls_multiply_identity_and_grouping() {
    let p = Contraction::<Real>::matmul([1, 11, 1], |_, k| k.clone(), |_, _| Kernel::constant(2.0));
    assert!(p.lower(Group::Two).is_none());
    check_point(&p, 110f32.to_bits());
    let empty = Contraction::<MinPlus>::contract(
        pixelflow_ir::contraction::Domain {
            shape: LatticeShape::POINT,
            inner: 0,
        },
        |_| unreachable!(),
        |_| unreachable!(),
    );
    check_point(&empty, u32::MAX);
    let min = Contraction::<MinPlus>::contract(
        pixelflow_ir::contraction::Domain {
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
            pixelflow_ir::contraction::Domain {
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
            pixelflow_ir::contraction::Domain {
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
fn vector_pick_responds_to_prices_and_ties_are_stable() {
    let model = pixelflow_codegen::platform_cost_model();
    let p = Contraction::<Wrapping>::matmul(
        [3, 19, 17],
        |y, k| y.add(k).trunc_to_int().int(),
        |k, x| x.mul(k).trunc_to_int().int(),
    );
    let choose = |arithmetic, iteration, node| {
        Weights {
            arithmetic,
            iteration,
            node,
        }
        .select(&p, model, 4.try_into().unwrap())
    };
    assert_eq!(choose(0, 0, 0).group, Group::One);
    assert_eq!(choose(0, 0, 1).group, Group::One);
    let pick = choose(0, 1, 0);
    assert_eq!(pick.group, Group::Eight);
    assert_eq!(pick.score, 3 * 5 * 2);
    assert_eq!(pick.features.iterations, pick.score);
    assert!(pick.features.arithmetic > 0);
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
    let linked = jit_cache::compile_contraction(&b).unwrap();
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
    use pixelflow_ir::contraction::{Domain, DotSigned, DotUnsigned, DotUnsignedSigned};
    use pixelflow_ir::{Bits, Kernel, LatticeShape};

    let a_word: u32 = 0xFF80_7F01;
    let b_word: u32 = 0xFE81_80FF;
    let inner = 7u32;

    let domain = Domain {
        shape: LatticeShape::POINT,
        inner,
    };
    let lhs = |_: &Kernel| Bits::constant(a_word);
    let rhs = |_: &Kernel| Bits::constant(b_word);

    fn run<A: pixelflow_ir::contraction::Algebra>(c: &Contraction<A>) -> i32 {
        let linked = jit_cache::compile_contraction(c).unwrap();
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
    use pixelflow_ir::contraction::{DotSigned, DotUnsigned, DotUnsignedSigned};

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
        A: pixelflow_ir::contraction::Algebra,
    {
        let linked = jit_cache::compile_contraction(c).unwrap();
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
