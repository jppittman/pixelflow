use crate::codegen::{jit_cache, metal::Program};
use crate::ir::{Kernel, LatticeShape, Uniform};

#[test]
fn metal_matches_cpu_at_each_point_after_rebinding() {
    let shape = LatticeShape::new([37, 11]);
    let offset = Uniform::new(3.);
    let x = Kernel::x();
    let y = Kernel::y();
    let slope = x.mul(&x).dx();
    let field = x
        .gt(&y)
        .and(&x.lt(&Kernel::constant(26.)))
        .select(slope.add(&offset.kernel()), &y);
    let sum = Kernel::sum_over(97, |i| x.add(i).min(&y));
    let minimum = Kernel::min_over(17, |i| x.sub(i).abs());
    let inside = Kernel::any_over(9, |i| x.lt(i)).select(&x, &y);
    for kernel in [field, sum, minimum, inside] {
        let cpu = jit_cache::compile(&kernel, shape).unwrap();
        let mut gpu = Program::indices(&kernel, shape).unwrap();
        let mut address = None;
        for value in [3., -5.] {
            if !cpu.uniforms.is_empty() {
                gpu.set(offset, value).unwrap();
            }
            let origin = [0f32; 2];
            let args = [value];
            let context = [args.as_ptr(), origin.as_ptr()];
            let mut expected = vec![0f32; 37 * 11];
            // SAFETY: neither kernel reads a table, at most one uniform
            // precedes the origin, and output covers the compiled grid.
            unsafe { cpu.kernel.call(context.as_ptr(), expected.as_mut_ptr()) }
            let actual = gpu.collapse().unwrap();
            assert_eq!(*address.get_or_insert(actual.as_ptr()), actual.as_ptr());
            for (i, (a, b)) in actual.iter().zip(expected).enumerate() {
                assert_eq!(*a, b, "sample {i}")
            }
        }
    }
}

#[test]
fn refuses_a_mask_as_a_real_output() {
    let mask = Kernel::x().gt(&Kernel::y());
    let Err(error) = Program::indices(&mask, LatticeShape::new([2, 2])) else {
        panic!("accepted a mask as real")
    };
    assert!(error.to_string().contains("expected Real"), "{error}");
}

#[test]
#[ignore = "GPU benchmark comparing wide-lane Metal ISA vs legacy 1-lane shader"]
fn bench_metal_isa_comparison() {
    use crate::lattice::DiscreteManifold;
    const WARM: usize = 10;
    const ITERS: usize = 50;

    let bench_f32 = |name: &str, kernel: &Kernel, shape: LatticeShape| {
        let mut gpu = Program::indices(kernel, shape).unwrap();
        let mut times = Vec::with_capacity(ITERS);
        for i in 0..WARM + ITERS {
            let (_, t) = gpu.profile().unwrap();
            if i >= WARM {
                times.push(t.execution.as_secs_f64() * 1e6);
            }
        }
        times.sort_by(f64::total_cmp);
        eprintln!(
            "BENCH {name:22} median={:8.2} us  min={:8.2} us  p95={:8.2} us",
            times[ITERS / 2],
            times[0],
            times[ITERS * 95 / 100],
        );
    };
    let bench_u32 = |name: &str, kernel: &Kernel, shape: LatticeShape| {
        let mut gpu =
            Program::words(&crate::lattice::backend::sample_centers(kernel), shape).unwrap();
        let mut times = Vec::with_capacity(ITERS);
        for i in 0..WARM + ITERS {
            let (_, t) = gpu.profile().unwrap();
            if i >= WARM {
                times.push(t.execution.as_secs_f64() * 1e6);
            }
        }
        times.sort_by(f64::total_cmp);
        eprintln!(
            "BENCH {name:22} median={:8.2} us  min={:8.2} us  p95={:8.2} us",
            times[ITERS / 2],
            times[0],
            times[ITERS * 95 / 100],
        );
    };

    let x = Kernel::x();
    let y = Kernel::y();

    // 1. 1080p procedural trig/SDF
    let u = x.mul(&Kernel::constant(1.0 / 1920.0));
    let v = y.mul(&Kernel::constant(1.0 / 1080.0));
    let proc_k = u
        .mul(&Kernel::constant(12.0))
        .sin()
        .add(&v.mul(&Kernel::constant(12.0)).cos())
        .add(&u.mul(&u).add(&v.mul(&v)).sqrt());
    bench_f32("procedural_1080p", &proc_k, LatticeShape::new([1920, 1080]));

    // 2. 1080p 2D gather (table 256x256 sampled with 2D warp)
    let tex = DiscreteManifold::new(
        (0..256 * 256).map(|i| (i % 251) as f32 * 0.01).collect(),
        256,
        256,
    );
    let gx = x.mul(&Kernel::constant(0.125)).add(
        &y.mul(&Kernel::constant(0.03))
            .sin()
            .mul(&Kernel::constant(4.0)),
    );
    let gy = y.mul(&Kernel::constant(0.125)).add(
        &x.mul(&Kernel::constant(0.03))
            .cos()
            .mul(&Kernel::constant(4.0)),
    );
    let gather_k = tex.kernel().at([&gx, &gy]);
    bench_f32(
        "gather_2d_1080p",
        &gather_k,
        LatticeShape::new([1920, 1080]),
    );

    // 3. 1080p vertical runs (Y-quantized 8-row band + per-pixel X)
    let cell = y.mul(&Kernel::constant(0.125)).floor();
    let heavy_cell = cell.sin().cos().sin().mul(&Kernel::constant(100.0));
    let runs_k = heavy_cell.add(&x).trunc_to_int().into_kernel();
    bench_u32(
        "vertical_runs_1080p",
        &runs_k,
        LatticeShape::new([1920, 1080]),
    );

    // 4. 128x128 & 256x256 matmul contraction (ProductFold 4x2 tiled on Metal!)
    let a = DiscreteManifold::new(
        (0..128 * 128).map(|i| (i % 13) as f32 * 0.1).collect(),
        128,
        128,
    );
    let b = DiscreteManifold::new(
        (0..128 * 128).map(|i| (i % 17) as f32 * 0.1).collect(),
        128,
        128,
    );
    let mm_k = Kernel::sum_over(128, |k| {
        a.kernel()
            .at([Kernel::from(k), Kernel::from(&y)])
            .mul(&b.kernel().at([Kernel::from(&x), Kernel::from(k)]))
    });
    bench_f32("matmul_128", &mm_k, LatticeShape::new([128, 128]));

    let a2 = DiscreteManifold::new(
        (0..256 * 256).map(|i| (i % 13) as f32 * 0.1).collect(),
        256,
        256,
    );
    let b2 = DiscreteManifold::new(
        (0..256 * 256).map(|i| (i % 17) as f32 * 0.1).collect(),
        256,
        256,
    );
    let mm2_k = Kernel::sum_over(256, |k| {
        a2.kernel()
            .at([Kernel::from(k), Kernel::from(&y)])
            .mul(&b2.kernel().at([Kernel::from(&x), Kernel::from(k)]))
    });
    bench_f32("matmul_256", &mm2_k, LatticeShape::new([256, 256]));
}

#[test]
fn metal_product_fold_matmul_and_native_dot_match_rust() {
    use crate::ir::contraction::{Contraction, DotSigned, DotUnsigned};
    use crate::lattice::DiscreteManifold;

    // 1. 128×128 f32 matmul through ProductFold (4×2 tiled on Metal!)
    let a_data: Vec<f32> = (0..128 * 128).map(|i| ((i % 7) as f32) - 3.0).collect();
    let b_data: Vec<f32> = (0..128 * 128).map(|i| ((i % 5) as f32) - 2.0).collect();
    let a = DiscreteManifold::new(a_data.clone(), 128, 128);
    let b = DiscreteManifold::new(b_data.clone(), 128, 128);
    let x = Kernel::x();
    let y = Kernel::y();
    let mm = Kernel::sum_over(128, |k| {
        a.kernel()
            .at([Kernel::from(k), Kernel::from(&y)])
            .mul(&b.kernel().at([Kernel::from(&x), Kernel::from(k)]))
    });
    let mut gpu = Program::indices(&mm, LatticeShape::new([128, 128])).unwrap();
    let got = gpu.collapse().unwrap();
    for row in [0, 3, 63, 127] {
        for col in [0, 1, 63, 64, 127] {
            let want: f32 = (0..128)
                .map(|k| a_data[row * 128 + k] * b_data[k * 128 + col])
                .sum();
            assert_eq!(got[row * 128 + col], want, "matmul_128 ({col}, {row})");
        }
    }

    // 2. 64×64 signed & unsigned 4-byte Dot contractions (native pf_idot / pf_udot + ProductFold!)
    let pack4 = |v: [u8; 4]| u32::from_le_bytes(v);
    let wa: Vec<u32> = (0..64 * 16)
        .map(|i| pack4([(i % 5) as u8, ((i + 1) % 3) as u8, 2, 1]))
        .collect();
    let wb: Vec<u32> = (0..16 * 64)
        .map(|i| pack4([((i % 4) as i8 - 2) as u8, 1, 3, 2]))
        .collect();
    let da = DiscreteManifold::new(wa.iter().map(|&w| f32::from_bits(w)).collect(), 16, 64);
    let db = DiscreteManifold::new(wb.iter().map(|&w| f32::from_bits(w)).collect(), 64, 16);
    let c_signed = Contraction::<DotSigned>::matmul(
        [64, 16, 64],
        |row, k| da.kernel().at([k, row]).bits(),
        |k, col| db.kernel().at([col, k]).bits(),
    );
    let mut gpu_s = Program::words(
        &crate::lattice::backend::sample_centers(c_signed.canonical()),
        c_signed.shape(),
    )
    .unwrap();
    let got_s = gpu_s.collapse().unwrap();
    for row in [0, 7, 63] {
        for col in [0, 31, 32, 63] {
            let mut acc = 0i32;
            for k in 0..16 {
                let ab = wa[row * 16 + k].to_le_bytes();
                let bb = wb[k * 64 + col].to_le_bytes();
                for lane in 0..4 {
                    acc = acc.wrapping_add(i32::from(ab[lane] as i8) * i32::from(bb[lane] as i8));
                }
            }
            assert_eq!(
                got_s[row * 64 + col],
                acc as u32,
                "dot_signed ({col}, {row})"
            );
        }
    }

    let c_unsigned = Contraction::<DotUnsigned>::matmul(
        [64, 16, 64],
        |row, k| da.kernel().at([k, row]).bits(),
        |k, col| db.kernel().at([col, k]).bits(),
    );
    let mut gpu_u = Program::words(
        &crate::lattice::backend::sample_centers(c_unsigned.canonical()),
        c_unsigned.shape(),
    )
    .unwrap();
    let got_u = gpu_u.collapse().unwrap();
    for row in [0, 7, 63] {
        for col in [0, 31, 32, 63] {
            let mut acc = 0u32;
            for k in 0..16 {
                let ab = wa[row * 16 + k].to_le_bytes();
                let bb = wb[k * 64 + col].to_le_bytes();
                for lane in 0..4 {
                    acc = acc.wrapping_add(u32::from(ab[lane]) * u32::from(bb[lane]));
                }
            }
            assert_eq!(got_u[row * 64 + col], acc, "dot_unsigned ({col}, {row})");
        }
    }
}

#[test]
fn pixel_runs_preserve_coordinates_and_caller_uniforms() {
    let offset = Uniform::new(3.);
    let x = Kernel::x();
    let y = Kernel::y();
    let cell = y.mul(&Kernel::constant(0.125)).floor();
    let field = cell
        .mul(&Kernel::constant(100.))
        .add(&offset.kernel())
        .add(&x)
        .add(&y)
        .trunc_to_int()
        .into_kernel();
    for height in [24, 23] {
        let mut gpu = Program::words(
            &crate::lattice::backend::sample_centers(&field),
            LatticeShape::new([37, height]),
        )
        .unwrap();
        for v in [3u32, 17] {
            gpu.set(offset, v as f32).unwrap();
            let pixels = gpu.collapse().unwrap();
            for y in 0..height {
                for x in 0..37 {
                    assert_eq!(pixels[(y * 37 + x) as usize], (y / 8) * 100 + v + x + y + 1);
                }
            }
        }
    }
}

#[test]
fn an_open_argument_is_refused_by_name_until_it_is_set() {
    static POSE: crate::ir::arena::Parameter = crate::ir::arena::Parameter {
        of: "hero",
        name: "pose",
        admits: crate::ir::arena::Admits::Finite,
        stage: crate::ir::arena::BindingStage::Frame,
    };
    let pose = Uniform::open(&POSE);
    let field = Kernel::x().add(&pose.kernel());
    let mut gpu = Program::indices(&field, LatticeShape::new([2, 1])).unwrap();
    let error = gpu.collapse().expect_err("nobody set pose").to_string();
    assert!(error.contains("`hero.pose`"), "{error}");
    gpu.set(pose, 0.).unwrap();
    assert_eq!(gpu.collapse().unwrap()[..2], [0., 1.]);
}

#[test]
fn metal_native_popcount_and_addsat_match_rust() {
    use crate::ir::{Cost, ExprArena, Lit, OpKind};
    let shape = LatticeShape::new([16, 4]);

    // Mix pixel coordinates into arbitrary 32-bit patterns including overflow
    // territory for `addsat` and varied bit densities for `popcount`.
    let pattern = |a: &mut ExprArena, mult: i32| {
        let x = a.push_var(0);
        let y = a.push_var(1);
        let xi = a.push_unary(OpKind::TruncToInt, x);
        let yi = a.push_unary(OpKind::TruncToInt, y);
        let m = a.push_lit(Lit::Int(mult));
        let xm = a.push_binary(OpKind::IMul, xi, m);
        let k = a.push_lit(Lit::Int(0x4000_0007u32 as i32));
        let ym = a.push_binary(OpKind::IMul, yi, k);
        a.push_binary(OpKind::BitXor, xm, ym)
    };

    // Standalone `Popcount`
    {
        let mut a = ExprArena::new();
        let w = pattern(&mut a, 0x9E37_79B1u32 as i32);
        let root = a.push_unary(OpKind::Popcount, w);
        let kernel = Kernel::from_parts(a, root);
        let mut gpu =
            Program::words(&crate::lattice::backend::sample_centers(&kernel), shape).unwrap();
        let got = gpu.collapse().unwrap();
        for y in 0..4u32 {
            for x in 0..16u32 {
                let w = x.wrapping_mul(0x9E37_79B1) ^ y.wrapping_mul(0x4000_0007);
                assert_eq!(
                    got[(y * 16 + x) as usize],
                    w.count_ones(),
                    "popcount ({x},{y})"
                );
            }
        }
    }

    // Standalone `UAddSat` (exercises both non-saturating and saturating pairs)
    {
        let mut a = ExprArena::new();
        let w1 = pattern(&mut a, 0x2000_0003u32 as i32);
        let w2 = pattern(&mut a, 0x3000_0005u32 as i32);
        let root = a.push_binary(OpKind::UAddSat, w1, w2);
        let kernel = Kernel::from_parts(a, root);
        let mut gpu =
            Program::words(&crate::lattice::backend::sample_centers(&kernel), shape).unwrap();
        let got = gpu.collapse().unwrap();
        for y in 0..4u32 {
            for x in 0..16u32 {
                let a = x.wrapping_mul(0x2000_0003) ^ y.wrapping_mul(0x4000_0007);
                let b = x.wrapping_mul(0x3000_0005) ^ y.wrapping_mul(0x4000_0007);
                assert_eq!(
                    got[(y * 16 + x) as usize],
                    a.saturating_add(b),
                    "addsat ({x},{y})"
                );
            }
        }
    }

    // `Cost::sum_over` fold using native `addsat`
    {
        let x = Kernel::x();
        let y = Kernel::y();
        let sum = Cost::sum_over(0..6, |i| {
            let term = x
                .add(i)
                .add(&y)
                .trunc_to_int()
                .int()
                .mul(&crate::ir::Int::constant(0x1000_0001))
                .bits();
            term.cost()
        });
        let kernel = sum.bits().into_kernel();
        let mut gpu =
            Program::words(&crate::lattice::backend::sample_centers(&kernel), shape).unwrap();
        let got = gpu.collapse().unwrap();
        for y in 0..4u32 {
            for x in 0..16u32 {
                // `sample_centers` samples at pixel centers `(x + 0.5, y + 0.5)`.
                let want = (0..6u32)
                    .map(|i| (x + i + y + 1).wrapping_mul(0x1000_0001))
                    .fold(0u32, u32::saturating_add);
                assert_eq!(got[(y * 16 + x) as usize], want, "Cost::sum_over ({x},{y})");
            }
        }
    }
}

#[test]
fn packed_rows_preserve_word_payloads() {
    use crate::ir::{
        arena::{BufferDecl, BufferIdentity},
        contraction::PackedRows,
    };
    let decl = |height| BufferDecl {
        id: BufferIdentity::mint(),
        width: 1,
        height,
    };
    let shape = PackedRows::new(decl(3), decl(32)).unwrap();
    let mut b = [0; 32];
    b[0] = 0x7fc12345;
    b[31] = 0xffffffff;
    let mut code = Program::packed(shape, [&[1, 1 << 31, 0x80000001], &b]).unwrap();
    assert_eq!(code.collapse().unwrap(), [b[0], b[31], b[0] ^ b[31]]);
}

#[test]
fn shared_packed_rows_rebind_without_capturing_host_slices() {
    use crate::codegen::metal::{Plane, Staged};
    use crate::ir::{
        arena::{BufferDecl, BufferIdentity},
        contraction::PackedRows,
    };
    let left = BufferDecl {
        id: BufferIdentity::mint(),
        width: 1,
        height: 3,
    };
    let right = BufferDecl {
        id: BufferIdentity::mint(),
        width: 1,
        height: 32,
    };
    let mut code = Staged::packed(PackedRows::new(left, right).unwrap()).unwrap();
    let a = Plane::from_words([1, 3], |w| w.copy_from_slice(&[1, 1 << 31, 0x80000001])).unwrap();
    for first in [0x7fc12345, 0x80000000] {
        let b = Plane::from_words([1, 32], |w| {
            w.fill(0);
            w[0] = first;
            w[31] = u32::MAX;
        })
        .unwrap();
        assert_eq!(
            code.collapse(&[(right, &b), (left, &a)]).unwrap(),
            [first, u32::MAX, !first]
        );
    }
}

/// Evaluate a 1-argument kernel at arbitrary `f32` inputs on Metal by feeding
/// inputs from a 1D table indexed by `X`.
fn metal_eval_1d(inputs: &[f32], build: impl FnOnce(Kernel) -> Kernel) -> Vec<f32> {
    use crate::ir::{
        ExprArena,
        arena::{BufferDecl, BufferIdentity},
    };
    let n = u32::try_from(inputs.len()).unwrap();
    let decl = BufferDecl {
        id: BufferIdentity::mint(),
        width: n,
        height: 1,
    };
    let mut a = ExprArena::new();
    let slot = a.declare_buffer(decl);
    let x = a.push_var(0);
    let zero = a.push_const(0.0);
    let loaded = a.push_gather(slot, x, zero);
    let input_k =
        Kernel::from_parts(a, loaded).with_buffer_data(decl.id, std::sync::Arc::from(inputs));
    let kernel = build(input_k);
    let mut gpu = Program::indices(&kernel, LatticeShape::new([n, 1])).unwrap();
    gpu.collapse().unwrap().to_vec()
}

/// Evaluate a 2-argument kernel at arbitrary `(a, b)` pairs on Metal via two 1D tables.
fn metal_eval_2d(pairs: &[(f32, f32)], build: impl FnOnce(Kernel, Kernel) -> Kernel) -> Vec<f32> {
    use crate::ir::{
        ExprArena,
        arena::{BufferDecl, BufferIdentity},
    };
    let n = u32::try_from(pairs.len()).unwrap();
    let xs: Vec<f32> = pairs.iter().map(|&(a, _)| a).collect();
    let ys: Vec<f32> = pairs.iter().map(|&(_, b)| b).collect();
    let decl_a = BufferDecl {
        id: BufferIdentity::mint(),
        width: n,
        height: 1,
    };
    let decl_b = BufferDecl {
        id: BufferIdentity::mint(),
        width: n,
        height: 1,
    };
    let load_table = |decl: BufferDecl, data: Vec<f32>| {
        let mut a = ExprArena::new();
        let slot = a.declare_buffer(decl);
        let x = a.push_var(0);
        let zero = a.push_const(0.0);
        let loaded = a.push_gather(slot, x, zero);
        Kernel::from_parts(a, loaded).with_buffer_data(decl.id, std::sync::Arc::from(data))
    };
    let ka = load_table(decl_a, xs);
    let kb = load_table(decl_b, ys);
    let kernel = build(ka, kb);
    let mut gpu = Program::indices(&kernel, LatticeShape::new([n, 1])).unwrap();
    gpu.collapse().unwrap().to_vec()
}

#[test]
fn metal_native_transcendentals_match_oracle_and_enforce_domains() {
    use crate::ir::passes::TRIG_DOMAIN;

    // 1. sin / cos / tan: accuracy inside domain, strict [-1, 1] range for sin/cos,
    //    and NaN outside |x| < TRIG_DOMAIN (including ±TRIG_DOMAIN, ±inf, NaN).
    let mut trig_inputs: Vec<f32> = vec![
        -1e7,
        -TRIG_DOMAIN,
        -TRIG_DOMAIN.next_down(),
        -1000.0,
        -3.0,
        -1.0,
        -0.25,
        -0.0,
        0.0,
        0.25,
        1.0,
        3.0,
        1000.0,
        TRIG_DOMAIN.next_down(),
        TRIG_DOMAIN,
        1e7,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];
    // Add a dense sweep across [-TRIG_DOMAIN, TRIG_DOMAIN] including quadrant boundaries.
    for i in 0..512u32 {
        let t = (i as f64 + 0.5) / 512.0;
        trig_inputs.push((-(TRIG_DOMAIN as f64) + t * 2.0 * (TRIG_DOMAIN as f64)) as f32);
    }
    for (name, build, oracle, unit_bound) in [
        (
            "sin",
            (|k: Kernel| k.sin()) as fn(Kernel) -> Kernel,
            f32::sin as fn(f32) -> f32,
            true,
        ),
        ("cos", |k| k.cos(), f32::cos, true),
        ("tan", |k| k.tan(), f32::tan, false),
    ] {
        let got = metal_eval_1d(&trig_inputs, build);
        for (&x, &y) in trig_inputs.iter().zip(&got) {
            if x.is_finite() && x.abs() < TRIG_DOMAIN {
                assert!(!y.is_nan(), "metal {name}({x}) was NaN");
                if unit_bound {
                    assert!(y.abs() <= 1.0, "metal {name}({x}) = {y} left [-1, 1]");
                }
                if x.abs() <= 10.0 {
                    let want = oracle(x);
                    assert!(
                        (y - want).abs() <= 1e-4 * want.abs().max(1.0),
                        "metal {name}({x}): got {y}, want {want}"
                    );
                }
            } else {
                assert!(
                    y.is_nan(),
                    "metal {name}({x}) = {y}, expected NaN outside domain"
                );
            }
        }
    }

    // 2. asin / acos: domain |x| <= 1, NaN outside.
    let inv_trig = [
        -2.0,
        -1.001,
        -1.0,
        -0.5,
        0.0,
        0.5,
        1.0,
        1.001,
        2.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];
    for (name, build, oracle) in [
        (
            "asin",
            (|k: Kernel| k.asin()) as fn(Kernel) -> Kernel,
            f32::asin as fn(f32) -> f32,
        ),
        ("acos", |k| k.acos(), f32::acos),
    ] {
        let got = metal_eval_1d(&inv_trig, build);
        for (&x, &y) in inv_trig.iter().zip(&got) {
            if x.is_finite() && x.abs() <= 1.0 {
                let want = oracle(x);
                assert!(
                    (y - want).abs() <= 1e-4,
                    "metal {name}({x}): got {y}, want {want}"
                );
            } else {
                assert!(y.is_nan(), "metal {name}({x}) = {y}, expected NaN");
            }
        }
    }

    // 3. atan: finite reals + NaN propagation.
    let atan_inputs = [-100.0, -1.0, -0.25, 0.0, 0.25, 1.0, 100.0, f32::NAN];
    let atan_got = metal_eval_1d(&atan_inputs, |k| k.atan());
    for (&x, &y) in atan_inputs.iter().zip(&atan_got) {
        if x.is_nan() {
            assert!(y.is_nan(), "metal atan(NaN) = {y}, expected NaN");
        } else {
            let want = x.atan();
            assert!(
                (y - want).abs() <= 1e-4,
                "metal atan({x}): got {y}, want {want}"
            );
        }
    }

    // 4. atan2(y, x): all four quadrants + axes + (0,0)/NaN -> NaN.
    let atan2_pairs = [
        (1.0, 1.0),
        (1.0, -1.0),
        (-1.0, -1.0),
        (-1.0, 1.0),
        (0.0, 1.0),
        (0.0, -1.0),
        (1.0, 0.0),
        (-1.0, 0.0),
        (0.0, 0.0),
        (-0.0, 0.0),
        (f32::NAN, 1.0),
        (1.0, f32::NAN),
    ];
    let atan2_got = metal_eval_2d(&atan2_pairs, |y, x| y.atan2(&x));
    for (&(y, x), &got) in atan2_pairs.iter().zip(&atan2_got) {
        if (x == 0.0 && y == 0.0) || x.is_nan() || y.is_nan() {
            assert!(got.is_nan(), "metal atan2({y}, {x}) = {got}, expected NaN");
        } else {
            let want = y.atan2(x);
            assert!(
                (got - want).abs() <= 1e-4,
                "metal atan2({y}, {x}): got {got}, want {want}"
            );
        }
    }

    // 5. exp / exp2: finite monotone saturation through clamp + NaN propagation.
    let exp2_inputs = [
        -1e6,
        -200.0,
        -127.0,
        -126.0,
        -1.0,
        0.0,
        1.0,
        80.0,
        126.0,
        127.0,
        200.0,
        1e6,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];
    let exp2_got = metal_eval_1d(&exp2_inputs, |k| k.exp2());
    let mut prev = 0.0f32;
    for (&x, &y) in exp2_inputs.iter().zip(&exp2_got) {
        if x.is_nan() {
            assert!(y.is_nan(), "metal exp2(NaN) = {y}, expected NaN");
        } else if x.is_infinite() {
            assert!(y.is_finite() && y >= 0.0, "metal exp2({x}) = {y}");
        } else {
            assert!(y.is_finite() && y >= 0.0, "metal exp2({x}) = {y}");
            assert!(y >= prev, "metal exp2 not monotone at {x}: {prev} -> {y}");
            prev = y;
            if x.abs() <= 125.0 {
                let want = x.exp2();
                assert!(
                    ((y - want) / want).abs() <= 1e-3,
                    "metal exp2({x}): got {y}, want {want}"
                );
            }
        }
    }

    let exp_inputs = [
        -1e6,
        -200.0,
        -90.0,
        -87.0,
        -1.0,
        0.0,
        1.0,
        40.0,
        87.0,
        90.0,
        200.0,
        1e6,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];
    let exp_got = metal_eval_1d(&exp_inputs, |k| k.exp());
    let mut prev = 0.0f32;
    for (&x, &y) in exp_inputs.iter().zip(&exp_got) {
        if x.is_nan() {
            assert!(y.is_nan(), "metal exp(NaN) = {y}, expected NaN");
        } else if x.is_infinite() {
            assert!(y.is_finite() && y >= 0.0, "metal exp({x}) = {y}");
        } else {
            assert!(y.is_finite() && y >= 0.0, "metal exp({x}) = {y}");
            assert!(y >= prev, "metal exp not monotone at {x}: {prev} -> {y}");
            prev = y;
            if x.abs() <= 87.0 {
                let want = x.exp();
                assert!(
                    ((y - want) / want).abs() <= 1e-3,
                    "metal exp({x}): got {y}, want {want}"
                );
            }
        }
    }

    // 6. ln / log2 / log10: domain x > 0, NaN for x <= 0 or NaN.
    let log_inputs = [
        f32::NEG_INFINITY,
        -10.0,
        -0.0,
        0.0,
        0.125,
        0.5,
        1.0,
        2.0,
        10.0,
        1000.0,
        f32::NAN,
    ];
    for (name, build, oracle) in [
        (
            "ln",
            (|k: Kernel| k.ln()) as fn(Kernel) -> Kernel,
            f32::ln as fn(f32) -> f32,
        ),
        ("log2", |k| k.log2(), f32::log2),
        (
            "log10",
            |k| {
                let mut a = crate::ir::ExprArena::new();
                let x = a.splice_term(k.term());
                let root = a.push_unary(crate::ir::OpKind::Log10, x);
                let mut out = Kernel::from_parts(a, root);
                for (id, data) in k.buffer_data() {
                    out = out.with_buffer_data(id, std::sync::Arc::clone(data));
                }
                out
            },
            f32::log10,
        ),
    ] {
        let got = metal_eval_1d(&log_inputs, build);
        for (&x, &y) in log_inputs.iter().zip(&got) {
            if x > 0.0 {
                let want = oracle(x);
                assert!(
                    (y - want).abs() <= 1e-4 * want.abs().max(1.0),
                    "metal {name}({x}): got {y}, want {want}"
                );
            } else {
                assert!(y.is_nan(), "metal {name}({x}) = {y}, expected NaN");
            }
        }
    }

    // 7. pow(a, b): domain a > 0, saturation on huge exponents, NaN on a <= 0 or NaN.
    let pow_pairs = [
        (2.0, 3.0),
        (3.0, 0.5),
        (10.0, -2.0),
        (2.0, 200.0),
        (2.0, -200.0),
        (0.0, 2.0),
        (-2.0, 3.0),
        (f32::NAN, 2.0),
        (2.0, f32::NAN),
    ];
    let pow_got = metal_eval_2d(&pow_pairs, |a, b| a.pow(&b));
    for (&(a, b), &got) in pow_pairs.iter().zip(&pow_got) {
        if a <= 0.0 || a.is_nan() || b.is_nan() {
            assert!(got.is_nan(), "metal pow({a}, {b}) = {got}, expected NaN");
        } else if b.abs() > 126.0 {
            assert!(got.is_finite() && got >= 0.0, "metal pow({a}, {b}) = {got}");
        } else {
            let want = a.powf(b);
            assert!(
                ((got - want) / want.abs().max(1e-6)).abs() <= 1e-3,
                "metal pow({a}, {b}): got {got}, want {want}"
            );
        }
    }
}

#[test]
fn metal_gather_2d_clamps_axes_independently_including_extremes() {
    use crate::ir::{
        ExprArena,
        arena::{BufferDecl, BufferIdentity},
    };
    // 5x3 table holding unique values `10 * y + x`.
    let (w, h) = (5u32, 3u32);
    let table_data: Vec<f32> = (0..h)
        .flat_map(|y| (0..w).map(move |x| (10 * y + x) as f32))
        .collect();
    let table_decl = BufferDecl {
        id: BufferIdentity::mint(),
        width: w,
        height: h,
    };

    let coords = [
        (-10.5, -5.0),
        (-0.001, 0.0),
        (0.0, 0.0),
        (0.99, 0.99),
        (2.5, 1.7),
        (4.9, 2.9),
        (5.0, 1.0),
        (100.0, -3.0),
        (-3.0, 100.0),
        (1e30, 1e30),
        (f32::INFINITY, f32::NEG_INFINITY),
        (f32::NEG_INFINITY, f32::INFINITY),
        (f32::NAN, 1.0),
    ];
    let got = metal_eval_2d(&coords, |cx, cy| {
        let mut a = ExprArena::new();
        let slot = a.declare_buffer(table_decl);
        let x_id = a.splice_term(cx.term());
        let y_id = a.splice_term(cy.term());
        let g = a.push_gather(slot, x_id, y_id);
        let mut out = Kernel::from_parts(a, g)
            .with_buffer_data(table_decl.id, std::sync::Arc::from(table_data.clone()));
        for (id, data) in cx.buffer_data().chain(cy.buffer_data()) {
            out = out.with_buffer_data(id, std::sync::Arc::clone(data));
        }
        out
    });

    for (&(x, y), &val) in coords.iter().zip(&got) {
        if x.is_nan() || y.is_nan() {
            // NaN must stay in-bounds (return some valid table element, never trap/OOB).
            assert!(
                table_data.contains(&val),
                "metal gather2d({x}, {y}) returned out-of-table value {val}"
            );
        } else {
            let xi = x.floor().clamp(0.0, (w - 1) as f32) as u32;
            let yi = y.floor().clamp(0.0, (h - 1) as f32) as u32;
            let want = (10 * yi + xi) as f32;
            assert_eq!(
                val, want,
                "metal gather2d({x}, {y}): got {val}, want {want}"
            );
        }
    }
}

mod table_bindings {
    use crate::codegen::metal::{Program, Staged};
    use crate::ir::{
        ExprArena, Kernel, LatticeShape,
        arena::{BufferDecl, BufferIdentity},
    };

    fn table(width: u32) -> (BufferDecl, Kernel) {
        let decl = BufferDecl {
            id: BufferIdentity::mint(),
            width,
            height: 1,
        };
        let mut arena = ExprArena::new();
        let buffer = arena.declare_buffer(decl);
        let x = arena.push_var(0);
        let y = arena.push_var(1);
        let read = arena.push_gather(buffer, x, y);
        (decl, Kernel::from_parts(arena, read))
    }

    #[test]
    fn over_budget_pixels_keep_logical_tables_and_bounds() {
        // Vary both the slot weights and sizes so a permutation, bad offset or
        // clamp into the next table changes the result.
        let mut field = Kernel::constant(0.);
        let mut expected = [0u32; 8];
        for weight in 1..=35u32 {
            let width = weight % 5 + 2;
            let (decl, read) = table(width);
            let values: Vec<_> = (0..width).map(|x| (10 * weight + x) as f32).collect();
            let term = read.with_buffer_data(decl.id, values.into());
            field = field.add(&term.mul(&Kernel::constant(weight as f32)));
            for (x, value) in expected.iter_mut().enumerate() {
                *value += weight * (10 * weight + (x as u32).min(width - 1));
            }
        }
        let cell = Kernel::y().mul(&Kernel::constant(0.125)).floor();
        let pixels = field.add(&cell).trunc_to_int().into_kernel();
        for height in [24, 23] {
            let mut gpu = Program::words(
                &crate::lattice::backend::sample_centers(&pixels),
                LatticeShape::new([8, height]),
            )
            .unwrap();
            let (rows, remainder) = gpu.collapse().unwrap().as_chunks::<8>();
            assert!(remainder.is_empty());
            assert_eq!(rows.len(), height as usize);
            for (y, row) in rows.iter().enumerate() {
                assert_eq!(*row, expected.map(|value| value + y as u32 / 8));
            }
        }
    }

    #[test]
    fn staged_planes_rebind_independently_of_captured_tables() {
        let shape = LatticeShape::new([1, 1]);
        let (a, first) = table(1);
        let (b, second) = table(1);
        let mut field = first;
        for i in 1..=29 {
            let (decl, read) = table(1);
            field = field.add(&read.with_buffer_data(decl.id, [i as f32].into()));
        }
        field = field.sub(&second);
        let mut gpu = Staged::compile(&field, shape).unwrap();
        let plane = |v| {
            Program::indices(&Kernel::constant(v), shape)
                .unwrap()
                .into_plane()
                .unwrap()
        };
        let two = plane(2.);
        let five = plane(5.);
        let previous = gpu.collapse(&[(b, &five), (a, &two)]).unwrap();
        let next = gpu.collapse(&[(a, &five), (b, &two)]).unwrap();
        assert_eq!(previous.buffer(), &[435. + 2. - 5.]);
        assert_eq!(next.buffer(), &[435. + 5. - 2.]);
    }

    #[test]
    fn rejects_input_sets_that_cannot_share_bindings() {
        let shape = LatticeShape::new([1, 1]);
        let mut field = Kernel::constant(0.);
        for _ in 0..29 {
            field = field.add(&table(1).1);
        }
        let (decl, read) = table(1);
        let all_open = field.add(&read);
        let mixed = all_open.with_buffer_data(decl.id, [1.].into());
        for (kernel, reason) in [
            (all_open, "30 open planes and 0 captured tables"),
            (mixed, "29 open planes and 1 captured table"),
        ] {
            let Err(error) = Staged::compile(&kernel, shape) else {
                panic!("accepted {reason}")
            };
            assert!(error.to_string().contains(reason), "{error}");
        }
    }
}
