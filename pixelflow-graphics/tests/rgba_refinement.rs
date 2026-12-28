//! Integration tests for `pixelflow-graphics`'s refined RGBA primitives
//! (`Channel`, `Byte`, `RgbaBytes`, `channel_from_byte`, `channel_to_byte`).

use pixelflow_core::{Bits, Cost, Kernel, Lattice, contraction, inner_product};
use pixelflow_graphics::Rgba8;
use pixelflow_graphics::colors::{Byte, Channel, Rgba, RgbaBytes, channel_from_byte, channel_to_byte};

#[test]
fn rgba_bytes_packs_to_four_u8_lanes_and_round_trips() {
    assert_eq!(core::mem::size_of::<Byte>(), 1);
    assert_eq!(core::mem::size_of::<RgbaBytes>(), 4);
    assert_eq!(core::mem::size_of::<Channel>(), 4);

    let px = Rgba8::new(0x12, 0x34, 0x56, 0x78);
    let bytes = RgbaBytes::from(px);
    assert_eq!(Rgba8::from(bytes), px);

    let color = Rgba::from(bytes);
    let frame = Lattice::frame(4, 1).bake(&color.packed_for::<Rgba8>());
    assert_eq!(frame.buffer()[0].to_bits().to_le_bytes(), [0x12, 0x34, 0x56, 0x78]);
}

#[test]
fn certified_channel_conversions_stay_within_half_step() {
    for b in [0usize, 1, 64, 127, 128, 254, 255] {
        let c = Lattice::eval_at(&channel_from_byte(b), 0.0, 0.0);
        let expected = b as f32 / 255.0;
        assert!(
            (c - expected).abs() <= 1.0 / 510.0,
            "channel_from_byte({b}) = {c}, expected {expected}"
        );
        let q = Lattice::eval_at(&channel_to_byte(c), 0.0, 0.0);
        assert!(
            (q - b as f32).abs() <= 0.5,
            "channel_to_byte({c}) = {q}, expected {b}"
        );
    }
}

#[test]
fn generic_inner_product_across_semirings_and_packed_rgba_luma() {
    // 1. Real inner product: Σ_{k=0..4} (k + 1) * 2 = 2 + 4 + 6 + 8 = 20.
    let real = inner_product::<contraction::Real>(
        4,
        |k| k.add(&Kernel::constant(1.0)),
        |_| Kernel::constant(2.0),
    );
    assert_eq!(Lattice::eval_at(&real, 0.0, 0.0), 20.0);

    // 2. Tropical (MinPlus) inner product: min_{k=0..3} (10 + k + 5) = 15.
    let tropical = inner_product::<contraction::MinPlus>(
        3,
        |k| k.add(&Kernel::constant(10.0)).trunc_to_int().cost(),
        |_| Cost::constant(5),
    );
    assert_eq!(Lattice::eval_at(&tropical.bits().into_kernel(), 0.0, 0.0).to_bits(), 15);

    // 3. Packed unsigned 8-bit dot product (`UDOT`): Rec. 709 luma of packed RgbaBytes
    //    with fixed-point weights [54, 184, 18, 0] (sum = 256).
    let px = Rgba8::from(RgbaBytes {
        r: Byte::of(100),
        g: Byte::of(200),
        b: Byte::of(50),
        a: Byte::of(255),
    });
    let weights = u32::from_le_bytes([54, 184, 18, 0]);
    let luma_256 = inner_product::<contraction::DotUnsigned>(
        1,
        |_| Bits::constant(px.0),
        |_| Bits::constant(weights),
    );
    let raw = Lattice::eval_at(&luma_256.bits().into_kernel(), 0.0, 0.0).to_bits();
    assert_eq!(raw, 100 * 54 + 200 * 184 + 50 * 18);
}

#[test]
fn representation_lowers_bounded_projection_to_packed_u8_udot_and_falls_back_for_f32() {
    use pixelflow_search::egraph::Enclosure;
    use pixelflow_search::representation::{ProjectionTerm, lower_projection};

    let byte_enc = Enclosure::integer(0.0, 255.0);
    let terms = [
        ProjectionTerm {
            kernel: Kernel::constant(100.0),
            enclosure: byte_enc,
            weight: 54.0,
        },
        ProjectionTerm {
            kernel: Kernel::constant(200.0),
            enclosure: byte_enc,
            weight: 184.0,
        },
        ProjectionTerm {
            kernel: Kernel::constant(50.0),
            enclosure: byte_enc,
            weight: 18.0,
        },
    ];
    let (enc, kernel) = lower_projection(0.0, &terms);
    assert_eq!(
        format!("{enc:?}"),
        "Packed { bits: 8, signedness: Unsigned }"
    );
    assert_eq!(
        Lattice::eval_at(&kernel, 0.0, 0.0),
        (100 * 54 + 200 * 184 + 50 * 18) as f32
    );

    // Non-integer weights stay in Binary32.
    let float_terms = [
        ProjectionTerm {
            kernel: Kernel::constant(100.0),
            enclosure: byte_enc,
            weight: 0.21,
        },
        ProjectionTerm {
            kernel: Kernel::constant(200.0),
            enclosure: byte_enc,
            weight: 0.72,
        },
    ];
    let (enc_f32, kernel_f32) = lower_projection(0.0, &float_terms);
    assert_eq!(format!("{enc_f32:?}"), "Binary32");
    assert!((Lattice::eval_at(&kernel_f32, 0.0, 0.0) - (100.0 * 0.21 + 200.0 * 0.72)).abs() < 1e-3);
}

#[test]
fn factor_and_saturate_matches_jit_output_across_test_cases() {
    use pixelflow_core::Lattice;
    use pixelflow_search::egraph::factor_and_saturate;

    let shape = pixelflow_core::__macro::ir::LatticeShape::new([16, 16]);
    let var_x = pixelflow_core::__macro::ir::Variance::X;

    let check = |name: &str, k: &Kernel| {
        let mut arena = pixelflow_core::__macro::ir::ExprArena::new();
        let root = arena.splice_term(k.term());
        let factored = factor_and_saturate(&arena, root, var_x, shape)
            .unwrap_or_else(|e| panic!("{name}: factor_and_saturate failed: {e:?}"));
        let opt_kernel = Kernel::from_parts(factored.arena, factored.root);
        let ref_frame = Lattice::frame(16, 16).bake(k);
        let opt_frame = Lattice::frame(16, 16).bake(&opt_kernel);
        for (i, (&a, &b)) in ref_frame
            .buffer()
            .iter()
            .zip(opt_frame.buffer().iter())
            .enumerate()
        {
            assert!(
                (a - b).abs() <= 1e-3,
                "{name}: pixel {i} mismatch: ref={a}, factored={b}"
            );
        }
    };

    let x = Kernel::x();
    let y = Kernel::y();
    let c = Kernel::constant;

    // 1. Bilinear sum exposing a new X-invariant factor `(Y + 1) + (Y + 2)` on Pass 2.
    let bilinear = x.mul(&y.add(&c(1.0))).add(&x.mul(&y.add(&c(2.0))));
    check("bilinear_two_pass", &bilinear);

    // 2. Transcendental with X-invariant factor that collapses to 0.
    let exp_zero = x.mul(&c(0.05)).add(&y.mul(&c(0.0))).exp();
    check("exp_zero_factor", &exp_zero);

    // 3. Nonlinear shader expression (radial + trig + exp, psychedelic-style).
    let nx = x.sub(&c(8.0)).mul(&c(0.125));
    let ny = y.sub(&c(8.0)).mul(&c(0.125));
    let r_sq = nx.mul(&nx).add(&ny.mul(&ny));
    let shader = ny
        .mul(&c(2.0))
        .add(&c(0.5))
        .sin()
        .mul(&r_sq.mul(&c(-0.5)).exp())
        .add(&ny.mul(&ny));
    check("nonlinear_shader", &shader);
}
