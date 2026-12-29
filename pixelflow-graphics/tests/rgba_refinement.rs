//! Integration tests for `pixelflow-graphics`'s refined RGBA primitives
//! (`Channel`, `Byte`, `RgbaBytes`, `channel_from_byte`, `channel_to_byte`).

use pixelflow_core::{Bits, Cost, Kernel, Lattice, contraction, inner_product};
use pixelflow_graphics::colors::{
    Byte, Channel, Rgba, RgbaBytes, channel_from_byte, channel_to_byte, normalize_byte,
    quantize_nearest_even, quantize_truncating,
};
use pixelflow_graphics::{Bgra8, Pixel, Rgba8};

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
    assert_eq!(
        frame.buffer()[0].to_bits().to_le_bytes(),
        [0x12, 0x34, 0x56, 0x78]
    );
}

#[test]
fn certified_channel_conversions_accept_named_types_and_round_trip_all_256() {
    for b in 0u8..=255 {
        let byte = Byte::of(b);
        let c = Lattice::eval_at(&channel_from_byte(byte), 0.0, 0.0);
        let expected = normalize_byte(byte).get();
        assert!(
            (c - expected).abs() <= 1.0 / 510.0,
            "channel_from_byte({b}) = {c}, expected {expected}"
        );
        let chan = Channel::clamp(c);
        let q = Lattice::eval_at(&channel_to_byte(chan), 0.0, 0.0);
        assert!(
            (q - f32::from(b)).abs() <= 0.5,
            "channel_to_byte({c}) = {q}, expected {b}"
        );
        assert_eq!(quantize_nearest_even(normalize_byte(byte)), byte);
        assert_eq!(quantize_truncating(normalize_byte(byte)), byte);
    }
}

#[test]
fn rgba_and_bgra_packing_agree_on_off_grid_and_policies_are_distinct() {
    // Distinct named policies on off-grid 0.25 (63.75) and half-integer ties:
    assert_eq!(quantize_truncating(Channel::of(0.25)), Byte::of(63));
    assert_eq!(quantize_nearest_even(Channel::of(0.25)), Byte::of(64));
    assert_eq!(quantize_nearest_even(Channel::of(0.5 / 255.0)), Byte::of(0));
    assert_eq!(quantize_nearest_even(Channel::of(1.5 / 255.0)), Byte::of(2));
    assert_eq!(quantize_nearest_even(Channel::of(2.5 / 255.0)), Byte::of(2));

    // Framebuffer compatibility contract: ColorCube and Pixel::from_rgba both
    // use `quantize_truncating` and agree bit-for-bit on RGBA and BGRA.
    let cases = [
        (
            0.25f32,
            0.5 / 255.0,
            1.5 / 255.0,
            2.5 / 255.0,
            [63, 0, 1, 2],
        ),
        (0.0, 0.5, 1.0, 0.75, [0, 127, 255, 191]),
    ];
    for (r, g, b, a, want) in cases {
        let color = Rgba::new(r, g, b, a);
        let rgba_frame = Lattice::frame(4, 1).bake(&color.packed_for::<Rgba8>());
        let bgra_frame = Lattice::frame(4, 1).bake(&color.packed_for::<Bgra8>());
        let host_rgba = Rgba8::from_rgba(r, g, b, a);
        let host_bgra = Bgra8::from_rgba(r, g, b, a);

        assert_eq!(rgba_frame.buffer()[0].to_bits(), host_rgba.to_u32());
        assert_eq!(rgba_frame.buffer()[0].to_bits().to_le_bytes(), want);
        assert_eq!(bgra_frame.buffer()[0].to_bits(), host_bgra.to_u32());
        assert_eq!(
            bgra_frame.buffer()[0].to_bits().to_le_bytes(),
            [want[2], want[1], want[0], want[3]]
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
    assert_eq!(
        Lattice::eval_at(&tropical.bits().into_kernel(), 0.0, 0.0).to_bits(),
        15
    );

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

mod staged_refinements {
    pixelflow_compiler::kernel! {
        pub type Small = {v in Count | 0 <= v and v <= 5};
        pub type OtherSmall = {v in Count | 0 <= v and v <= 5};

        pub fn named_named(n: Small)(x: Small) -> Real where abs_error <= 0 {
            (n as f32) + (x as f32)
        }

        pub fn named_anon(n: Small)(x: {v in Count | 0 <= v and v <= 3}) -> Real where abs_error <= 0 {
            (n as f32) + (x as f32)
        }

        pub fn anon_named(n: {v in Count | 0 <= v and v <= 5})(x: Small) -> Real where abs_error <= 0 {
            (n as f32) + (x as f32)
        }

        pub fn anon_anon(n: {v in Count | 0 <= v and v <= 5})(x: {v in Count | 0 <= v and v <= 3}) -> Real where abs_error <= 0 {
            (n as f32) + (x as f32)
        }
    }
}

#[test]
fn staged_named_and_anonymous_refinements_compile_and_guard_each_invocation() {
    use staged_refinements::{Small, anon_anon, anon_named, named_anon, named_named};

    // Call each staged closure twice to confirm frame checks run on every call.
    let f_nn = named_named(Small::of(2));
    assert_eq!(Lattice::eval_at(&f_nn(Small::of(3)), 0.0, 0.0), 5.0);
    assert_eq!(Lattice::eval_at(&f_nn(Small::of(5)), 0.0, 0.0), 7.0);

    let f_na = named_anon(Small::of(2));
    assert_eq!(Lattice::eval_at(&f_na(1), 0.0, 0.0), 3.0);
    assert_eq!(Lattice::eval_at(&f_na(3), 0.0, 0.0), 5.0);
    assert!(std::panic::catch_unwind(|| f_na(4)).is_err());

    let f_an = anon_named(4);
    assert_eq!(Lattice::eval_at(&f_an(Small::of(1)), 0.0, 0.0), 5.0);
    assert_eq!(Lattice::eval_at(&f_an(Small::of(2)), 0.0, 0.0), 6.0);

    let f_aa = anon_anon(4);
    assert_eq!(Lattice::eval_at(&f_aa(2), 0.0, 0.0), 6.0);
    assert!(std::panic::catch_unwind(|| f_aa(9)).is_err());
}
