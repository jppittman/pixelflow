//! Integration tests for `pixelflow-graphics`'s refined RGBA primitives
//! (`Channel`, `Byte`, `RgbaBytes`, `channel_from_byte`, `channel_to_byte`).

use pixelflow_core::{Bits, Cost, Kernel, Lattice, contraction, inner_product};
use pixelflow_graphics::Rgba8;
use pixelflow_graphics::colors::{
    Byte, Channel, Rgba, RgbaBytes, channel_from_byte, channel_to_byte,
};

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
