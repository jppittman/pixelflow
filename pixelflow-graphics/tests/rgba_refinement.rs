//! Integration tests for `pixelflow-graphics`'s refined RGBA primitives
//! (`Channel`, `Byte`, `RgbaBytes`, `channel_from_byte`, `channel_to_byte`).

use pixelflow_core::Lattice;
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
