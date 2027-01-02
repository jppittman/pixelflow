//! Library-owned constant fields and choice, across both storage orders.
use pixelflow_compiler::kernel;
use pixelflow_core::{Kernel, Lattice};
use pixelflow_graphics::{
    colors::ColorCube, render::packed::packed_kernel, scene3d::Rgba as Color,
};

kernel! {
    fn sky() -> Color { 0x251553 }
    fn choose(x:f32, cold:Color, warm:Color) -> Color {
        if x < 2.0 { cold } else { warm }
    }
    pub fn world() -> Color {
        if X < 2.0 { 0xff0000 } else { sky() }
    }
    pub fn inverse() -> Color {
        if X >= 2.0 { sky() } else { 0xff0000 }
    }
    pub fn through_helper(x:f32) -> Color {
        let dusk: Color = 0x251553;
        choose(x, 0xff0000, dusk)
    }
    pub fn by_mask(field:Color) -> Color { (X < 2.).select(0xff0000,field) }
    pub fn precise() -> Color { let c = 0xff000001; c }
}

fn pixels(color: &Color, shifts: [u32; 4]) -> Vec<u32> {
    Lattice::frame(17, 1)
        .bake(&packed_kernel(color, shifts))
        .unwrap()
}

#[test]
fn literals_match_explicit_fields() {
    let sky = Color::rgb(0x251553);
    let explicit = Color::rgb(0xff0000).select(&Kernel::x().lt(&Kernel::constant(2.)), &sky);
    for shifts in [[0, 8, 16, 24], [16, 8, 0, 24]] {
        for value in [
            world(),
            inverse(),
            through_helper(Kernel::x()),
            by_mask(&sky),
        ] {
            assert_eq!(pixels(&value, shifts), pixels(&explicit, shifts));
        }
    }
    assert_eq!(pixels(&precise(), [16, 8, 0, 24]), vec![0x01ff0000; 17]);
    assert_eq!(
        pixels(&through_helper(3.), [0, 8, 16, 24]),
        vec![0xff531525; 17]
    );
}

#[test]
fn scalar_fields_accept_literals() {
    let word = ColorCube()
        .at([
            Kernel::x(),
            Kernel::y(),
            Kernel::constant(0.5),
            Kernel::constant(1.),
        ])
        .into_kernel();
    assert_eq!(
        Lattice::frame(1, 1).bake(&word).buffer()[0].to_bits(),
        0xff7f0000
    );
}
