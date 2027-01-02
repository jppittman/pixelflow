use pixelflow_core::Lattice;
use pixelflow_graphics::{
    fonts::Font,
    render::{
        Frame,
        color::Rgba8,
        scene::{Scene, compile_packed_for},
    },
};

#[test]
fn painted_glyph_preserves_fractional_coverage() {
    let font =
        Font::parse(include_bytes!("../assets/DejaVuSansMono-Fallback.ttf")).expect("fixture font");
    let glyph = font.glyph_kernel_scaled('A', 32.).expect("glyph A");
    let coverage = Lattice::frame(40, 40).bake(&pixelflow_graphics::render::at_pixel_centers(
        &glyph.kernel(),
    ));
    let program = compile_packed_for::<Rgba8>(&glyph.paint(0xffffff, 0x000000), [40, 40]);
    let mut frame = Frame::<Rgba8>::new(40, 40);
    Scene::from(program.frame_with(&program.block())).render(&mut frame);
    assert!(coverage.buffer().iter().any(|&v| v > 0. && v < 1.));
    for (pixel, &v) in frame
        .as_bytes()
        .as_chunks::<4>()
        .0
        .iter()
        .zip(coverage.buffer().iter())
    {
        let gray = (v * 255.) as u8;
        assert_eq!(pixel, &[gray, gray, gray, 255]);
    }
}
