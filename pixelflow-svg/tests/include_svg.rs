//! `include_svg!` links the code this process would have compiled, and a
//! scene that places the drawing runs it.

use pixelflow_codegen::{aot, isa};
use pixelflow_core::{Kernel, Lattice, Uniform};
use pixelflow_graphics::colors::Rgba;
use pixelflow_graphics::render::scene::{Automatic, SceneLattice, SceneProgram};
use pixelflow_graphics::svg::{Drawing, Svg};
use pixelflow_graphics::{Frame, PlatformPixel};
use pixelflow_svg::include_svg;

static SQUARE: Svg = include_svg!("tests/assets/square.svg");
static BADGE: Svg = include_svg!("tests/assets/badge.svg");
static BADGE_LARGE: Svg = include_svg!("tests/assets/badge.svg", scale = 2.5);

const SQUARE_SVG: &[u8] = include_bytes!("assets/square.svg");
const BADGE_SVG: &[u8] = include_bytes!("assets/badge.svg");

/// Each linked producer is, byte for byte and key for key, what compiling the
/// same document's producer in this process gives on this process's tier.
fn assert_linked_is_compiled(svg: &Svg, source: &[u8], scale: f32) {
    let drawing = Drawing::parse(source, scale).expect("the test documents parse");
    assert_eq!(svg.extent(), drawing.extent());
    let producers = drawing.producers();
    let tier = isa::detect();
    assert!(!svg.__producers().is_empty(), "the build linked no producer");
    for linked in svg.__producers() {
        let compiled = aot::compile(&producers[linked.channel], linked.shape)
            .expect("the producer compiles");
        assert_eq!(compiled.digest, linked.digest, "channel {} at {:?}", linked.channel, linked.shape);
        let (_, expected) = compiled.tiers.iter().find(|(t, _)| *t == tier).expect("every tier");
        let (_, code) = linked.tiers.iter().find(|(t, _)| *t == tier).expect("the running tier is linked");
        assert!(
            code.as_bytes() == expected.as_slice(),
            "channel {} at {:?}: linked code differs from this process's compile",
            linked.channel,
            linked.shape
        );
    }
}

#[test]
fn linked_code_is_this_processs_compile() {
    assert_linked_is_compiled(&SQUARE, SQUARE_SVG, 1.0);
    assert_linked_is_compiled(&BADGE, BADGE_SVG, 1.0);
    assert_linked_is_compiled(&BADGE_LARGE, BADGE_SVG, 2.5);
}

#[test]
fn the_frozen_layers_are_the_document() {
    // `painting` links against the kernels rebuilt from the frozen layers,
    // and refuses (panics) on a key that is not the build's.
    for svg in [&SQUARE, &BADGE, &BADGE_LARGE] {
        let _painting = svg.painting();
    }
    let parsed = Drawing::parse(BADGE_SVG, 1.0).expect("parses");
    let frozen = BADGE.drawing();
    assert_eq!(frozen.layers().len(), parsed.layers().len());
    for (a, b) in frozen.layers().iter().zip(parsed.layers()) {
        assert_eq!(a.brush, b.brush);
        assert_eq!(a.rule, b.rule);
        assert_eq!(a.opacity.to_bits(), b.opacity.to_bits());
        assert_eq!(a.outline.segments().collect::<Vec<_>>(), b.outline.segments().collect::<Vec<_>>());
    }
}

const W: u32 = 37;
const H: u32 = 19;

/// The drawing moved by a per-frame offset, over transparency: once with the
/// scene cache, once evaluated exactly every frame.
fn moved(svg: &Svg) -> [Box<dyn SceneProgram<1>>; 2] {
    let offset = Uniform::new(0.0);
    let scene = svg.at(Kernel::x().sub(&offset.kernel()), Kernel::y().sub(&offset.kernel()));
    let scene = scene.over(&Rgba::clear());
    let lattice = Lattice::frame(W as usize, H as usize);
    let cached = lattice
        .compile_scene_with(&scene, [offset], Some(Automatic { frames: 600.try_into().expect("positive") }))
        .expect("the scene compiles");
    let exact = lattice.compile_scene(&scene, [offset]).expect("the scene compiles");
    [Box::new(cached), Box::new(exact)]
}

fn render(program: &mut dyn SceneProgram<1>, offset: f32) -> Vec<u8> {
    let mut frame = Frame::<PlatformPixel>::new(W, H);
    program.bind([offset]).render(&mut frame, 2);
    frame.as_bytes().to_vec()
}

#[test]
fn a_placed_square_is_exactly_its_pixels() {
    // At whole-pixel offsets every read lands on a plane sample, so the
    // cached scene is the exact one, byte for byte. 37x19 leaves a remainder
    // at every vector width and a partial plane tile on both axes.
    let [mut cached, mut exact] = moved(&SQUARE);
    for offset in [0.0, 3.0, 11.0] {
        assert_eq!(render(&mut *cached, offset), render(&mut *exact, offset), "offset {offset}");
    }
}

#[test]
fn a_moving_badge_stays_close_to_exact() {
    // Between samples the cache interpolates: close to the exact area, never
    // outside the colours it interpolates between.
    let [mut cached, mut exact] = moved(&BADGE);
    for offset in [0.0, 1.25, 4.5] {
        let (a, b) = (render(&mut *cached, offset), render(&mut *exact, offset));
        let worst = a.iter().zip(&b).map(|(x, y)| x.abs_diff(*y)).max().expect("pixels");
        let mean = a.iter().zip(&b).map(|(x, y)| f64::from(x.abs_diff(*y))).sum::<f64>() / a.len() as f64;
        assert!(mean < 4.0 && worst < 160, "offset {offset}: mean {mean}, worst {worst}");
    }
}
