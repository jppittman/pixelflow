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
    let drawing = Drawing::parse(source, scale)
        .expect("the test documents parse")
        .tiled();
    assert_eq!(svg.extent(), drawing.extent());
    let producers = drawing.producers();
    let tier = isa::detect();
    assert!(
        !svg.__producers().is_empty(),
        "the build linked no producer"
    );
    for linked in svg.__producers() {
        let compiled =
            aot::compile(&producers[linked.channel], linked.shape).expect("the producer compiles");
        assert_eq!(
            compiled.digest, linked.digest,
            "channel {} at {:?}",
            linked.channel, linked.shape
        );
        let (_, expected) = compiled
            .tiers
            .iter()
            .find(|(t, _)| *t == tier)
            .expect("every tier");
        let (_, code) = linked
            .tiers
            .iter()
            .find(|(t, _)| *t == tier)
            .expect("the running tier is linked");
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
fn a_scaled_channel_reuses_the_linked_producer_when_its_tile_fits() {
    use pixelflow_codegen::jit_cache;
    use pixelflow_core::lattice::materialize::producer;

    let _painting = BADGE.painting();
    let drawing = Drawing::parse(BADGE_SVG, 1.).expect("badge").tiled();
    let span = drawing.extent().map(|n| n as f32);
    let grid = [19, 23];
    let channels = drawing.channels();
    for entry in BADGE.__producers() {
        let rescaled = producer(&channels[entry.channel], grid, span);
        let shape = jit_cache::linked_tile(&rescaled, grid).expect("reuse the baked tile");
        assert!(shape[0] <= grid[0] && shape[1] <= grid[1]);
        let mut policy = pixelflow_codegen::platform_search_model().clone();
        let (tile, entry_link) = jit_cache::FrameImages::new(Some(&policy))
            .padded(
                &rescaled,
                grid,
                pixelflow_codegen::jit_cache::Padding {
                    limit: [16, 16],
                    step: [16, 16],
                },
            )
            .expect("priced AOT tile");
        assert_eq!(tile, shape);
        assert_eq!(
            entry_link.uniforms,
            rescaled.link_signature().expanded.uniforms
        );
        policy.calls.reuse.bytes = u32::MAX;
        assert!(
            jit_cache::FrameImages::new(Some(&policy))
                .padded(
                    &rescaled,
                    grid,
                    jit_cache::Padding {
                        limit: [16, 16],
                        step: [16, 16]
                    }
                )
                .is_none()
        );
        let compiled = aot::compile(&rescaled, entry.shape).expect("rescaled entry");
        assert_eq!(compiled.digest, entry.digest);
        let native = isa::detect();
        let (_, code) = compiled
            .tiers
            .iter()
            .find(|(tier, _)| *tier == native)
            .expect("native code");
        let (_, linked) = entry
            .tiers
            .iter()
            .find(|(tier, _)| *tier == native)
            .expect("linked code");
        assert!(code.as_slice() == linked.as_bytes());
        assert_eq!(jit_cache::linked_tile(&rescaled, [1, 1]), None);
    }
}

#[test]
fn the_frozen_layers_are_the_document() {
    // `painting` links against the kernels rebuilt from the frozen layers,
    // and refuses (panics) on a key that is not the build's.
    for svg in [&SQUARE, &BADGE, &BADGE_LARGE] {
        let _painting = svg.painting();
    }
    let parsed = Drawing::parse(BADGE_SVG, 1.0).expect("parses").tiled();
    let frozen = BADGE.drawing();
    assert_eq!(frozen.layers().len(), parsed.layers().len());
    for (a, b) in frozen.layers().iter().zip(parsed.layers()) {
        assert_eq!(a.brush, b.brush);
        assert_eq!(a.rule, b.rule);
        assert_eq!(a.opacity.to_bits(), b.opacity.to_bits());
        assert_eq!(
            a.outline.segments().collect::<Vec<_>>(),
            b.outline.segments().collect::<Vec<_>>()
        );
    }
}

const W: u32 = 37;
const H: u32 = 19;

/// The drawing moved by a per-frame offset, over transparency: once with the
/// scene cache, once evaluated exactly every frame.
fn moved(svg: &Svg) -> [Box<dyn SceneProgram<1>>; 2] {
    let offset = Uniform::new(0.0);
    let scene = svg.at(
        Kernel::x().sub(&offset.kernel()),
        Kernel::y().sub(&offset.kernel()),
    );
    let scene = scene.over(&Rgba::clear());
    let lattice = Lattice::frame(W as usize, H as usize);
    let cached = lattice
        .compile_scene_with(
            &scene,
            [offset],
            Some(Automatic {
                frames: 600.try_into().expect("positive"),
            }),
        )
        .expect("the scene compiles");
    let exact = lattice
        .compile_scene(&scene, [offset])
        .expect("the scene compiles");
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
        assert_eq!(
            render(&mut *cached, offset),
            render(&mut *exact, offset),
            "offset {offset}"
        );
    }
}

#[test]
fn a_moving_badge_stays_close_to_exact() {
    // Between samples the cache interpolates: close to the exact area, never
    // outside the colours it interpolates between.
    let [mut cached, mut exact] = moved(&BADGE);
    for offset in [0.0, 1.25, 4.5] {
        let (a, b) = (render(&mut *cached, offset), render(&mut *exact, offset));
        let worst = a
            .iter()
            .zip(&b)
            .map(|(x, y)| x.abs_diff(*y))
            .max()
            .expect("pixels");
        let mean = a
            .iter()
            .zip(&b)
            .map(|(x, y)| f64::from(x.abs_diff(*y)))
            .sum::<f64>()
            / a.len() as f64;
        assert!(
            mean < 4.0 && worst < 160,
            "offset {offset}: mean {mean}, worst {worst}"
        );
    }
}

static BODY: Svg = include_svg!(
    "tests/assets/rig.svg",
    group = "body",
    scale = 2.0,
    library = "tests/assets/motifs.svg"
);
static WING: Svg = include_svg!(
    "tests/assets/rig.svg",
    group = "wing",
    scale = 2.0,
    library = "tests/assets/motifs.svg"
);
static RIG: Svg = include_svg!(
    "tests/assets/rig.svg",
    scale = 2.0,
    library = "tests/assets/motifs.svg"
);
static RIG_FIT: Svg = include_svg!(
    "tests/assets/rig.svg",
    scale = 2.0,
    fit = 20,
    library = "tests/assets/motifs.svg"
);

const RIG_SVG: &[u8] = include_bytes!("assets/rig.svg");
const MOTIFS_SVG: &[u8] = include_bytes!("assets/motifs.svg");

#[test]
fn a_group_is_framed_by_its_bounds_in_user_units() {
    use pixelflow_graphics::svg::Frame;
    // The body is the rect (4, 3)..(14, 9) in user units: at two pixels per
    // unit its box is (8, 6)..(28, 18) pixels, one pixel of margin each side.
    assert_eq!(
        BODY.frame(),
        Frame {
            extent: [22, 14],
            origin: [3.5, 2.5],
            scale: 2.0
        }
    );
    // The whole document is its viewBox, whatever its width says.
    assert_eq!(
        RIG.frame(),
        Frame {
            extent: [80, 40],
            origin: [0.0, 0.0],
            scale: 2.0
        }
    );
    // `fit` caps the longer side: 40 user units at most 20 pixels.
    assert_eq!(
        RIG_FIT.frame(),
        Frame {
            extent: [20, 10],
            origin: [0.0, 0.0],
            scale: 0.5
        }
    );
    assert_linked_is_compiled_view(&BODY, "body");
    assert_linked_is_compiled_view(&WING, "wing");
}

fn assert_linked_is_compiled_view(svg: &Svg, group: &str) {
    use pixelflow_graphics::svg::{Library, View};
    let drawing = Drawing::read(
        RIG_SVG,
        View {
            scale: 2.0,
            group: Some(group),
            library: Some(Library {
                name: "motifs.svg",
                svg: MOTIFS_SVG,
            }),
        },
    )
    .expect("the rig reads")
    .tiled();
    assert_eq!(drawing.frame(), svg.frame());
    let producers = drawing.producers();
    for linked in svg.__producers() {
        let compiled = aot::compile(&producers[linked.channel], linked.shape).expect("compiles");
        assert_eq!(compiled.digest, linked.digest, "group {group}");
    }
}

#[test]
fn placed_groups_are_the_document_in_user_space() {
    // Each group, placed in user space, paints what the whole document
    // paints there: the frame is a change of coordinates, not of picture.
    let lattice = Lattice::frame(80, 40);
    let user = |svg: &Svg| {
        let scene = svg
            .place(
                Kernel::x().mul(&Kernel::constant(0.5)),
                Kernel::y().mul(&Kernel::constant(0.5)),
            )
            .over(&Rgba::clear());
        let mut program = lattice.compile_scene(&scene, []).expect("compiles");
        let mut frame = Frame::<PlatformPixel>::new(80, 40);
        program.bind([]).render(&mut frame, 2);
        frame.as_bytes().to_vec()
    };
    let whole = user(&RIG);
    let parts: Vec<u8> = user(&BODY)
        .iter()
        .zip(user(&WING))
        .map(|(a, b)| a.max(&b).to_owned())
        .collect();
    let worst = whole
        .iter()
        .zip(&parts)
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .expect("pixels");
    assert!(worst <= 1, "groups differ from the document by {worst}");
    assert!(
        whole.iter().any(|&b| b != 0),
        "the document paints something"
    );
}

#[test]
fn an_unresolved_external_reference_is_refused() {
    use pixelflow_graphics::svg::{SvgError, View};
    let refused = Drawing::read(
        RIG_SVG,
        View {
            scale: 1.0,
            group: None,
            library: None,
        },
    );
    assert!(
        matches!(&refused, Err(SvgError::Unsupported(why)) if why.contains("motifs.svg#feather")),
        "{refused:?}"
    );
    let missing = Drawing::read(
        RIG_SVG,
        View {
            scale: 1.0,
            group: Some("tail"),
            library: None,
        },
    );
    assert!(matches!(missing, Err(SvgError::Unsupported(_))));
}
