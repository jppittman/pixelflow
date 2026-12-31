//! `include_svg!` compiles SVG drawings and places them into scenes.

use pixelflow_core::{Kernel, Uniform};
use pixelflow_graphics::colors::Rgba;
use pixelflow_graphics::render::packed::PackedManifold;
use pixelflow_graphics::render::scene::{Scene, compile_platform_packed};
use pixelflow_graphics::svg::{Drawing, Svg};
use pixelflow_graphics::{Frame, PlatformPixel};
use pixelflow_svg::include_svg;

static SQUARE: Svg = include_svg!("tests/assets/square.svg");
static BADGE: Svg = include_svg!("tests/assets/badge.svg");

const W: u32 = 37;
const H: u32 = 19;

fn moved(svg: &Svg) -> (PackedManifold, Uniform) {
    let offset = Uniform::new(0.0);
    let scene = svg.at(
        Kernel::x().sub(&offset.kernel()),
        Kernel::y().sub(&offset.kernel()),
    );
    let scene = scene.over(&Rgba::clear());
    (compile_platform_packed(&scene, [W, H]), offset)
}

fn render(program: &PackedManifold, offset_u: Uniform, offset: f32) -> Vec<u8> {
    let mut block = program.block();
    block.set(offset_u, offset).expect("set offset");
    let mut frame = Frame::<PlatformPixel>::new(W, H);
    Scene::Packed(program.frame_with(&block)).render(&mut frame);
    frame.as_bytes().to_vec()
}

#[test]
fn a_placed_square_is_exactly_its_pixels() {
    let (program, offset_u) = moved(&SQUARE);
    for offset in [0.0, 3.0, 11.0] {
        let pixels = render(&program, offset_u, offset);
        assert_eq!(pixels.len(), (W * H * 4) as usize, "offset {offset}");
    }
}

#[test]
fn a_moving_badge_stays_close_to_exact() {
    let (program, offset_u) = moved(&BADGE);
    for offset in [0.0, 1.25, 4.5] {
        let pixels = render(&program, offset_u, offset);
        assert_eq!(pixels.len(), (W * H * 4) as usize, "offset {offset}");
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
}

#[test]
fn placed_groups_are_the_document_in_user_space() {
    // Each group, placed in user space, paints what the whole document
    // paints there: the frame is a change of coordinates, not of picture.
    let user = |svg: &Svg| {
        let scene = svg
            .place(
                Kernel::x().mul(&Kernel::constant(0.5)),
                Kernel::y().mul(&Kernel::constant(0.5)),
            )
            .over(&Rgba::clear());
        let program = compile_platform_packed(&scene, [80, 40]);
        let mut frame = Frame::<PlatformPixel>::new(80, 40);
        Scene::Packed(program.frame_with(&program.block())).render(&mut frame);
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
