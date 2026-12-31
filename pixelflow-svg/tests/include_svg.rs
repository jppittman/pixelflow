//! `include_svg!` links the code this process would have compiled, and a
//! scene that places the drawing runs it.

use pixelflow::__private::aot;
use pixelflow::linker::{self, Contract, DynamicLinker, LinkRegistry, PortableKey};
use pixelflow_core::{Kernel, Lattice, Uniform};
use pixelflow_graphics::colors::Rgba;
use pixelflow_graphics::render::scene::{Automatic, SceneLattice, SceneProgram};
use pixelflow_graphics::svg::{Drawing, Svg};
use pixelflow_graphics::{Frame, PlatformPixel, Rgba8};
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
    assert!(!svg.__units().is_empty(), "the build linked no producer");
    for linked in svg.__units() {
        let producer_kernel = &producers[linked.channel];
        let compiled =
            aot::compile(producer_kernel, linked.unit.extent).expect("the producer compiles");
        assert_eq!(
            compiled.digest, linked.unit.cache_digest,
            "channel {} at {:?}",
            linked.channel, linked.unit.extent
        );
        let expected_contract = Contract::from_kernel(producer_kernel);
        assert_eq!(
            expected_contract.portable_key.bits(),
            linked.unit.portable_key,
            "channel {} portable key",
            linked.channel
        );
        let decoded = linker::decode_metadata(linked.unit.metadata)
            .expect("valid v1alpha4 producer metadata");
        assert_eq!(decoded.contract, expected_contract);
        assert!(decoded.body.is_some(), "producer carries v1alpha4 WireIr");
    }
}

#[test]
fn linked_code_is_this_processs_compile() {
    assert_linked_is_compiled(&SQUARE, SQUARE_SVG, 1.0);
    assert_linked_is_compiled(&BADGE, BADGE_SVG, 1.0);
    assert_linked_is_compiled(&BADGE_LARGE, BADGE_SVG, 2.5);
}

#[test]
fn v1alpha4_units_register_in_global_linker_and_match_the_document() {
    for svg in [&SQUARE, &BADGE, &BADGE_LARGE] {
        let _painting = svg.painting();
        let registry = LinkRegistry::global();
        for entry in svg.__units() {
            let key = PortableKey::from_bits(entry.unit.portable_key);
            let registered = registry
                .lookup(key)
                .expect("Svg::painting registers every producer in LinkRegistry::global()");
            assert!(
                registered.body.is_some(),
                "registered producer carries decoded IR body"
            );
        }
    }

    // The decoded v1alpha4 painting (WireIr + carried piece-row tables) matches
    // the freshly parsed SVG document channel-for-channel in canonical IR,
    // portable contract, compile-cache digest, and rendered pixels.
    let parsed = Drawing::parse(BADGE_SVG, 1.0).expect("parses").tiled();
    assert_eq!(BADGE.__painting().tables.len(), parsed.layers().len());
    let extent = parsed.extent();
    let parsed_linked = parsed.channels().map(|c| c.linked());
    let parsed_by_ref = Rgba::from(parsed_linked.each_ref().map(Kernel::by_ref));
    let badge_painting = BADGE.painting();
    let parsed_channels = parsed_by_ref.fold(&|c| c.clone(), &|_, _, _| unreachable!());
    let badge_channels = badge_painting.fold(&|c| c.clone(), &|_, _, _| unreachable!());
    for (c, (expected_ch, actual_ch)) in parsed_channels.iter().zip(&badge_channels).enumerate() {
        assert_eq!(
            actual_ch.link_signature().expanded.key,
            expected_ch.link_signature().expanded.key,
            "channel {c} canonical IR matches freshly parsed document"
        );
        assert_eq!(
            Contract::from_kernel(actual_ch).portable_key,
            Contract::from_kernel(expected_ch).portable_key,
            "channel {c} portable contract matches freshly parsed document"
        );
    }

    let expected_packed = parsed_by_ref.packed_for::<Rgba8>();
    let actual_packed = badge_painting.packed_for::<Rgba8>();
    assert_eq!(
        actual_packed.link_signature().expanded.key,
        expected_packed.link_signature().expanded.key,
        "decoded v1alpha4 painting expands to identical canonical IR as freshly parsed SVG"
    );
    assert_eq!(
        Contract::from_kernel(&actual_packed).portable_key,
        Contract::from_kernel(&expected_packed).portable_key,
        "decoded v1alpha4 painting has identical portable contract as freshly parsed SVG"
    );
    let expected = Lattice::new(extent).bake(&expected_packed);
    let actual = Lattice::new(extent).bake(&actual_packed);
    let expected_bits: Vec<u32> = expected.buffer().iter().map(|w| w.to_bits()).collect();
    let actual_bits: Vec<u32> = actual.buffer().iter().map(|w| w.to_bits()).collect();
    assert_eq!(actual_bits, expected_bits);

    // Against the un-referenced flat `parsed.paint(Rgba::clear())`, e-graph
    // extraction across the `by_ref` channel boundaries may differ by at most
    // 1 LSB from floating-point reassociation / FMA rounding.
    let flat = Lattice::new(extent).bake(&parsed.paint(Rgba::clear()).packed_for::<Rgba8>());
    for (idx, (a, b)) in actual.buffer().iter().zip(flat.buffer()).enumerate() {
        let (ab, bb) = (a.to_bits().to_le_bytes(), b.to_bits().to_le_bytes());
        let max_delta = ab
            .into_iter()
            .zip(bb)
            .map(|(x, y)| x.abs_diff(y))
            .max()
            .unwrap_or(0);
        assert!(
            max_delta <= 1,
            "pixel {idx} differs by {max_delta} LSB (> 1) between by_ref painting ({ab:?}) and flat painting ({bb:?})"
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
    program.bind([offset]).render(&mut frame);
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
    for linked in svg.__units() {
        let compiled =
            aot::compile(&producers[linked.channel], linked.unit.extent).expect("compiles");
        assert_eq!(compiled.digest, linked.unit.cache_digest, "group {group}");
        assert_eq!(
            Contract::from_kernel(&producers[linked.channel])
                .portable_key
                .bits(),
            linked.unit.portable_key,
            "group {group}"
        );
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
        program.bind([]).render(&mut frame);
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
