//! **One font program**: runtime loop bounds in the glyph kernel.
//!
//! Proves that glyphs with vastly different piece counts (`'-'`, `'I'`, `'A'`,
//! `'B'`, `'g'`, `'@'`, `'⌨'`, and all printable ASCII) execute through the
//! **exact same compiled glyph program** (identical canonical key and identical
//! binding schema — zero recompiles per glyph), and
//! produce coverage identical to the exact winding/area reference.

use pixelflow_core::{BindingStage, Kernel, Lattice, ScheduleParam};
use pixelflow_graphics::fonts::{
    Contour, Font, GlyphAtlas, GlyphProgram, Outline, Segment, loop_blinn,
};

const FONT_BYTES: &[u8] = include_bytes!("../assets/DejaVuSansMono-Fallback.ttf");

fn font() -> Font<'static> {
    Font::parse(FONT_BYTES).expect("parse bundled font")
}

fn scaled_outline(font: &Font<'_>, ch: char, size: f32) -> Outline {
    let id = font
        .cmap_lookup(ch)
        .unwrap_or_else(|| panic!("font missing '{ch}'"));
    font.outline_scaled_by_id(id, size)
        .unwrap_or_else(|| panic!("font missing outline for '{ch}'"))
}

/// Glyphs with very different segment/piece counts (`'-'`, `'I'`, `'A'`, `'B'`,
/// `'g'`, `'@'`, `'⌨'`) produce the exact same canonical kernel key AND resolve
/// to the same schema without any further machine emission — zero recompiles
/// across the whole font.
#[test]
fn glyphs_with_different_piece_counts_share_one_compiled_program() {
    let font = font();
    const TILE: u32 = 24;
    let sample = ['-', 'I', 'A', 'B', 'g', '@', '⌨'];
    let mut counts = Vec::new();
    let mut keys = Vec::new();
    let mut schemas = Vec::new();
    let mut emitted = None;

    let half = Kernel::constant(0.5);
    for ch in sample {
        let outline = scaled_outline(&font, ch, TILE as f32);
        let pieces = loop_blinn::piece_count(&outline);
        assert!(pieces > 0, "'{ch}' should have non-empty pieces");
        counts.push((ch, pieces));

        let kernel = loop_blinn::glyph(&outline).kernel();
        let sig = kernel.link_signature();
        keys.push((ch, sig.expanded.key.clone(), sig.composition.clone()));

        let centered = kernel.at([Kernel::x().add(&half), Kernel::y().add(&half)]);
        let manifold = pixelflow_core::Lattice::new([TILE, TILE]).compile(&centered);
        let schedule_count = manifold.schedule_params().count();
        assert_eq!(
            schedule_count, 1,
            "compiled glyph manifold must declare 1 schedule param"
        );
        schemas.push((
            ch,
            manifold.extent(),
            manifold.uniforms().len(),
            schedule_count,
        ));
        let emissions = pixelflow::CompilerActivity::snapshot().emissions;
        assert_eq!(
            *emitted.get_or_insert(emissions),
            emissions,
            "glyph '{ch}' emitted new code"
        );
    }

    let min_pieces = counts.iter().map(|&(_, n)| n).min().unwrap();
    let max_pieces = counts.iter().map(|&(_, n)| n).max().unwrap();
    assert!(
        max_pieces > 64 && min_pieces < 10,
        "test glyphs must span across old bucket boundaries: {counts:?}"
    );

    let (first_ch, first_key, first_comp) = &keys[0];
    for (ch, key, comp) in &keys[1..] {
        assert_eq!(
            (key, comp),
            (first_key, first_comp),
            "glyph '{ch}' minted a different canonical key than '{first_ch}'"
        );
    }

    let (first_ch, first_ext, first_uniforms, first_sched) = schemas[0];
    for &(ch, ext, uniforms, sched) in &schemas[1..] {
        assert_eq!(
            (ext, uniforms, sched),
            (first_ext, first_uniforms, first_sched),
            "glyph '{ch}' produced a different Manifold schema than '{first_ch}'"
        );
    }
}

/// `GlyphProgram` compiles ONE `Manifold` for a tile extent and reuses that
/// exact compiled program across every glyph — simple (`'-'`, `'I'`),
/// complex (`'B'`, `'g'`, `'@'`, `'⌨'`), empty (`' '`), and all printable
/// ASCII — while matching `loop_blinn::glyph` pixel-for-pixel.
#[test]
fn one_glyph_program_bakes_every_glyph_matching_reference() {
    let font = font();
    const TILE: u32 = 24;
    let program = GlyphProgram::centered([TILE, TILE]);
    let manifold_ptr = std::ptr::from_ref(program.manifold());

    let glyphs = ['-', 'I', 'A', 'B', 'g', '@', '⌨', ' '];
    for ch in glyphs {
        let outline = scaled_outline(&font, ch, TILE as f32);
        let buf = program.bake(&outline);
        assert_eq!(buf.len(), (TILE * TILE) as usize);
        assert!(
            buf.iter()
                .all(|&v| v.is_finite() && (0.0..=1.0).contains(&v)),
            "glyph '{ch}' produced out-of-range coverage"
        );
        if ch == ' ' {
            assert!(
                buf.iter().all(|&v| v == 0.0),
                "space glyph must be all zero"
            );
        } else {
            assert!(
                buf.iter().any(|&v| v > 0.5),
                "glyph '{ch}' must have visible ink"
            );
        }
    }

    // Sweep every printable ASCII character through the exact same Manifold.
    for ch in ' '..='~' {
        let outline = scaled_outline(&font, ch, TILE as f32);
        let buf = program.bake(&outline);
        assert!(
            buf.iter()
                .all(|&v| v.is_finite() && (0.0..=1.0).contains(&v)),
            "ASCII glyph '{ch}' produced out-of-range coverage"
        );
    }

    assert_eq!(
        std::ptr::from_ref(program.manifold()),
        manifold_ptr,
        "GlyphProgram must keep its single Manifold instance"
    );

    // Pixel-for-pixel agreement against `loop_blinn::glyph` on every test glyph.
    let half = Kernel::constant(0.5);
    for ch in ['-', 'I', 'A', 'B', 'g', '@', '⌨'] {
        let outline = scaled_outline(&font, ch, TILE as f32);
        let from_program = program.bake(&outline);
        let centered = loop_blinn::glyph(&outline)
            .kernel()
            .at([Kernel::x().add(&half), Kernel::y().add(&half)]);
        let compiled = pixelflow_core::Lattice::new([TILE, TILE]).compile(&centered);
        let from_glyph = Lattice::frame(TILE as usize, TILE as usize)
            .collapse(&compiled)
            .into_buffer();
        assert_eq!(
            from_program, from_glyph,
            "GlyphProgram output diverged from loop_blinn::glyph on '{ch}'"
        );
    }
}

/// `GlyphAtlas` warms glyphs across wildly different piece counts (`'-'`,
/// `'I'`, `'A'`, `'B'`, `'g'`, `'@'`, `'⌨'`) and produces identical tiles to
/// `GlyphProgram::centered`.
#[test]
fn glyph_atlas_tiles_match_one_glyph_program() {
    let font = font();
    const TILE: usize = 20;
    let mut atlas = GlyphAtlas::new(TILE as f32, 1.0, 32);
    let chars = ['-', 'I', 'A', 'B', 'g', '@', '⌨'];
    atlas.warm(&font, chars);
    let samples = atlas.table().samples();
    let stride = atlas.width();

    let program = GlyphProgram::centered([TILE as u32, TILE as u32]);
    for ch in chars {
        let (u, v) = atlas.uv(&font, ch);
        let (u, v) = (u as usize, v as usize);
        let expected = program.bake(&scaled_outline(&font, ch, TILE as f32));
        for row in 0..TILE {
            let atlas_row = &samples[(v + row) * stride + u..(v + row) * stride + u + TILE];
            let prog_row = &expected[row * TILE..(row + 1) * TILE];
            assert_eq!(
                atlas_row, prog_row,
                "atlas tile for '{ch}' row {row} diverged from GlyphProgram"
            );
        }
    }
}

/// Analytic exactness check: a unit-aligned square baked through
/// `GlyphProgram` has exact 1.0 interior coverage, exact 0.0 exterior
/// coverage, and exact 0.5 half-pixel edge coverage.
#[test]
fn glyph_program_matches_exact_analytic_square_coverage() {
    let corners = [[4.0f32, 4.0], [12.0, 4.0], [12.0, 12.0], [4.0, 12.0]];
    let segments = (0..4)
        .map(|i| Segment::Line {
            from: corners[i],
            to: corners[(i + 1) % 4],
        })
        .collect();
    let square = Outline {
        contours: vec![Contour::new(segments).expect("square closes")],
    };

    let program = GlyphProgram::new([16, 16]);
    let buf = program.bake(&square);

    // Interior pixel at (8, 8): [7.5, 8.5] × [7.5, 8.5] is wholly inside [4, 12]².
    assert_eq!(buf[8 * 16 + 8], 1.0, "interior pixel must be exact 1.0");
    // Exterior pixel at (1, 1): wholly outside.
    assert_eq!(buf[16 + 1], 0.0, "exterior pixel must be exact 0.0");
    // Edge pixel centered on x = 4.0, y = 8.0: half inside, half outside.
    assert!(
        (buf[8 * 16 + 4] - 0.5).abs() < 1e-5,
        "edge pixel must be 0.5, got {}",
        buf[8 * 16 + 4]
    );
}

/// A glyph loop bound is a `ScheduleParam` (`BindingStage::Schedule`),
/// distinct from a per-frame `Kernel` (`BindingStage::Frame`) in stage,
/// canonical key, and block-write access.
#[test]
fn loop_bound_is_a_schedule_param_distinct_from_frame_uniforms() {
    let sched = ScheduleParam::new(8);
    let frame = Kernel::input(8.0);
    assert_eq!(sched.stage(), BindingStage::Schedule);
    assert_eq!(frame.uniforms()[0].id.stage(), BindingStage::Frame);

    // Distinct canonical keys: Schedule-stage bound vs Frame-stage bound.
    let by_schedule = Kernel::sum_schedule(sched, |i| Kernel::x().add(i));
    let by_uniform = Kernel::sum_over_values(&Kernel::constant(0.0), &frame.clone(), |i| {
        Kernel::x().add(i)
    });
    assert_ne!(
        by_schedule.link_signature().expanded.key,
        by_uniform.link_signature().expanded.key,
        "ScheduleParam and frame Kernel must not share a canonical key"
    );

    // GlyphProgram declares exactly one ScheduleParam (the piece count).
    let program = GlyphProgram::centered([16, 16]);
    assert_eq!(
        program.manifold().schedule_params().count(),
        1,
        "GlyphProgram must declare exactly one ScheduleParam for the piece count"
    );

    // Frame writers (`UniformBlock::set`) refuse schedule-stage slots even at
    // an untyped boundary (the kernel input).
    let compiled = pixelflow_core::Lattice::new([4, 4]).compile(&by_schedule);
    let mut block = compiled.block();
    let leaked_handle = sched.kernel();
    assert!(
        block.set(&leaked_handle, 3.0).is_err(),
        "frame UniformBlock::set must refuse a Schedule-stage slot"
    );
    assert!(
        block.set_schedule(sched, 3).is_ok(),
        "ScheduleParam must be writable via set_schedule"
    );
}
