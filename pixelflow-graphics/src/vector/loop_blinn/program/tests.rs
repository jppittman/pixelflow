//! **The font's programs draw the builder's glyphs.**
//!
//! Phase D of docs/language/2026-09-25-the-language-is-kernel.md deletes the
//! builder ([`crate::fonts::loop_blinn::glyph`]); until then there are two
//! definitions of a glyph, the builder's and the `kernel!` block the font's
//! programs are written in, and a copy is a future divergence. So the two
//! are pinned against each other:
//!
//! - **as terms**: one piece over uniforms — [`one_piece`], an entry over a
//!   record of ten `f32`s — is one canonical key through either, with the
//!   same value in each uniform slot, so the JIT compiles one program for
//!   them and they cannot differ in a bit;
//! - **as glyphs**: every printable ASCII glyph at 7, 16 and 32 px, drawn by
//!   its piece count's program over its block ([`FontPrograms::draw`]),
//!   draws the builder's pixels, to the closed form's own error bound; the
//!   one glyph without ink (space) is pinned by name, at every size. Nothing
//!   of the builder is on that path: the pieces' rows are the font's data
//!   ([`pieces`], [`piece_row`]), the box is the outline's own
//!   ([`Outline::bounds`]), and how far past it coverage reaches is the
//!   block's `inside`, not the builder's [`Support`](super::super::Support).
//!   And slot by slot: the program composed over a glyph's rows declares
//!   its uniforms with exactly the block [`GlyphRows::of`] writes, so a
//!   column the block and [`Row`] order differently fails by name;
//! - **as optimized terms**: every count's program optimizes, and to exact
//!   arithmetic — no reciprocal estimate, no `Dwrt` — the claim
//!   `tests/glyph_optimizes_estimate_free.rs` makes for the builder's glyph.

use super::*;
use crate::fonts::loop_blinn::{MonotoneQuad, Piece};
use crate::fonts::{Font, PIXEL_CENTER};
use crate::test_support::program_digest;
use pixelflow_core::Uniform;
use pixelflow_ir::arena::{ExprArena, ExprId};
use pixelflow_ir::{ExprData, LatticeShape, OpKind};
use pixelflow_search::runtime::optimize_runtime;
use std::collections::BTreeSet;

/// The crate's font.
const FONT_DATA: &[u8] = include_bytes!("../../../../assets/DejaVuSansMono-Fallback.ttf");

/// The pixel sizes the glyphs are drawn at, each its tile's side: the sizes
/// the exact-area ratchet holds every coverage to
/// (`tests/glyph_exact_area.rs`), so this gate and that one read the same
/// tiles.
const SIZES: [u32; 3] = [7, 16, 32];

/// The glyphs: printable ASCII, every one of which the font must have.
const ASCII: core::ops::RangeInclusive<char> = ' '..='~';

/// The glyphs with no ink, at every size: no pieces, so [`blank`] draws
/// them. Pinned by name and asserted per size, so a glyph losing its
/// outline at any size is a failure here, not a skipped case.
const EMPTY: [char; 1] = [' '];

/// `ch`'s outline at `size` px, in the screen frame both definitions read.
fn outline(font: &Font, ch: char, size: u32) -> Outline {
    let id = font
        .cmap_lookup(ch)
        .unwrap_or_else(|| panic!("the font has no glyph for {ch:?}"));
    font.outline_scaled_by_id(id, size as f32)
        .unwrap_or_else(|| panic!("the font has no outline for {ch:?}"))
}

/// The kernel's term in an arena of its own, to print it.
fn owned(kernel: &Kernel) -> (ExprArena, ExprId) {
    let mut arena = ExprArena::new();
    let root = arena.splice_term(kernel.term());
    (arena, root)
}

/// One piece's term through either definition is one program: the same
/// canonical key, and the same value in each uniform slot. A curve and a
/// line, since only values differ between them.
#[test]
fn a_piece_is_one_term_through_either_definition() {
    let arcs = [
        MonotoneQuad::split([1.25, -3.0], [2.75, -1.0], [3.25, 2.5])[0],
        MonotoneQuad::split([4.0, 1.0], [4.5, 3.0], [5.0, 5.0])[0],
    ];
    for arc in arcs {
        let piece = Piece::oriented(arc).expect("neither arc is horizontal");
        let row = piece_row(piece);
        let columns: [Uniform; PIECE_ROW_COLS] = core::array::from_fn(|k| Uniform::new(row[k]));
        let built = super::super::piece_term(&|k| columns[k].kernel());
        let written = one_piece(record(row));
        let (built_form, written_form) = (built.term().canonical(), written.term().canonical());
        let (built_arena, built_root) = owned(&built);
        let (written_arena, written_root) = owned(&written);
        assert_eq!(
            built_form.key,
            written_form.key,
            "built:   {}\nwritten: {}",
            built_arena.display(built_root),
            written_arena.display(written_root)
        );
        let values = |form: &pixelflow_ir::key::Canonical| -> Vec<u32> {
            form.uniforms
                .iter()
                .map(|u| u.default.expect("a value").to_bits())
                .collect()
        };
        assert_eq!(values(&built_form), values(&written_form), "{row:?}");
    }
}

/// Every piece count printable ASCII has, at every size, has a program that
/// optimizes — `None` would mean the runtime tier declined it, and the
/// program compiled would be the one written — and to exact arithmetic: no
/// reciprocal estimate, no `Dwrt`. The block's `monotone_root` writes
/// `1.0 / (…)`, the shape that would become a 12–14-bit `Recip` estimate and
/// move a texel's coverage while leaving it in range.
#[test]
fn every_count_s_program_optimizes_estimate_free() {
    let font = Font::parse(FONT_DATA).expect("parse font");
    for size in SIZES {
        let counts: BTreeSet<usize> = ASCII
            .map(|ch| GlyphRows::of(&outline(&font, ch, size)).pieces())
            .collect();
        for &count in &counts {
            let optimized = optimize_runtime(
                program(count).linked().term(),
                LatticeShape::new([size, size]),
            )
            .unwrap_or_else(|_| {
                panic!("{count} pieces at {size} px: the runtime tier declined the program")
            });
            let (out, out_root) = &*optimized;
            assert_eq!(
                estimates_and_derivatives(out, *out_root),
                0,
                "{count} pieces at {size} px: the optimized program holds a reciprocal estimate or a Dwrt"
            );
        }
    }
}

/// How many nodes reachable from `root` are a reciprocal estimate or a
/// `Dwrt`.
fn estimates_and_derivatives(arena: &ExprArena, root: ExprId) -> usize {
    arena
        .at(root)
        .descendants()
        .filter(|n| {
            matches!(
                (n.get(), n.child_count()),
                (ExprData::Op(OpKind::Recip | OpKind::Rsqrt), 1) | (ExprData::Op(OpKind::Dwrt), 2)
            )
        })
        .count()
}

/// The closed form's error bound at texel `(i, j)` of a `size`-px tile,
/// no arc longer than the tile: `2⁻²²·(1 + X + Y + 2·size)` at the texel's
/// centre (`tests/glyph_exact_area.rs`, `arithmetic_bound`).
fn arithmetic_bound(size: usize, [i, j]: [usize; 2]) -> f64 {
    const ARC_TOLERANCE_UNIT: f64 = 1.0 / 4_194_304.0;
    let (x, y) = (i as f64 + 0.5, j as f64 + 0.5);
    ARC_TOLERANCE_UNIT * (1.0 + x + y + 2.0 * size as f64)
}

/// **What the optimizer selects for the font's programs is pinned.** The
/// runtime tier saturates a structure once and extracts it at every shape
/// asked, so this runs each count at three: the second and third extractions
/// reuse what the first built. Past a side of four the selection stops
/// moving, so the three are the ones that tell shapes apart: a point, a
/// 2 px tile, and the size glyphs are drawn at.
///
/// It pins the arena the choices materialize to, through the runtime tier's
/// cache, rather than a choice vector: that is the path extraction's
/// shared setup is read through, and an arena digest is order-sensitive where
/// the canonical key is not. The digests were recorded at the commit before
/// the setup was lifted off the e-graph and cached beside it; a settlement
/// that reorders equal-cost classes picks another term, and another term is
/// another kernel.
///
/// A small program and a large one: forty pieces saturates to a graph of
/// ~10,000 live classes.
#[test]
fn the_optimizer_selects_what_it_selected() {
    const SHAPES: [u32; 3] = [1, 2, 16];
    let observed: Vec<(usize, u32, u64)> = [2usize, 40]
        .into_iter()
        .flat_map(|count| SHAPES.map(|side| (count, side)))
        .map(|(count, side)| {
            let optimized = optimize_runtime(
                program(count).linked().term(),
                LatticeShape::new([side, side]),
            )
            .unwrap_or_else(|_| panic!("{count} pieces at {side} px: the program declined"));
            let (out, out_root) = &*optimized;
            (count, side, program_digest(out, *out_root))
        })
        .collect();
    assert_eq!(
        observed, SELECTED_PROGRAM_DIGESTS,
        "(pieces, side, digest): the optimizer selected other programs than the ones recorded"
    );
}

/// `(pieces, side, digest)`, recorded at the commit before extraction's
/// setup was shared. The forty-piece rows at sides 2 and 16 were re-recorded
/// when an `If` began paying half of what only one arm reads (JP-112): the
/// 16 px program went from 4034 nodes / 61,764 bytes to 3953 / 57,664 (−6.6%),
/// the 2 px one from 3874 / 57,152 to 3953 / 57,664 (+0.9%), and the two now
/// agree, which past a side of four they already did.
// Re-recorded for critical-path tie-breaking in extraction.
const SELECTED_PROGRAM_DIGESTS: [(usize, u32, u64); 6] = [
    (2, 1, 0xba5b_7682_93c8_6881),
    (2, 2, 0x2c40_1d8f_04c5_b080),
    (2, 16, 0xf068_cbad_7993_5416),
    (40, 1, 0x4383_ceb2_59da_7522),
    (40, 2, 0x0e70_9070_2f14_ad58),
    (40, 16, 0x0e70_9070_2f14_ad58),
];

#[test]
fn bands_match_an_unbroken_tile_across_clipped_and_reflected_curves() {
    use crate::vector::Affine;
    let font = Font::parse(FONT_DATA).unwrap();
    let mut full = PathPrograms::new([33, 29]);
    let mut bands = PathPrograms::new([33, 8]);
    for ch in [' ', 'B', 'g', 'O'] {
        let path = outline(&font, ch, 32).transformed(Affine([-1.2, 0.35, 0.2, 1.05, 16., -4.]));
        let reference = full.draw(&PathRows::of(&path)).into_buffer();
        let mut tiled = vec![0.; reference.len()];
        bands.visit_coverage(&path, 29, |x, y, a| {
            assert!((0.0..=1.).contains(&a) && a > 0.);
            assert_eq!(tiled[y * 33 + x], 0.);
            tiled[y * 33 + x] = a;
        });
        for (i, (&v, r)) in tiled.iter().zip(reference).enumerate() {
            assert!((v - r).abs() < 0.0001, "{ch} pixel {i}: {v} vs {r}");
        }
    }
}

mod postsubmit {
    use super::*;

    /// Every printable ASCII glyph, drawn by its piece count's program over its
    /// block, draws the builder's pixels at 7, 16 and 32 px, to twice the closed
    /// form's error bound, which every coverage is held to against the exact
    /// area (`tests/glyph_exact_area.rs`). The equivalence the builder's
    /// deletion (Phase D) stands on: the plan's B7, now through the path a frame
    /// will call.
    ///
    /// Not to the bit. A piece is one term through either definition (above),
    /// but a fold over a table and a sum of instances over uniforms are two
    /// programs, and the optimizer is free to extract them differently — the
    /// sum's association, which products fuse, what a batch hoists. Measured,
    /// on the AVX-512 and AVX2 tiers alike: they differ in the low bits of some
    /// texels, by at most `6.9·10⁻⁷` at 7 px, `2.0·10⁻⁶` at 16 px and
    /// `1.4·10⁻⁶` at 32 px, where the bound here is `7.6·10⁻⁶`, `1.6·10⁻⁵` and
    /// `3.1·10⁻⁵` at its smallest; the run prints each size's spread.
    ///
    /// One function, not one test per glyph: each `#[test]` is its own process
    /// under nextest, and a process compiles each program once, so one sweep
    /// compiles each piece count's program once per size, where a test per
    /// glyph would compile every glyph again.
    #[test]
    #[ignore = "postsubmit: presubmit holds each to the exact area, in tests/glyph_exact_area.rs"]
    fn every_ascii_glyph_drawn_by_its_count_s_program_draws_the_builders_pixels() {
        let font = Font::parse(FONT_DATA).expect("parse font");
        for size in SIZES {
            let side = size as usize;
            let mut programs = FontPrograms::new([size, size]);
            let mut spread = 0.0f64;
            let mut empties: Vec<char> = Vec::new();
            for ch in ASCII {
                let outline = outline(&font, ch, size);
                let rows = GlyphRows::of(&outline);

                let built = super::super::super::glyph(&outline);
                let centred = built.kernel().at(
                    Kernel::x().add(&super::super::super::constant(PIXEL_CENTER)),
                    Kernel::y().add(&super::super::super::constant(PIXEL_CENTER)),
                );
                let by_the_builder = built
                    .bake(&centred, Lattice::frame(side, side))
                    .into_buffer();
                let by_the_program = programs.draw(&rows).into_buffer();

                if rows.pieces() == 0 {
                    assert!(
                        by_the_program.iter().all(|&v| v == 0.0),
                        "{ch:?} at {size} px has no pieces, yet its program drew ink"
                    );
                    assert!(
                        by_the_builder.iter().all(|&v| v == 0.0),
                        "{ch:?} at {size} px has no pieces, yet the builder drew ink"
                    );
                    empties.push(ch);
                    continue;
                }

                let [x0, y0, x1, y1] = outline.bounds().expect("a glyph with pieces has a box");
                let instances: Vec<Kernel> = pieces(&outline)
                    .into_iter()
                    .map(|piece| one_piece(record(piece_row(piece))))
                    .collect();
                let declared: Vec<f32> = glyph(ink(&instances), Bounds { x0, y0, x1, y1 })
                    .uniforms()
                    .iter()
                    .map(|uniform| uniform.default.expect("a value"))
                    .collect();
                assert_eq!(
                    declared, rows.block,
                    "{ch:?} at {size} px: composed over its rows, the program declares the box, then each piece's row, the order its block is written in"
                );

                assert!(
                    by_the_builder.iter().any(|&v| v > 0.0),
                    "{ch:?} at {size} px drew nothing to compare"
                );
                for (k, (&a, &b)) in by_the_builder.iter().zip(&by_the_program).enumerate() {
                    let (i, j) = (k % side, k / side);
                    let difference = (f64::from(a) - f64::from(b)).abs();
                    assert!(
                        difference <= 2.0 * arithmetic_bound(side, [i, j]),
                        "{ch:?} at {size} px, texel ({i}, {j}): {a} by the builder, {b} by its program"
                    );
                    spread = spread.max(difference);
                }
            }
            eprintln!("at {size} px the builder and the programs differ by at most {spread:e}");
            assert_eq!(empties, EMPTY, "the glyphs with no pieces at {size} px");
        }
    }
}
