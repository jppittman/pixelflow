//! An **external** check: our glyph coverage against FreeType's.
//!
//! Every other guard in this crate compares us to ourselves — the JIT against
//! the interpreter on one arena, the optimized arena against the raw one, this
//! release against a corpus minted from the last one. CLAUDE.md names the
//! limit of that: *a same-form check cannot see a shared-definition bug; only
//! an external bound can.* A regression corpus is a change-detector, not an
//! oracle, and it silently encodes whatever the code did on the day it was
//! minted. This suite exists because that is not a hypothetical here — a
//! spurious half-covered smear four texels wide sat outside `'8'` at 19 px,
//! agreed on by our raw arena, our goldens and our corpus, and was found only
//! by asking a different rasterizer.
//!
//! **What it covers, exactly.** It bakes the glyph through `Manifold::compile` —
//! the shipped path, optimizer and JIT included — and compares the machine
//! code's own answer against FreeType. So this is an external bound on the
//! pixels a frame actually draws, with nothing standing in for them. It used
//! to evaluate the raw arena through `eval_scalar` and reach real pixels only
//! transitively, through two further same-form checks; the interpreter that
//! made that indirection necessary is gone.
//!
//! **The assertion is topological, not photometric.** FreeType's antialiasing
//! convention is its own and need not equal ours; comparing coverage values
//! would fail for reasons that are not bugs. What must agree is *where the ink
//! is*: wherever we mark a texel covered, an independent rasterizer must find
//! ink within one texel of it. A spurious crossing puts ink where FreeType has
//! none at all (`0.000` across several texels); a difference of AA convention
//! never does.
//!
//! **This is a blocking check, and it depends on a vendored rasterizer.** It
//! needs no system library — `freetype-sys` compiles FreeType from vendored
//! sources with `cc`, unconditionally, with no `pkg_config` probe — so the
//! required `Test on ubuntu-latest` / `Test on macos-latest` jobs already run
//! it, via `cargo nextest run --workspace --all-features`. There is no
//! separate job and no `apt-get`; an earlier revision of this file added both
//! and justified them with a system-library dependency that does not exist.
//! The cost of that is worth stating plainly: a required merge gate now
//! depends on a third-party rasterizer, so a `freetype-rs` bump can break the
//! build for reasons that have nothing to do with this crate.
//!
//! **Being feature-gated, this file is invisible to the obvious local lint.**
//! `cargo clippy --workspace --all-targets` never compiles it — the same shape
//! of gap this suite exists to close, one level down: a target no job builds
//! is a target no check can see. CI runs
//! `cargo clippy --workspace --all-targets --all-features -- -D warnings`,
//! and that is the command to run before touching this file; the plain one
//! will pass on code that does not compile. Likewise the test itself runs only
//! under `--features freetype`.
//!
//! The reverse direction — texels where FreeType has ink and we do not — is
//! pinned by count, not asserted to zero ([`TEXELS_WE_MISS_FULL`]): what is
//! left of it is FreeType's hinting reading a texel whose exact area is just
//! under a half as just over it.
#![cfg(feature = "freetype")]

use freetype as ft;
use pixelflow_graphics::fonts::{Font, FontPrograms, GlyphRows};

/// Device samples per texel edge when rasterizing the reference.
const SUPERSAMPLE: i64 = 16;
/// Where we call a texel inked.
const OURS_INKED: f32 = 0.5;
/// What counts as corroborating ink in the reference. Deliberately lower than
/// [`OURS_INKED`]: a texel whose true coverage sits near a half straddles the
/// threshold differently in two rasterizers, and that is not a finding. A
/// spurious crossing is not near a half — it is near zero.
const REFERENCE_INKED: f32 = 0.25;

/// The corpus. `{`, `}` and `f` earn their place by history: every candidate
/// fix for the `'8'` defect that widened the ill-conditioned region broke one
/// of them first, and none of that was visible until they were in here. The
/// large sizes are in for the same reason — the failures they exposed lived
/// at 38-48 px, outside every earlier sweep.
///
/// **It does not all run presubmit**, and the split is a cost measurement,
/// not a judgement about which cases matter. Each glyph-size pair is a
/// production compile, and CI runs a debug build where saturation dominates.
/// The full sweep is 99 such pairs and timed out at nextest's ten-minute
/// cap. The subset keeps `'8'` at the sizes its defect lived at,
/// a large size where the ramp reaches furthest, and each historically
/// fragile glyph; the rest runs under `--ignored`, the same shape other
/// full-corpus suites in this crate use for the same reason:
///
/// ```text
/// cargo test -p pixelflow-graphics --all-features --test freetype_oracle -- --ignored
/// ```
const GLYPHS: [char; 9] = ['8', 'O', 'S', 'g', 'e', 'A', '{', '}', 'f'];
const SIZES: [u32; 11] = [7, 11, 13, 15, 17, 19, 21, 32, 38, 40, 48];

/// Presubmit: `'8'` (the defect's home) plus one curved, one straight, and
/// the three glyphs every failed fix broke first, at three sizes. The large
/// sizes stay in the full sweep only — cost, measured: the subset with 48 px
/// took 303 s in a debug build against a 600 s cap, and 48 px alone is more
/// than half of that (the sample count is quadratic in the size).
const GLYPHS_FAST: [char; 6] = ['8', 'O', 'A', '{', '}', 'f'];
const SIZES_FAST: [u32; 3] = [7, 19, 32];
/// How far the total ink we lay down may stray from the reference's.
/// Measured at 0.02% over the full corpus and 0.15% over the presubmit
/// subset (both below FreeType's ink), where the distance-ramp renderer read
/// 0.20% and 0.41% above it — so this is thirteen times the larger of the
/// two today and five times the ramp's worst: loose enough never to fire on
/// an antialiasing difference, tight enough that dropping or duplicating
/// whole strokes cannot hide behind it.
const INK_RATIO_TOLERANCE: f64 = 0.02;
/// Texels we ink where FreeType finds none, over the corpus below. **Zero**,
/// and asserted as zero.
///
/// It was 4 — the `'8'` waist smear, a spurious half-covered blot outside the
/// glyph, from counting a crossing that does not exist. Two things removed
/// it independently, and both hold here. On `main`, deleting a *second
/// optimizer* (docs/archive/plans/2026-09-08-macro-tier-is-arena-native.md): the
/// macro tier used to saturate the glyph's fragments before the runtime
/// tier saw them, and the compounded fusion choices landed on the wrong side
/// of the quadratic solver's `disc >= 0` knife edge at a tangency. On this
/// branch, the knife edge itself is gone: a Loop–Blinn crossing is the sign
/// of `u² − v`, never a root solve, so the defect is not expressible
/// (docs/archive/plans/2026-09-08-loop-blinn-glyph.md). What this assertion is for
/// now is any *new* route to ink where an independent rasterizer finds none.
const KNOWN_ORPHAN_TEXELS: usize = 0;

/// Texels FreeType inks and we do not, over the pairs below — **pinned**, not
/// capped, because both directions are news and either should be a
/// deliberate edit here rather than a silent drift. The assertion names
/// every one.
///
/// Two, and neither is ours to fix: `{`@7 texel (2, 1) and `S`@7 texel
/// (1, 5), where FreeType reads 0.504 and 0.510 and we read 0.494 — which is
/// their exact area (0.4936 and 0.4942, `tests/common/exact_area.rs`), just
/// under the half this counts at. FreeType's side is hinted and supersampled
/// sixteen to a texel on device rows that need not meet the texel's edges,
/// which moves a horizontal edge's coverage by up to 1/32.
///
/// It was 3, three different texels, when coverage was a ramp on the
/// distance to the nearest edge: `{`@7 (2, 1) read 0.448, `}`@7 (2, 3) 0.452
/// and `}`@7 (1, 5) 0.485, against exact areas of 0.494, 0.516 and 0.501 —
/// the ramp's own error at a corner. Coverage is the exact area now
/// (`fonts/loop_blinn.rs`), so both `}` texels read their area and are
/// inked; `S`@7 (1, 5) is new, and is the same threshold straddle as `{`.
const TEXELS_WE_MISS_FULL: usize = 2;
/// The same count over [`GLYPHS_FAST`]/[`SIZES_FAST`], measured separately:
/// a subset of the corpus is a different number, not a smaller one. One:
/// `{`@7 (2, 1), as above (it was 3, the same three).
const TEXELS_WE_MISS_FAST: usize = 1;

fn font_path() -> String {
    format!(
        "{}/assets/DejaVuSansMono-Fallback.ttf",
        env!("CARGO_MANIFEST_DIR")
    )
}

/// The glyphs and sizes one run covers, and the reverse-direction count
/// pinned for exactly that set — a subset of the corpus is a different
/// number, not a smaller one.
struct Corpus {
    glyphs: &'static [char],
    sizes: &'static [u32],
    texels_we_miss: usize,
}

/// Presubmit. See [`GLYPHS_FAST`] for the cost measurement behind the split.
const FAST: Corpus = Corpus {
    glyphs: &GLYPHS_FAST,
    sizes: &SIZES_FAST,
    texels_we_miss: TEXELS_WE_MISS_FAST,
};

/// The whole corpus, under `--ignored`.
const FULL: Corpus = Corpus {
    glyphs: &GLYPHS,
    sizes: &SIZES,
    texels_we_miss: TEXELS_WE_MISS_FULL,
};

/// **One arm, because there is one answer.** This used to run twice — the
/// raw lowered arena and the optimized one — but both arms were the *IR
/// interpreter's* reading, and that second evaluator is gone: PixelFlow
/// renders through the JIT and nothing else, so what a bake compiles is the
/// only thing there is to compare against an independent rasterizer.
#[test]
fn our_ink_is_never_more_than_a_texel_from_freetype_s() {
    compare_against_freetype(&FAST, Renderer::Builder);
}

/// The same check for the path a frame will draw from: each glyph drawn by
/// its piece count's program over its block ([`FontPrograms`],
/// docs/language/2026-09-25-the-language-is-kernel.md C1), held to the same
/// pins, since a glyph's program draws the builder's pixels to the closed
/// form's bound (`fonts/loop_blinn/program/tests.rs`), far from any
/// threshold this file counts at.
#[test]
fn the_programs_ink_is_never_more_than_a_texel_from_freetype_s() {
    compare_against_freetype(&FAST, Renderer::Programs);
}

/// The full corpus, both renderers. `#[ignore]`d for cost — see [`GLYPHS`]
/// for the measurement behind the split.
#[test]
#[ignore = "the full corpus: cargo test -p pixelflow-graphics --all-features --test freetype_oracle -- --ignored"]
fn our_ink_matches_freetype_over_the_full_corpus() {
    compare_against_freetype(&FULL, Renderer::Builder);
    compare_against_freetype(&FULL, Renderer::Programs);
}

/// Who draws our side.
#[derive(Clone, Copy, Debug)]
enum Renderer {
    /// The builder's glyph through `Manifold::compile`: the shipped path today.
    Builder,
    /// Each glyph by its piece count's program over its block.
    Programs,
}

/// The side, in texels, of the tile a glyph at `size` px is compared over.
fn tile_side(size: u32) -> i64 {
    i64::from(size + size / 2)
}

impl Renderer {
    /// Our coverage of `ch` at `size` px over its tile ([`tile_side`]),
    /// texel `(i, j)` the pixel about `(i + ½, j + ½)`, as this renderer
    /// draws it.
    fn draw(self, font: &Font, ch: char, size: u32) -> Vec<f32> {
        let extent = tile_side(size);
        match self {
            Renderer::Builder => {
                let glyph = font.glyph_kernel_scaled(ch, size as f32).expect("glyph");
                // The shipped path: `Manifold::compile` compiles through
                // `optimize_runtime_arena` and binds the piece table the folds
                // read, so this asks the JIT the same question a frame does.
                // `eval_at` takes texel centres directly, which is why the
                // manifold is compiled at a 1x1 extent rather than the glyph's.
                let kernel = glyph.kernel();
                let bound = pixelflow_core::Manifold::compile(&kernel, [1, 1]);
                (0..extent * extent)
                    .map(|n| bound.eval_at((n % extent) as f32 + 0.5, (n / extent) as f32 + 0.5))
                    .collect()
            }
            Renderer::Programs => {
                let id = font.cmap_lookup(ch).expect("glyph");
                let outline = font.outline_scaled_by_id(id, size as f32).expect("outline");
                let side = u32::try_from(extent).expect("a tile's side fits a u32");
                FontPrograms::new([side, side])
                    .draw(&GlyphRows::of(&outline))
                    .into_buffer()
            }
        }
    }
}

fn compare_against_freetype(corpus: &Corpus, renderer: Renderer) {
    let Corpus {
        glyphs,
        sizes,
        texels_we_miss,
    } = *corpus;
    let known_orphans = KNOWN_ORPHAN_TEXELS;
    let path = font_path();
    let bytes = std::fs::read(&path).expect("font bytes");
    let ours = Font::parse(&bytes).expect("parse");
    let lib = ft::Library::init().expect("freetype");
    let face = lib.new_face(&path, 0).expect("face");

    // Our screen frame: `scale = size / (ascender + |descender|)`, y flipped
    // about the baseline at `ascent_px`. Read the metrics from FreeType so the
    // mapping is not calibrated against the thing under test.
    let upem = face.raw().units_per_EM as f32;
    let ascender = face.raw().ascender as f32;
    let descender = face.raw().descender as f32;

    let mut orphans = Vec::new();
    // The reverse direction, pinned by count rather than asserted to zero:
    // what is left of it is FreeType's hinting, not our coverage (see
    // `TEXELS_WE_MISS_FULL`), and every texel is named so a change is argued
    // texel by texel.
    let mut we_miss = Vec::new();
    let mut ink_ours = 0.0f64;
    let mut ink_reference = 0.0f64;

    for &ch in glyphs {
        for &size in sizes {
            let scale = size as f32 / (ascender + descender.abs());
            let ascent_px = ascender * scale;
            let extent = tile_side(size);

            // Render the reference at SUPERSAMPLE device pixels per texel, in
            // our frame, so texel (i, j) is exactly one SUPERSAMPLE² block.
            let px = SUPERSAMPLE as f32 * scale * upem;
            face.set_char_size((px * 64.0) as isize, 0, 72, 72)
                .expect("char size");
            face.load_char(ch as usize, ft::face::LoadFlag::RENDER)
                .expect("load");
            let glyph = face.glyph();
            let bitmap = glyph.bitmap();
            let (bw, bh) = (bitmap.width() as i64, bitmap.rows() as i64);
            let (left, top) = (glyph.bitmap_left() as i64, glyph.bitmap_top() as i64);
            let pitch = bitmap.pitch() as i64;
            let buf = bitmap.buffer();
            let sample = |c: i64, r: i64| -> u8 {
                if c < 0 || r < 0 || c >= bw || r >= bh {
                    0
                } else {
                    buf[(r * pitch + c) as usize]
                }
            };
            let reference = |i: i64, j: i64| -> f32 {
                let mut acc = 0u32;
                for sy in 0..SUPERSAMPLE {
                    let screen_y = j as f32 + (sy as f32 + 0.5) / SUPERSAMPLE as f32;
                    let device_y = (SUPERSAMPLE as f32 * (ascent_px - screen_y)).floor() as i64;
                    let row = top - 1 - device_y;
                    for sx in 0..SUPERSAMPLE {
                        acc += u32::from(sample(i * SUPERSAMPLE + sx - left, row));
                    }
                }
                acc as f32 / (255.0 * (SUPERSAMPLE * SUPERSAMPLE) as f32)
            };

            // Both grids once per (glyph, size), not per probe. `reference`
            // is a 16x16 supersample block, and each was being called up to
            // ten times per texel by the neighbourhood tests below — which
            // timed this suite out at nextest's ten-minute cap once the
            // arenas grew.
            let reference_grid: Vec<f32> = (0..extent * extent)
                .map(|n| reference(n % extent, n / extent))
                .collect();
            let ours_grid = renderer.draw(&ours, ch, size);
            let reference = |i: i64, j: i64| reference_grid[(j * extent + i) as usize];
            let ours = |i: i64, j: i64| ours_grid[(j * extent + i) as usize];
            let inked: Vec<bool> = reference_grid
                .iter()
                .map(|&v| v > REFERENCE_INKED)
                .collect();
            let corroborated = |i: i64, j: i64| {
                (-1..=1).any(|dj| {
                    (-1..=1).any(|di| {
                        let (a, b) = (i + di, j + dj);
                        a >= 0
                            && b >= 0
                            && a < extent
                            && b < extent
                            && inked[(b * extent + a) as usize]
                    })
                })
            };

            for j in 0..extent {
                for i in 0..extent {
                    let cov = ours(i, j);
                    assert!(
                        cov.is_finite(),
                        "{ch}@{size} texel ({i},{j}): coverage is {cov}"
                    );
                    ink_ours += f64::from(cov.clamp(0.0, 1.0));
                    ink_reference += f64::from(reference(i, j));
                    if reference(i, j) > OURS_INKED {
                        let ours_near = (-1..=1).any(|dj| {
                            (-1..=1).any(|di| {
                                let (a, b) = (i + di, j + dj);
                                a >= 0
                                    && b >= 0
                                    && a < extent
                                    && b < extent
                                    && ours(a, b) > OURS_INKED
                            })
                        });
                        if !ours_near {
                            we_miss.push(format!(
                                "{ch}@{size} texel ({i},{j}): FreeType {:.3}, ours {:.3}",
                                reference(i, j),
                                ours(i, j)
                            ));
                        }
                    }
                    if cov > OURS_INKED && !corroborated(i, j) {
                        let mut best = 0.0f32;
                        for dj in -1..=1i64 {
                            for di in -1..=1i64 {
                                let (a, b) = (i + di, j + dj);
                                if a >= 0 && b >= 0 && a < extent && b < extent {
                                    best = best.max(reference(a, b));
                                }
                            }
                        }
                        orphans.push(format!(
                            "{ch}@{size} texel ({i},{j}): ours {cov:.3}, \
                             best FreeType coverage within one texel {best:.3}"
                        ));
                    }
                }
            }
        }
    }

    // Total ink. A predicate about individual texels is weak on its own — it
    // survives deleting every other row, or shifting the whole glyph by a
    // texel — and this closes that: two rasterizers drawing the same outlines
    // put down the same amount of ink. Measured 0.02% apart over the full
    // corpus, bounded at 2% (`INK_RATIO_TOLERANCE`).
    let ratio = ink_ours / ink_reference;
    eprintln!(
        "freetype_oracle, {renderer:?}: ink ratio {ratio:.5}, {} texels we miss, {} orphans\n{}",
        we_miss.len(),
        orphans.len(),
        we_miss.join("\n")
    );
    assert!(
        (ratio - 1.0).abs() < INK_RATIO_TOLERANCE,
        "{renderer:?}: we lay down {ratio:.4}x FreeType's ink ({ink_ours:.1} vs \
         {ink_reference:.1}) — the outlines are not being filled the same way"
    );
    assert_eq!(
        we_miss.len(),
        texels_we_miss,
        "{renderer:?}: FreeType inks {} texels we leave blank, pinned at {texels_we_miss} — \
         up means a defect has spread, down means coverage has improved and \
         this number wants lowering:\n{}",
        we_miss.len(),
        we_miss.join("\n")
    );

    // Asserted empty, which it was not until 2026-09-08 — see
    // `KNOWN_ORPHAN_TEXELS`. Ink where an independent rasterizer finds none is
    // a rendering defect with no tolerance to hide behind, and this is the one
    // check in the suite that can say so: every comparison of this code to
    // itself agreed with the bug for as long as it existed.
    assert_eq!(
        orphans.len(),
        known_orphans,
        "{renderer:?}: we put ink where an independent rasterizer finds none — expected the \
         {known_orphans} known `'8'` texels, got {}:\n{}",
        orphans.len(),
        orphans.join("\n")
    );
}
