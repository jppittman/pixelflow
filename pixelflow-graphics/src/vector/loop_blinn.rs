//! Coverage of an outline as a [`Kernel`]: **the exact area of the pixel
//! under ink**, written in closed form.
//!
//! ## The formula
//!
//! A glyph is a finite set of pieces, each a quadratic arc that turns back
//! on neither axis. Its coverage at the pixel about the sample `s` is
//!
//! ```text
//! F(s)     = Σ_p σ_p · A_p(s)          the pixel's signed area under ink
//! coverage = min(|F|, 1)
//! ```
//!
//! `A_p` is the area of the pixel left of piece `p` within the piece's own
//! band of rows, and `σ_p` the direction it runs, `+1` toward `+Y`. The sum
//! is the winding number integrated over the pixel — Green's theorem, one
//! piece at a time — so a pixel deep inside reads `1`, one outside `0`, and
//! one on an edge the fraction of it the ink covers: the area, not a ramp on
//! a distance. Where contours overlap, `|F|` reaches 2 and the clamp folds
//! it, which is FreeType's approximation and accepted as such: a pixel where
//! two edges of two overlapping contours cross reads the overlap of two
//! fractions as one.
//!
//! ## Each term is written as its closed form
//!
//! `A_p` is a polynomial in the arc's own parameter, read between four
//! square roots: where the arc enters and leaves the pixel's rows, and
//! where it reaches the pixel's left and right edges
//! (`clamped_box_area` in `loop_blinn/formula.rs`, which carries the
//! derivation). It is the
//! trapezoid-and-cover accumulation of FreeType and font-rs, per pixel and
//! exact on a curve. A line is the arc whose bend is zero, so every piece
//! has the same term, and a glyph is **one fold with one body** over a table
//! of rows.
//!
//! The term is written, not derived. It used to be written as the integral
//! it is — `σ·area(χ).at(X, S·Y)`, `χ` the region left of the arc — and
//! closed by e-graph rules, which made a glyph's correctness a property of
//! the saturation budget. Under the flat class cap the rules stopped
//! closing past a few dozen integrals in one graph, and the one-point
//! quadrature legalized in their place point-sampled every edge it
//! reached, with coverage still in range and ink still where it was: a
//! 94-glyph run read up to 0.43 off before its folds shared one body
//! (docs/results/2026-09-23-glyph-is-a-formula.md, §3). A closed form has
//! no such dependence: whatever saturation does or does not reach, it
//! rewrites an area into an equal area. The integral, the rules and the
//! quadrature have since been deleted from the IR and the e-graph: there is
//! nothing left to write a glyph with but its formula.
//!
//! `τ` is `monotone_root` (`loop_blinn/formula.rs`), the one definition.
//! Each control-polygon step is floored at `0` in the kernel — the
//! certificate that makes the arc rise for *any* number a table holds, so
//! the closed form's case analysis holds whatever the row. The host's split
//! (`MonotoneQuad`, in `vector/monotone.rs`) is what makes the certified arc
//! the glyph's arc.
//!
//! ## The host orients every piece
//!
//! A quadratic is cut at its interior extrema, and each monotone arc is
//! turned so both coordinates rise: reversed if `x` falls (`ρ = −1`), then
//! reflected in `y` if `y` falls (`S = −1`), with `σ = ρ·S`. The kernel reads
//! the reflected arc at `S·Y` — the pixel is symmetric, so the reflected
//! pixel is the same pixel. A horizontal piece crosses no row and bounds no
//! area; it contributes exactly `0` and is dropped.
//!
//! ## Where a term is zero
//!
//! A piece's term is `0` wherever the pixel misses the piece's band, so the
//! body is cut to it — the band dilated by the pixel's half-height, in
//! screen `Y` — by an `If` whose mask depends on the row and the piece
//! alone. That is an identity of the formula, and its mask is uniform over
//! a batch: the shape a guard can jump, for every row the piece does not
//! reach. The same reasoning one level up: `F` is `0` outside the outline's
//! box dilated by half a pixel, so [`glyph`] cuts its kernel to the box
//! dilated by [`RAMP_REACH`] and reports that box as its [`Support`].
//!
//! ## Exactly 0, exactly 1
//!
//! The pieces' bands telescope only to an `f32` ulp — a piece's end is
//! computed, the next piece's start is stored — so a pixel wholly inside
//! reads `1` only to a few ulps. Coverage within [`COVERAGE_SNAP`] of `0`
//! or `1` is snapped to it: a quarter of an 8-bit step, far above that
//! rounding and far below anything a frame can show.
//!
//! The module keeps its name from the Loop–Blinn glyph it replaced
//! (docs/archive/plans/2026-09-08-loop-blinn-glyph.md): an exact winding number and
//! a ramp on the distance to the nearest edge, two folds where this is one.

use super::monotone::MonotoneQuad;
use super::outline::{Outline, Point, Segment};
use pixelflow_core::{
    DiscreteManifold, DiscreteParam, IndexRange, Kernel, Lattice, Manifold, Monoid, ScheduleParam,
    ScheduleRange, Uniform,
};
use std::sync::Arc;

/// How far coverage can reach past the outline, in the frame the kernel is
/// built in. The pixel is a unit square about the sample, so half a unit is
/// the analytic reach; a whole unit keeps the bound a whole pixel when that
/// frame is the screen, at no cost — the mask sits where every term is
/// already exactly zero.
pub const RAMP_REACH: f32 = 1.0;

/// Coverage this close to `0` or `1` is `0` or `1`: `2⁻¹⁰`, a quarter of an
/// 8-bit step.
///
/// The ends have to be exact. A pixel deep inside a glyph is `1`, not
/// `1 − 2⁻²⁰` — the frame's pack truncates, so the second is byte 254 — and
/// the pieces' bands telescope only to an ulp of the coordinates they
/// share. Measured before the snap: interior texels off by up to `1.9e-6`
/// (the step-5 design's gate prediction). The snap is an `If` on the
/// finished coverage, which no rewrite rule touches.
pub const COVERAGE_SNAP: f32 = 1.0 / 1024.0;

/// A segment whose ends are closer than this is dropped: a line that short
/// covers nothing, and a quadratic whose ends coincide retraces itself and
/// encloses no area — cut at its turn, its two halves would cancel only to
/// rounding.
const ZERO_LENGTH: f64 = 1e-6;

use formula::PIXEL_HALF;

// ═══════════════════════════════════════════════════════════════════════════
// The glyph, and the box outside which it is exactly zero
// ═══════════════════════════════════════════════════════════════════════════

/// A coverage kernel's signed area together with the box outside which it
/// is exactly zero. They travel together because they are derived together
/// — a support restated separately from the composition it describes is a
/// future divergence.
///
/// **The signed area, not the coverage.** Coverage is not additive —
/// summing two glyphs' coverages reaches 2 where their ink overlaps, and 2
/// is not a coverage — so a glyph that could only offer its finished
/// coverage could not compose. The signed area *is* additive, and zero
/// outside every closed contour, so keeping it until the last step is what
/// makes a run a glyph (docs/archive/plans/2026-09-09-a-run-is-a-glyph.md).
///
/// The area reads one piece table at its fold's binder ([`glyph`]); the
/// table's data travels with the kernel itself (`Kernel::with_buffer_data`),
/// so there is no separate binding a caller must keep paired with it.
#[derive(Clone)]
pub struct Glyph {
    /// Zero outside every contour — which is what lets [`Self::over`] mask
    /// it to a box and lose nothing.
    area: SignedArea,
    /// Where it can be nonzero.
    pub support: Support,
}

impl Glyph {
    /// The identity of [`Self::over`]: no ink anywhere. `text("")` is this.
    #[must_use]
    pub fn empty() -> Self {
        Self {
            area: SignedArea::zero(),
            support: Support::EMPTY,
        }
    }

    /// **The one exit.** Coverage, cut to the support so the box's claim
    /// (zero outside it) travels with the kernel under a later `at` rather
    /// than holding only where the terms happen to vanish.
    ///
    /// **Correct under translation only.** The coverage is the area of the
    /// frame's unit pixel under ink, written in closed form in the frame the
    /// outline was built in. A translating `at` moves that pixel and is
    /// exact. A scaling, rotating or warping `at` still evaluates the area of
    /// a unit pixel of the glyph's own frame, which is no longer the pixel
    /// being drawn, so the coverage is wrong and nothing reports it. Apply
    /// every scale to the outline on the host before building the glyph; for
    /// coverage that must follow a map, use
    /// [`Outline::coverage`](crate::vector::outline::Outline::coverage) and
    /// pull that back, which carries the pixel's footprint through the map.
    ///
    /// A method rather than a field because it is derived: two glyphs
    /// compose through [`Self::over`] on the signed area, and a stored
    /// coverage would be a second representation to keep in step.
    #[must_use]
    pub fn kernel(&self) -> Kernel {
        self.kernel_for(FillRule::NonZero)
    }

    /// [`Self::kernel`] under `rule`: which windings count as ink.
    #[must_use]
    pub fn kernel_for(&self, rule: FillRule) -> Kernel {
        self.support
            .contains()
            .select(rule.coverage(&self.area), constant(0.0))
    }

    /// Paint the glyph with two continuous materials. Fractional coverage
    /// blends inside the support. Outside it the entire ink arm can be skipped.
    /// Like [`Self::kernel`], the result is correct under translation only.
    #[must_use]
    pub fn paint(
        &self,
        ink: impl Into<crate::colors::Rgba>,
        paper: impl Into<crate::colors::Rgba>,
    ) -> crate::colors::Rgba {
        let paper = paper.into();
        ink.into()
            .mix(coverage(&self.area), &paper)
            .select(&self.support.contains(), &paper)
    }

    /// **Glyphs form a monoid, and this is its operation.** Signed areas
    /// sum and supports union — each componentwise, so the whole is
    /// associative and commutative and a run's coverage does not depend on
    /// the order its characters were laid out in.
    ///
    /// Each contributor is masked to its own support first, and that is
    /// *exact*, not an approximation: a closed contour's signed area is
    /// **0** at every pixel its box does not reach (`Contour::new` refusing
    /// an open contour is what licenses this), and `Support::around`
    /// dilates the box past the pixel's own reach.
    ///
    /// The mask is also the *binning*: structurally every character is still
    /// in the graph — `If` is dispatch and both arms stay live — but a
    /// SIMD batch is adjacent pixels almost always inside one character's
    /// box, so the emitter's guard can skip the rest.
    #[must_use]
    pub fn over(glyphs: &[Glyph]) -> Self {
        let mut areas = Vec::with_capacity(glyphs.len());
        let mut support = Support::EMPTY;
        for g in glyphs {
            areas.push(g.area.masked(&g.support.contains()));
            support = support.union(g.support);
        }
        Self {
            area: SignedArea::sum(&areas),
            support,
        }
    }

    /// Tabulate the glyph field, including its captured coefficients.
    #[must_use]
    pub fn bake(&self, kernel: &Kernel, lattice: Lattice) -> DiscreteManifold {
        lattice.bake(kernel)
    }
}

/// **The box outside which a coverage [`Kernel`] is exactly zero.**
///
/// The outline's bounding box dilated by [`RAMP_REACH`], in the frame the
/// kernel was built in; [`glyph`] cuts its kernel to this box, so the claim
/// holds under any coordinate warp and not only where the terms' own
/// vanishing makes it true. Coordinates are `[x0, y0, x1, y1]`; a box with
/// no area is [`Support::EMPTY`] and meets nothing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Support([f32; 4]);

impl Support {
    /// No support at all: a glyph with no outline is the constant 0 everywhere.
    pub const EMPTY: Self = Self([0.0, 0.0, 0.0, 0.0]);

    /// The bounding box `[x0, y0, x1, y1]` dilated by [`RAMP_REACH`].
    fn around([x0, y0, x1, y1]: [f32; 4]) -> Self {
        Self([
            x0 - RAMP_REACH,
            y0 - RAMP_REACH,
            x1 + RAMP_REACH,
            y1 + RAMP_REACH,
        ])
    }

    /// `[x0, y0, x1, y1]`.
    #[must_use]
    pub fn bounds(self) -> [f32; 4] {
        self.0
    }

    /// Whether the box encloses no samples.
    #[must_use]
    pub fn is_empty(self) -> bool {
        self.0[2] <= self.0[0] || self.0[3] <= self.0[1]
    }

    /// The mask that is set exactly inside this box — the binning test, and
    /// the cut [`Glyph::kernel`] applies so the box's claim survives a warp.
    ///
    /// **The four edges are arguments, not constants**, and that is the whole
    /// reason a font needs so few programs. A box spelled as four `Const`
    /// leaves is *data living in the program*: the key `canonical` builds
    /// digests a `Const`'s bits, so two glyphs alike in every other way
    /// compiled to two different regions, and 95 ASCII glyphs minted 90
    /// distinct programs. A `Uniform` keys by its **dense slot** — "the
    /// default is the block's business, not the code's" — so the same glyphs
    /// now share one region per shape and differ only in the block bound
    /// beside it.
    ///
    /// Minting here rather than storing handles on `Self` keeps [`Support`] a
    /// plain geometric value (`Copy`, comparable, `const`-constructible), and
    /// puts the mint at the one point where the box stops being host data and
    /// becomes program. Two calls on one box are therefore two argument sets,
    /// exactly as [`Uniform`]'s own contract says; each call site below makes
    /// one call per box, which is the arity that means.
    ///
    /// The defaults carry the box, so nothing downstream binds a block: a
    /// `Manifold` reads its own `defaults` off the link it was compiled
    /// against, and `bind` binds every argument at its default.
    fn contains(self) -> Kernel {
        let edges = self.0.map(Uniform::new);
        box_contains(&edges)
    }

    /// The smallest box containing both — the support of two glyphs laid
    /// side by side. Empty is the identity, which is what makes
    /// [`Glyph::over`] a monoid on this component too.
    #[must_use]
    fn union(self, other: Self) -> Self {
        match (self.is_empty(), other.is_empty()) {
            (true, _) => other,
            (_, true) => self,
            _ => Self([
                self.0[0].min(other.0[0]),
                self.0[1].min(other.0[1]),
                self.0[2].max(other.0[2]),
                self.0[3].max(other.0[3]),
            ]),
        }
    }
}

/// The coverage of `outline` as ONE kernel over the whole plane, in the
/// outline's own frame, together with its [`Support`].
///
/// Every piece contributes at every sample whose row its band reaches, so
/// the cost is linear in the outline's piece count. The fold's upper bound
/// is a [`ScheduleParam`] (binding stage `Schedule`, distinct from a
/// per-frame [`Uniform`]) and every outline up to [`PIECE_TABLE_CAPACITY`]
/// pieces shares the same table extent, so all font glyphs share ONE compiled
/// program with zero recompiles and execute only their exact piece count.
/// The kernel is cut to its support by a mask whose false arm is the literal
/// 0, so it composes into a larger scene as a guardable arm.
#[must_use]
pub fn glyph(outline: &Outline) -> Glyph {
    let glyph_pieces = pieces(outline);
    let (Some(bounds), false) = (outline.bounds(), glyph_pieces.is_empty()) else {
        return Glyph::empty();
    };
    let count =
        u32::try_from(glyph_pieces.len()).expect("an outline has far fewer pieces than u32::MAX");
    let height = glyph_pieces.len().max(PIECE_TABLE_CAPACITY);
    let rows = pack_piece_rows(&glyph_pieces, height);
    let table = DiscreteManifold::new(rows, PIECE_ROW_COLS, height).kernel();
    let count_bound = ScheduleParam::new(count);
    let area = SignedArea(Kernel::over_schedule(Monoid::SUM, count_bound, |i| {
        piece_term(&row_at(&table, i))
    }));
    Glyph {
        area,
        support: Support::around(bounds),
    }
}

/// The coverage of several outlines as ONE [`Glyph`], each keeping its own
/// bounding box so a sample pays only for the outlines whose box contains it.
///
/// Outlines share one coefficient table. Each fold ranges over its own
/// rows via [`ScheduleParam`] bounds, with no padding rows, so repeated
/// glyphs reuse the same data and expression body.
///
/// [`glyph`] is this at one outline.
#[must_use]
pub fn run(outlines: &[Outline]) -> Glyph {
    if let [single] = outlines {
        return glyph(single);
    }
    // Host side: every outline's rows appended into one table, and the row
    // range plus bounding box each will fold over.
    let mut rows: Vec<f32> = Vec::new();
    let mut spans: Vec<(u32, u32, [f32; 4])> = Vec::new();
    for outline in outlines {
        let glyph_pieces = pieces(outline);
        let (Some(bounds), false) = (outline.bounds(), glyph_pieces.is_empty()) else {
            continue;
        };
        let start = u32::try_from(rows.len() / PIECE_ROW_COLS)
            .expect("a run has far fewer pieces than u32::MAX");
        let count = u32::try_from(glyph_pieces.len())
            .expect("an outline has far fewer pieces than u32::MAX");
        rows.extend(glyph_pieces.iter().flat_map(|p| piece_row(*p)));
        spans.push((start, count, bounds));
    }
    if spans.is_empty() {
        return Glyph::empty();
    }

    // `DiscreteManifold::new` mints the table's own identity and `.kernel()`
    // seeds the fragment with the piece data itself
    // (`Kernel::with_buffer_data`), so the data travels with every fold below
    // rather than riding beside them in a field a caller has to keep paired.
    // Every span reads the same identity, so they bind one slot between them.
    let height = rows.len() / PIECE_ROW_COLS;
    let table = DiscreteManifold::new(rows, PIECE_ROW_COLS, height).kernel();

    let placed: Vec<Glyph> = spans
        .iter()
        .map(|&(start, count, bounds)| {
            let lo = ScheduleParam::new(start);
            let hi = ScheduleParam::new(start + count);
            let area = SignedArea(Kernel::over_schedule(
                Monoid::SUM,
                ScheduleRange::new(lo, hi),
                |i| piece_term(&row_at(&table, i)),
            ));
            Glyph {
                area,
                support: Support::around(bounds),
            }
        })
        .collect();
    Glyph::over(&placed)
}

#[derive(Clone, Copy)]
enum SampleOrigin {
    Corner,
    Center,
}

/// One compiled glyph coverage program for a fixed `[width, height]` tile
/// extent, reused across every glyph regardless of its piece count.
///
/// The piece loop's upper bound (`count`) is a [`ScheduleParam`] (binding
/// stage `Schedule`, distinct from per-frame [`Uniform`]s), the glyph's
/// support box (`[x0, y0, x1, y1]`) travels as [`Uniform`]s, and the oriented
/// monotone piece rows travel through one [`DiscreteParam`]. Baking different
/// glyphs rebinds the schedule count, table, and support box and collapses
/// the exact same compiled [`Manifold`] with zero recompiles.
pub struct GlyphProgram {
    manifold: Manifold,
    pieces: DiscreteParam,
    count: ScheduleParam,
    bounds: [Uniform; 4],
    extent: [usize; 2],
    rule: FillRule,
    sample: SampleOrigin,
}

struct GlyphBindings {
    count: u32,
    support: [f32; 4],
    rows: Vec<f32>,
}

impl GlyphProgram {
    /// Compile ONE glyph coverage program for `extent = [width, height]`
    /// sampled at integer coordinates `(X, Y)` under [`FillRule::NonZero`].
    #[must_use]
    pub fn new(extent: [u32; 2]) -> Self {
        Self::compile(extent, FillRule::NonZero, SampleOrigin::Corner)
    }

    /// Compile ONE glyph coverage program for `extent = [width, height]`
    /// sampled at pixel centers `(X + 0.5, Y + 0.5)` under [`FillRule::NonZero`],
    /// matching [`crate::fonts::GlyphAtlas`] tiles.
    #[must_use]
    pub fn centered(extent: [u32; 2]) -> Self {
        Self::compile(extent, FillRule::NonZero, SampleOrigin::Center)
    }

    /// Compile ONE glyph coverage program for `extent = [width, height]`
    /// sampled at integer coordinates `(X, Y)` under `rule`.
    #[must_use]
    pub fn with_rule(extent: [u32; 2], rule: FillRule) -> Self {
        Self::compile(extent, rule, SampleOrigin::Corner)
    }

    /// Compile ONE glyph coverage program for `extent = [width, height]`
    /// sampled at pixel centers `(X + 0.5, Y + 0.5)` under `rule`.
    #[must_use]
    pub fn centered_with_rule(extent: [u32; 2], rule: FillRule) -> Self {
        Self::compile(extent, rule, SampleOrigin::Center)
    }

    fn compile(extent: [u32; 2], rule: FillRule, sample: SampleOrigin) -> Self {
        assert!(
            extent[0] > 0 && extent[1] > 0,
            "empty glyph program extent: {extent:?}"
        );
        let pieces = DiscreteParam::new([PIECE_ROW_COLS as u32, PIECE_TABLE_CAPACITY as u32]);
        let table = pieces.nearest();
        let count = ScheduleParam::new(0);
        let bounds = [0.0f32; 4].map(Uniform::new);

        let area = SignedArea(Kernel::over_schedule(Monoid::SUM, count, |i| {
            piece_term(&row_at(&table, i))
        }));
        let mut kernel = box_contains(&bounds).select(rule.coverage(&area), constant(0.0));
        if matches!(sample, SampleOrigin::Center) {
            let half = constant(PIXEL_HALF);
            kernel = kernel.at(Kernel::x().add(&half), Kernel::y().add(&half));
        }
        let manifold = Lattice::new(extent).compile(&kernel);
        Self {
            manifold,
            pieces,
            count,
            bounds,
            extent: [extent[0] as usize, extent[1] as usize],
            rule,
            sample,
        }
    }

    /// The single compiled [`Manifold`] reused by every [`Self::bake`] call.
    #[must_use]
    pub fn manifold(&self) -> &Manifold {
        &self.manifold
    }

    /// Bake `outline`'s coverage into a fresh `width × height` buffer by
    /// rebinding the piece table, schedule count, and support uniforms — zero
    /// recompiles for any outline up to [`PIECE_TABLE_CAPACITY`] pieces.
    #[must_use]
    pub fn bake(&self, outline: &Outline) -> Vec<f32> {
        let mut out = vec![0.0f32; self.extent[0] * self.extent[1]];
        self.bake_into(outline, &mut out);
        out
    }

    /// Bake `outline`'s coverage into `out` (row-major, length ≥ `width × height`).
    pub fn bake_into(&self, outline: &Outline, out: &mut [f32]) {
        let glyph_pieces = pieces(outline);
        let (Some(raw_bounds), false) = (outline.bounds(), glyph_pieces.is_empty()) else {
            // Empty outline (e.g. space): execute the exact same compiled
            // manifold with schedule count = 0 and an empty support box.
            let rows = vec![0.0f32; PIECE_TABLE_CAPACITY * PIECE_ROW_COLS];
            self.collapse_bound(
                GlyphBindings {
                    count: 0,
                    support: [0.0, 0.0, -1.0, -1.0],
                    rows,
                },
                out,
            );
            return;
        };
        if glyph_pieces.len() > PIECE_TABLE_CAPACITY {
            let mut kernel = glyph(outline).kernel_for(self.rule);
            if matches!(self.sample, SampleOrigin::Center) {
                let half = constant(PIXEL_HALF);
                kernel = kernel.at(Kernel::x().add(&half), Kernel::y().add(&half));
            }
            let compiled = Lattice::new(
                self.extent
                    .map(|n| u32::try_from(n).expect("glyph extent fits u32")),
            )
            .compile(&kernel);
            self.write(&compiled, out);
            return;
        }
        let rows = pack_piece_rows(&glyph_pieces, PIECE_TABLE_CAPACITY);
        let support = Support::around(raw_bounds).bounds();
        let count = u32::try_from(glyph_pieces.len())
            .expect("an outline has far fewer pieces than u32::MAX");
        self.collapse_bound(
            GlyphBindings {
                count,
                support,
                rows,
            },
            out,
        );
    }

    fn write(&self, program: &Manifold, out: &mut [f32]) {
        let [width, height] = self.extent;
        let n = width.checked_mul(height).expect("glyph plane overflow");
        Lattice::from_buffer(IndexRange::new(0, 0, width, height), &mut out[..n]).collapse(program);
    }

    fn collapse_bound(&self, bindings: GlyphBindings, out: &mut [f32]) {
        let scheduled = self
            .manifold
            .with_schedule_params(&[(self.count, bindings.count)]);
        let mut block = scheduled.block();
        for (uniform, edge) in self.bounds.into_iter().zip(bindings.support) {
            block
                .set(uniform, edge)
                .expect("glyph support bound uniform is finite");
        }
        let bound = scheduled
            .with_uniforms(&block)
            .with_inputs(&[self.pieces.snapshot(Arc::new(bindings.rows))]);
        self.write(&bound, out);
    }
}

fn box_contains(edges: &[Uniform; 4]) -> Kernel {
    let [x0, y0, x1, y1] = edges;
    Kernel::x()
        .ge(&x0.kernel())
        .and(&Kernel::x().le(&x1.kernel()))
        .and(&Kernel::y().ge(&y0.kernel()))
        .and(&Kernel::y().le(&y1.kernel()))
}

fn pack_piece_rows(glyph_pieces: &[Piece], height: usize) -> Vec<f32> {
    let mut rows = vec![0.0f32; height * PIECE_ROW_COLS];
    for (idx, piece) in glyph_pieces.iter().enumerate() {
        let start = idx * PIECE_ROW_COLS;
        rows[start..start + PIECE_ROW_COLS].copy_from_slice(&piece_row(*piece));
    }
    rows
}

// ═══════════════════════════════════════════════════════════════════════════
// Host geometry: the outline as oriented monotone arcs, in f64
// ═══════════════════════════════════════════════════════════════════════════

type P = [f64; 2];

fn wide([x, y]: Point) -> P {
    [f64::from(x), f64::from(y)]
}

fn distance(a: P, b: P) -> f64 {
    (b[0] - a[0]).hypot(b[1] - a[1])
}

/// One monotone arc of the outline, turned so both of its coordinates rise:
/// the numbers one row of the table holds.
#[derive(Clone, Copy, Debug)]
struct Piece {
    /// `p₀`, its `y` reflected by [`Self::reflect`].
    start: P,
    /// `p₁ − p₀`, oriented: neither component negative.
    first: P,
    /// `p₂ − p₁`, oriented: neither component negative.
    second: P,
    /// `σ = ρ·S`: `+1` where the outline runs toward `+Y` along this piece,
    /// `−1` where it runs toward `−Y` — the winding a ray to `+X` picks up
    /// crossing it.
    sigma: f64,
    /// `S`: `−1` where `y` was reflected to make it rise, else `+1`.
    reflect: f64,
    /// `[min, max]` of its `y` on the screen, unreflected.
    rows: [f64; 2],
}

impl Piece {
    /// The monotone arc `arc`, turned so `x` and `y` rise — or `None` for a
    /// horizontal one, which crosses no row and bounds no area.
    ///
    /// Reversed if `x` falls (`ρ = −1`): the arc is the same curve run the
    /// other way, so its steps swap and change sign. Then reflected in `y` if
    /// `y` falls (`S = −1`). Both keep a monotone arc monotone, and after
    /// both every step is non-negative — which is exactly the certificate
    /// the kernel floors each step with, so the floor never moves a real
    /// row.
    fn oriented(arc: MonotoneQuad) -> Option<Self> {
        let [p0, p1, p2] = arc.points();
        // Monotone in `y`, so the control point's `y` lies between the ends'.
        if p0[1] == p2[1] {
            return None;
        }
        let (rho, [p0, p2]) = match p2[0] < p0[0] {
            true => (-1.0, [p2, p0]),
            false => (1.0, [p0, p2]),
        };
        let s = match p2[1] < p0[1] {
            true => -1.0,
            false => 1.0,
        };
        Some(Self {
            start: [p0[0], s * p0[1]],
            first: [p1[0] - p0[0], s * (p1[1] - p0[1])],
            second: [p2[0] - p1[0], s * (p2[1] - p1[1])],
            sigma: rho * s,
            reflect: s,
            rows: [p0[1].min(p2[1]), p0[1].max(p2[1])],
        })
    }
}

/// How many oriented monotone arc pieces [`glyph`] splits `outline` into.
#[must_use]
pub fn piece_count(outline: &Outline) -> usize {
    pieces(outline).len()
}

/// `outline` as oriented monotone arcs, every contour's in order.
///
/// A line is the quadratic whose control point is its midpoint — monotone
/// already, and cut by nothing. A quadratic is cut at its interior extrema
/// ([`MonotoneQuad::split`]) — after dropping it if its ends coincide, since
/// such a curve retraces itself, encloses nothing, and has a cusp on both
/// axes that the cut would turn into two halves cancelling only to rounding.
fn pieces(outline: &Outline) -> Vec<Piece> {
    let mut out = Vec::new();
    for segment in outline.segments() {
        let [p0, p1, p2] = match segment {
            Segment::Line { from, to } => {
                let (a, b) = (wide(from), wide(to));
                [a, [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])], b]
            }
            Segment::Quad { from, control, to } => [wide(from), wide(control), wide(to)],
        };
        if distance(p0, p2) < ZERO_LENGTH {
            continue;
        }
        out.extend(
            MonotoneQuad::split(p0, p1, p2)
                .into_iter()
                .filter_map(Piece::oriented),
        );
    }
    out
}

// ═══════════════════════════════════════════════════════════════════════════
// The kernel
// ═══════════════════════════════════════════════════════════════════════════

fn constant(v: f32) -> Kernel {
    Kernel::constant(v)
}

/// **The signed area of the pixel under ink**: the winding number
/// integrated over the pixel, summed from every piece's term.
///
/// Additive, and zero outside every closed contour — the two facts that
/// make a run of glyphs one glyph ([`Glyph::over`]).
#[derive(Clone)]
struct SignedArea(Kernel);

impl SignedArea {
    /// No ink, and the identity of the sum.
    fn zero() -> Self {
        Self(constant(0.0))
    }

    fn sum(terms: &[SignedArea]) -> Self {
        let raw: Vec<Kernel> = terms.iter().map(|a| a.0.clone()).collect();
        Self(Kernel::fold(Monoid::SUM, &raw))
    }

    /// This area where `inside` holds, [`SignedArea::zero`] elsewhere —
    /// exact wherever the area is already zero outside `inside`.
    fn masked(&self, inside: &Kernel) -> Self {
        Self(inside.select(&self.0, constant(0.0)))
    }
}

/// Coverage, from the signed area: `min(|F|, 1)`, with the ends snapped
/// ([`COVERAGE_SNAP`]).
fn coverage(area: &SignedArea) -> Kernel {
    snapped(area.0.abs().min(&constant(1.0)))
}

/// **Which windings are ink.** The signed area `F` integrates the winding
/// number over the pixel; a rule is the function that turns it into the
/// fraction of the pixel inside.
///
/// Both are exact on a pixel that one edge crosses, and both approximate a
/// pixel two edges of different windings cross, as [`coverage`]'s clamp does.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum FillRule {
    /// Ink wherever the winding is not zero: `min(|F|, 1)`.
    #[default]
    NonZero,
    /// Ink wherever the winding is odd: the distance from `F` to the
    /// nearest even integer, `|F − 2·⌊F/2 + ½⌋|`, which is `|F|` between
    /// winding 0 and 1 and `2 − F` between 1 and 2, where a hole begins.
    EvenOdd,
}

impl FillRule {
    fn coverage(self, area: &SignedArea) -> Kernel {
        match self {
            Self::NonZero => coverage(area),
            Self::EvenOdd => {
                let half = constant(0.5);
                let even = area.0.mul(&half).add(&half).floor().mul(&constant(2.0));
                snapped(area.0.sub(&even).abs())
            }
        }
    }
}

/// A coverage in `[0, 1]` with the endpoint snap: within [`COVERAGE_SNAP`]
/// of either end reads as that end exactly.
fn snapped(c: Kernel) -> Kernel {
    let (zero, one) = (constant(0.0), constant(1.0));
    let full = c.ge(&constant(1.0 - COVERAGE_SNAP));
    let empty = c.le(&constant(COVERAGE_SNAP));
    full.select(&one, empty.select(&zero, &c))
}

// ─────────────────────────────────────────────────────────────────────────
// The piece row: one layout, one body
// ─────────────────────────────────────────────────────────────────────────
//
// Every term below reads a piece's numbers **by column**, from a bound table
// at the fold's binder, so a glyph is one fold with a fixed body rather than
// one arena fragment per piece: [`glyph`]'s `Kernel::over_values` is the
// signed area, and row `i` of the table is piece `i`, bounded at runtime by
// a `Uniform` piece count. The [`Coeff`] indirection is what keeps the read
// one definition regardless of which kind of row is asking.
//
// **A row always evaluates**, and every distinction a piece could carry is a
// number: a line is the arc whose two steps are equal (bend `0`).

/// `x₀`, the oriented arc's start.
const COL_X0: usize = 0;
/// `p₁.x − p₀.x`, the first step in `x`: never negative.
const COL_E0X: usize = 1;
/// `p₂.x − p₁.x`, the second step in `x`: never negative.
const COL_E1X: usize = 2;
/// `S·y₀`, the oriented arc's start, reflected.
const COL_Y0: usize = 3;
/// `S·(p₁.y − p₀.y)`, the first step in `y`: never negative.
const COL_E0Y: usize = 4;
/// `S·(p₂.y − p₁.y)`, the second step in `y`: never negative.
const COL_E1Y: usize = 5;
/// `σ`, the direction the outline runs along the piece: `±1`.
const COL_SIGMA: usize = 6;
/// `S`, the reflection the arc is read under: `±1`.
const COL_S: usize = 7;
/// The lowest screen `Y` a pixel reaching the piece can be sampled at: the
/// piece's band less half a pixel, rounded down.
const COL_ROWS_LO: usize = 8;
/// The highest: the band plus half a pixel, rounded up.
const COL_ROWS_HI: usize = 9;
/// Columns in one piece's row: `x₀, e₀ₓ, e₁ₓ, S·y₀, e₀ᵧ, e₁ᵧ, σ, S,
/// rows_lo, rows_hi`.
const PIECE_ROW_COLS: usize = 10;

/// One piece's row, column `k`, as a [`Kernel`] — a bound-table read at the
/// fold's binder. See the module section above.
type Coeff<'a> = &'a dyn Fn(usize) -> Kernel;

/// Piece `i`'s row, column by column: the one [`Coeff`] the fold reads
/// through, `i` being the fold's own reduce binder.
fn row_at<'a>(table: &'a Kernel, i: &'a Kernel) -> impl Fn(usize) -> Kernel + 'a {
    move |k| table.at(Kernel::constant(k as f32), i)
}

/// **One piece's term**: `σ·A(X, S·Y)` where the pixel's rows reach the
/// piece, `0` where they do not — `A` the area of the pixel left of the arc
/// within its band (`formula::clamped_box_area`).
///
/// The arc is read reflected, at `S·Y`; the pixel is symmetric, so the
/// pixel about `(X, S·Y)` in the reflected frame is the pixel about
/// `(X, Y)` on the screen.
///
/// The cut to the rows is an identity — outside them the term is exactly
/// `0` — and its mask depends on the row and the piece alone, uniform over
/// a batch: an `If` a guard may lower to a jump over the whole body.
fn piece_term(c: Coeff) -> Kernel {
    formula::piece_term(core::array::from_fn(c))
}

/// `value` rounded to `f32` toward `−∞`.
fn f32_down(value: f64) -> f32 {
    let rounded = value as f32;
    match f64::from(rounded) > value {
        true => rounded.next_down(),
        false => rounded,
    }
}

/// `value` rounded to `f32` toward `+∞`.
fn f32_up(value: f64) -> f32 {
    let rounded = value as f32;
    match f64::from(rounded) < value {
        true => rounded.next_up(),
        false => rounded,
    }
}

/// One piece's row in the coefficient table (host-side, `f32`) — see the
/// column layout above.
///
/// The band's rows are rounded outward, so the cut in [`piece_term`] can
/// only be wider than the band, never narrower — it stays an identity.
fn piece_row(piece: Piece) -> [f32; PIECE_ROW_COLS] {
    let mut row = [0.0f32; PIECE_ROW_COLS];
    row[COL_X0] = piece.start[0] as f32;
    row[COL_E0X] = piece.first[0] as f32;
    row[COL_E1X] = piece.second[0] as f32;
    row[COL_Y0] = piece.start[1] as f32;
    row[COL_E0Y] = piece.first[1] as f32;
    row[COL_E1Y] = piece.second[1] as f32;
    row[COL_SIGMA] = piece.sigma as f32;
    row[COL_S] = piece.reflect as f32;
    row[COL_ROWS_LO] = f32_down(piece.rows[0] - f64::from(PIXEL_HALF));
    row[COL_ROWS_HI] = f32_up(piece.rows[1] + f64::from(PIXEL_HALF));
    debug_assert!(
        row.iter().all(|v| v.is_finite()),
        "a piece row holds a non-finite column: {row:?} from {piece:?}"
    );
    debug_assert!(
        [COL_E0X, COL_E1X, COL_E0Y, COL_E1Y]
            .iter()
            .all(|&step| row[step] >= 0.0),
        "an oriented step is negative, so the kernel's certificate would move \
         the arc: {row:?} from {piece:?}"
    );
    row
}

/// Shared row capacity of the single glyph program's piece table.
///
/// Every glyph with up to this many oriented monotone pieces (every glyph in
/// a monospace face — `'I'` has 2, `'@'` has ~55, `'⌨'` has 262) shares the
/// same buffer extent and therefore the same compiled [`Manifold`] and JIT
/// cache key. Only the first `count` rows are ever read: the fold's upper
/// bound is a runtime [`Uniform`], so unused rows cost zero loop iterations.
/// Outlines with more pieces than this fall back to an exact-fit table of
/// their own length, still using the same runtime-bounded fold.
const PIECE_TABLE_CAPACITY: usize = 1024;

mod footprint;
mod formula;
pub use footprint::{Filter, coverage_at, coverage_with};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vector::outline::Contour;

    fn outline_of(segments: Vec<Segment>) -> Outline {
        Outline {
            contours: vec![Contour::new(segments).expect("the test's contour closes")],
        }
    }

    /// A quadratic whose ends coincide encloses nothing, and is dropped
    /// before it is split — so a closed loop of one such curve is no pieces
    /// at all, rather than two halves cancelling to rounding.
    #[test]
    fn a_quadratic_whose_ends_coincide_is_dropped() {
        let loop_ = outline_of(vec![Segment::Quad {
            from: [0.0, 0.0],
            control: [5.0, 7.0],
            to: [0.0, 0.0],
        }]);
        assert!(pieces(&loop_).is_empty());
    }

    /// A horizontal piece crosses no row: dropped. A square is its two
    /// vertical sides, each oriented to rise, running opposite ways.
    #[test]
    fn a_square_is_its_two_vertical_sides() {
        let corners = [[1.0f32, 2.0], [5.0, 2.0], [5.0, 9.0], [1.0, 9.0]];
        let square = outline_of(
            (0..4)
                .map(|k| Segment::Line {
                    from: corners[k],
                    to: corners[(k + 1) % 4],
                })
                .collect(),
        );
        let sides = pieces(&square);
        assert_eq!(sides.len(), 2, "{sides:?}");
        let sigmas: Vec<f64> = sides.iter().map(|p| p.sigma).collect();
        assert_eq!(sigmas, vec![1.0, -1.0], "up the right side, down the left");
        for side in sides {
            assert_eq!(side.rows, [2.0, 9.0]);
            assert_eq!(side.first, side.second, "a line's bend is zero");
            assert!(side.first[1] > 0.0 && side.first[0] == 0.0);
        }
    }

    /// Every piece rises in both coordinates once oriented, whatever way the
    /// outline ran — and a hook, which turns back in both, is cut into
    /// three arcs.
    #[test]
    fn a_hook_is_cut_and_every_arc_rises() {
        let hook = outline_of(vec![
            Segment::Quad {
                from: [0.0, 0.0],
                control: [-100.0, 5.0],
                to: [1.0, 0.0],
            },
            Segment::Line {
                from: [1.0, 0.0],
                to: [0.0, 0.0],
            },
        ]);
        let arcs = pieces(&hook);
        assert_eq!(arcs.len(), 3, "the closing line is horizontal: {arcs:?}");
        for arc in &arcs {
            let row = piece_row(*arc);
            for step in [COL_E0X, COL_E1X, COL_E0Y, COL_E1Y] {
                assert!(row[step] >= 0.0, "{row:?}");
            }
        }
    }

    /// A schedule-bounded fold (`Kernel::over_schedule`) with a
    /// [`ScheduleParam`] count stops at the bound and ignores any trailing
    /// rows in the piece table — no padding rows are evaluated and the baked
    /// area matches the exact piece count bit-for-bit.
    #[test]
    fn runtime_count_bound_stops_at_exact_piece_count() {
        let arc = MonotoneQuad::split([0.0, 0.0], [2.0, 2.0], [4.0, 4.0])[0];
        let piece = Piece::oriented(arc).expect("a diagonal is not horizontal");
        let real = piece_row(piece);
        // A second, distinct piece row placed after the count bound that
        // would change the coverage if the loop ever ran past `count`.
        let extra = piece_row(
            Piece::oriented(MonotoneQuad::split([0.5, 0.0], [1.5, 2.0], [2.5, 4.0])[0])
                .expect("diagonal"),
        );

        let reference = {
            let table = DiscreteManifold::new(real.to_vec(), PIECE_ROW_COLS, 1).kernel();
            let area = Kernel::sum_over(1, |i| piece_term(&row_at(&table, i)));
            let bound = Manifold::compile(&area, [4, 4]);
            Lattice::frame(4, 4).collapse(&bound).into_buffer()
        };
        assert!(
            reference.iter().any(|&v| v != 0.0),
            "the real row draws nothing"
        );

        let mut rows = Vec::with_capacity(PIECE_ROW_COLS * 4);
        rows.extend_from_slice(&real);
        rows.extend_from_slice(&extra);
        rows.extend_from_slice(&extra);
        rows.extend_from_slice(&extra);
        let table = DiscreteManifold::new(rows, PIECE_ROW_COLS, 4).kernel();
        let count = ScheduleParam::new(1);
        let area = Kernel::over_schedule(Monoid::SUM, count, |i| piece_term(&row_at(&table, i)));
        let bound = Manifold::compile(&area, [4, 4]);
        let actual = Lattice::frame(4, 4).collapse(&bound).into_buffer();
        assert_eq!(
            reference, actual,
            "runtime-bounded fold must stop at count=1 and never read trailing rows"
        );
    }
}
