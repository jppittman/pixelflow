//! A glyph as geometry: closed contours of line and quadratic segments, in
//! whatever frame the caller asked for.
//!
//! Parsing a TrueType glyph produces an [`Outline`]; a rasterizer consumes
//! one. Keeping the two apart is what lets every affine map in a font — a
//! compound glyph's component placement, the em-square scale, the screen
//! flip — be applied to control points on the host, so that a coverage
//! kernel is built in the frame it will be evaluated in and its constants
//! are that frame's numbers. (It used to be the other way round: segments
//! became kernels in a normalized unit square and every transform was a
//! coordinate warp on the finished kernel.) Quadratics are closed under
//! affine maps, so nothing is lost by transforming the control points.

/// A point in the outline's frame: `[x, y]`.
pub type Point = [f32; 2];

/// One piece of a contour, with on-curve endpoints.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Segment {
    /// A straight edge.
    Line {
        /// Where it starts.
        from: Point,
        /// Where it ends.
        to: Point,
    },
    /// A quadratic Bézier: `control` is the off-curve point.
    Quad {
        /// Where it starts.
        from: Point,
        /// The off-curve control point.
        control: Point,
        /// Where it ends.
        to: Point,
    },
}

impl Segment {
    /// The on-curve point the segment starts at.
    #[must_use]
    pub fn from(self) -> Point {
        match self {
            Self::Line { from, .. } | Self::Quad { from, .. } => from,
        }
    }

    /// The on-curve point the segment ends at.
    #[must_use]
    pub fn to(self) -> Point {
        match self {
            Self::Line { to, .. } | Self::Quad { to, .. } => to,
        }
    }

    /// Every control point, in order — the polygon the segment lies inside.
    #[must_use]
    pub fn control_points(self) -> Vec<Point> {
        match self {
            Self::Line { from, to } => vec![from, to],
            Self::Quad { from, control, to } => vec![from, control, to],
        }
    }

    /// The segment's control points pushed through `m`.
    #[must_use]
    pub fn transformed(self, m: Affine) -> Self {
        match self {
            Self::Line { from, to } => Self::Line {
                from: m.apply(from),
                to: m.apply(to),
            },
            Self::Quad { from, control, to } => Self::Quad {
                from: m.apply(from),
                control: m.apply(control),
                to: m.apply(to),
            },
        }
    }
}

/// Why [`Contour::new`] refused a segment list.
///
/// A contour is the closed chain a winding computation walks — see
/// [`Contour::new`] — so every producer of one, TrueType parsing included,
/// funnels its failures through these same two cases rather than each
/// inventing its own notion of "not a contour".
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContourError {
    /// No segments at all: a boundary with no edges encloses nothing.
    Empty,
    /// Segment `at`'s [`Segment::to`] does not exactly equal the next
    /// segment's (`(at + 1) % len`) [`Segment::from`] — the chain never
    /// gets back to where it started.
    NotClosed {
        /// The segment whose `to` breaks the chain.
        at: usize,
    },
}

impl std::fmt::Display for ContourError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Empty => write!(f, "a contour needs at least one segment"),
            Self::NotClosed { at } => {
                write!(f, "segment {at} does not end where the next segment begins")
            }
        }
    }
}

impl std::error::Error for ContourError {}

/// A closed contour: each segment starts where the previous one ends, and
/// the last ends where the first starts.
#[derive(Clone, Debug, PartialEq)]
pub struct Contour {
    segments: Vec<Segment>,
}

impl Contour {
    /// Build a contour from `segments`, checking the closure a winding
    /// computation ([`loop_blinn::glyph`](super::loop_blinn::glyph)) depends
    /// on: each segment's [`Segment::to`] must exactly equal the next
    /// segment's [`Segment::from`], and the last segment's `to` must exactly
    /// equal the first segment's `from`.
    ///
    /// "Exactly" is `f32` bit equality, not a tolerance. Every point a
    /// well-formed caller passes here comes from one source — the same
    /// value read or computed once and shared by the two segments that meet
    /// there ([`Self::from_truetype_points`] and the affine map in `ttf.rs`
    /// both build segments this way) — so a real gap is a construction bug
    /// a tolerance would hide rather than catch.
    ///
    /// An empty list is refused too: it encloses nothing, so it was never a
    /// contour, and this stops that state from being called one.
    ///
    /// # Errors
    ///
    /// [`ContourError::Empty`] for no segments, [`ContourError::NotClosed`]
    /// for a chain that does not close.
    pub fn new(segments: Vec<Segment>) -> Result<Self, ContourError> {
        let n = segments.len();
        if n == 0 {
            return Err(ContourError::Empty);
        }
        for (i, s) in segments.iter().enumerate() {
            let next = segments[(i + 1) % n];
            if s.to() != next.from() {
                return Err(ContourError::NotClosed { at: i });
            }
        }
        Ok(Self { segments })
    }

    /// The segments, in the direction the font draws them.
    #[must_use]
    pub fn segments(&self) -> &[Segment] {
        &self.segments
    }

    /// The same closed curve traversed the other way. It winds −1 wherever
    /// this contour winds +1.
    ///
    /// The segments are taken in reverse order and each is run backwards,
    /// so every shared endpoint is still one shared value and the result
    /// closes exactly as `self` did.
    #[must_use]
    pub(crate) fn reversed(&self) -> Self {
        Self {
            segments: self
                .segments
                .iter()
                .rev()
                .map(|&segment| match segment {
                    Segment::Line { from, to } => Segment::Line { from: to, to: from },
                    Segment::Quad { from, control, to } => Segment::Quad {
                        from: to,
                        control,
                        to: from,
                    },
                })
                .collect(),
        }
    }
}

/// A glyph's geometry: every contour, in one frame.
///
/// Contours may overlap, self-intersect, nest, and run in either direction;
/// what an outline *means* is its winding number under the non-zero rule,
/// which is what every consumer computes.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Outline {
    /// The contours.
    pub contours: Vec<Contour>,
}

impl Outline {
    /// Start building an outline from path commands (`move_to`, `line_to`,
    /// `quad_to`, `cubic_to`, `close`, `build`).
    #[must_use]
    pub fn builder() -> OutlineBuilder {
        OutlineBuilder::default()
    }

    /// Whether there is nothing to draw. A [`Contour`] can never itself be
    /// empty ([`Contour::new`] refuses one), so an outline has nothing to
    /// draw exactly when it has no contours at all.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.contours.is_empty()
    }

    /// Every segment of every contour.
    pub fn segments(&self) -> impl Iterator<Item = Segment> + '_ {
        self.contours
            .iter()
            .flat_map(|c| c.segments().iter().copied())
    }

    /// The outline pushed through `m`.
    #[must_use]
    pub fn transformed(&self, m: Affine) -> Self {
        Self {
            contours: self
                .contours
                .iter()
                .map(|c| {
                    let segments = c.segments().iter().map(|s| s.transformed(m)).collect();
                    // `m.apply` is a deterministic function of its input
                    // bits, so the same shared endpoint that made `c` close
                    // maps to the same output on both sides and the result
                    // closes too.
                    Contour::new(segments).expect(
                        "an affine map preserves the exact equality a closed contour's \
                         shared endpoints held",
                    )
                })
                .collect(),
        }
    }

    /// The outline translated by `[dx, dy]`.
    #[must_use]
    pub fn translated(&self, [dx, dy]: Point) -> Self {
        self.transformed(Affine::translation(dx, dy))
    }

    /// Every contour of `other`, appended — the outline of a string is the
    /// outlines of its glyphs, placed.
    pub fn append(&mut self, other: Outline) {
        self.contours.extend(other.contours);
    }

    /// Every contour traversed the other way ([`Contour::reversed`]): the
    /// same ink with its winding negated.
    #[must_use]
    pub(crate) fn reversed(&self) -> Self {
        Self {
            contours: self.contours.iter().map(Contour::reversed).collect(),
        }
    }

    /// The box `[x0, y0, x1, y1]` containing every control point, which
    /// contains every curve. `None` for an empty outline.
    #[must_use]
    pub fn bounds(&self) -> Option<[f32; 4]> {
        let mut out = [
            f32::INFINITY,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
        ];
        let mut any = false;
        for [x, y] in self.segments().flat_map(Segment::control_points) {
            any = true;
            out[0] = out[0].min(x);
            out[1] = out[1].min(y);
            out[2] = out[2].max(x);
            out[3] = out[3].max(y);
        }
        any.then_some(out)
    }

    /// Exact Stokes anti-aliased coverage of this outline in its own local
    /// coordinate frame (`NonZero` fill, unit `Box` filter).
    ///
    /// Because the Jacobian derivatives `DX(X), DY(X), DX(Y), DY(Y)` stay
    /// symbolic inside the kernel, composing `.at(&map)` or `.at_xy(u, v)`
    /// on the returned [`Unit`] automatically applies the chain rule and
    /// computes the exact pixel footprint under any smooth affine or
    /// nonlinear coordinate map.
    #[must_use]
    pub fn coverage(&self) -> crate::unit::Unit {
        self.coverage_with(super::FillRule::NonZero, super::Filter::Box)
    }

    /// Stokes anti-aliased coverage of this outline in its own local coordinate
    /// frame under an explicit [`FillRule`](super::FillRule) and pixel
    /// [`Filter`](super::Filter). Compose with `.at(&map)` or `.at_xy(u, v)`
    /// to place or warp the shape with exact Jacobian anti-aliasing.
    #[must_use]
    pub fn coverage_with(&self, rule: super::FillRule, filter: super::Filter) -> crate::unit::Unit {
        let x = pixelflow_core::Kernel::x();
        let y = pixelflow_core::Kernel::y();
        crate::unit::Unit::from_unit_kernel(super::coverage_with(self, [&x, &y], rule, filter))
    }
}

/// How far, in outline units (pixels for screen-space outlines), a quadratic
/// standing in for a piece of a cubic may stray from it: a fiftieth of a pixel,
/// well under what an 8-bit coverage can show.
const CUBIC_TOLERANCE: f32 = 0.02;

/// The most quadratics one cubic becomes. The error falls as the cube of the
/// count, so this is reached only by a cubic hundreds of units long.
const MAX_QUADS_PER_CUBIC: u32 = 64;

/// The bound on the single-quadratic approximation's error is this times
/// `|P₃ − 3P₂ + 3P₁ − P₀|` (`√3 / 36`).
const CUBIC_ERROR_FACTOR: f32 = 0.048_112_52;

/// Approximate the cubic Bézier `p0 p1 p2 p3` as [`Segment::Quad`] pieces
/// within [`CUBIC_TOLERANCE`]: split into `n` equal parameter spans, `n` the
/// fewest whose bound (`CUBIC_ERROR_FACTOR · |third difference| / n³`) is
/// under tolerance, each span the quadratic through its ends whose control is
/// the classic `(3(c₁ + c₂) − a − b) / 4`.
///
/// The first piece starts at `p0` and the last ends at `p3` bit-identically,
/// preserving exact closure when chained into a [`Contour`].
pub fn push_cubic_as_quads(p0: Point, p1: Point, p2: Point, p3: Point, out: &mut Vec<Segment>) {
    let third = [0, 1].map(|i| p3[i] - 3.0 * p2[i] + 3.0 * p1[i] - p0[i]);
    let error = CUBIC_ERROR_FACTOR * third[0].hypot(third[1]);
    let n = ((error / CUBIC_TOLERANCE).cbrt().ceil() as u32).clamp(1, MAX_QUADS_PER_CUBIC);
    let at = |t: f32| -> Point {
        let s = 1.0 - t;
        [0, 1].map(|i| {
            s * s * s * p0[i]
                + 3.0 * s * s * t * p1[i]
                + 3.0 * s * t * t * p2[i]
                + t * t * t * p3[i]
        })
    };
    let tangent = |t: f32| -> Point {
        let s = 1.0 - t;
        [0, 1].map(|i| {
            3.0 * (s * s * (p1[i] - p0[i])
                + 2.0 * s * t * (p2[i] - p1[i])
                + t * t * (p3[i] - p2[i]))
        })
    };
    let mut from = p0;
    for k in 0..n {
        let (t0, t1) = (k as f32 / n as f32, (k + 1) as f32 / n as f32);
        let to = if k + 1 == n { p3 } else { at(t1) };
        // The span's own cubic control points, by its end tangents, give the
        // quadratic control.
        let h = (t1 - t0) / 3.0;
        let (d0, d1) = (tangent(t0), tangent(t1));
        let c1 = [from[0] + h * d0[0], from[1] + h * d0[1]];
        let c2 = [to[0] - h * d1[0], to[1] - h * d1[1]];
        let control = [0, 1].map(|i| (3.0 * (c1[i] + c2[i]) - from[i] - to[i]) / 4.0);
        out.push(Segment::Quad { from, control, to });
        from = to;
    }
}

/// Ergonomic builder for closed [`Outline`] paths from `move_to`, `line_to`,
/// `quad_to`, `cubic_to`, and `close` commands.
#[derive(Clone, Debug, Default)]
pub struct OutlineBuilder {
    contours: Vec<Contour>,
    segments: Vec<Segment>,
    /// `(start, cursor)` of the active contour, or `None` before the first `move_to`.
    state: Option<(Point, Point)>,
}

impl OutlineBuilder {
    /// Start a new contour at `p`, closing any open contour first.
    pub fn move_to(&mut self, p: Point) -> &mut Self {
        self.close();
        self.state = Some((p, p));
        self
    }

    /// Add a straight line from the current point to `to`.
    ///
    /// # Panics
    ///
    /// If called before [`Self::move_to`].
    pub fn line_to(&mut self, to: Point) -> &mut Self {
        let (_, cursor) = self
            .state
            .as_mut()
            .expect("OutlineBuilder::line_to called before move_to");
        if to != *cursor {
            self.segments.push(Segment::Line { from: *cursor, to });
            *cursor = to;
        }
        self
    }

    /// Add a quadratic Bézier from the current point through `control` to `to`.
    ///
    /// # Panics
    ///
    /// If called before [`Self::move_to`].
    pub fn quad_to(&mut self, control: Point, to: Point) -> &mut Self {
        let (_, cursor) = self
            .state
            .as_mut()
            .expect("OutlineBuilder::quad_to called before move_to");
        self.segments.push(Segment::Quad {
            from: *cursor,
            control,
            to,
        });
        *cursor = to;
        self
    }

    /// Add a cubic Bézier from the current point through `c1` and `c2` to `to`,
    /// subdivided into quadratics via [`push_cubic_as_quads`].
    ///
    /// # Panics
    ///
    /// If called before [`Self::move_to`].
    pub fn cubic_to(&mut self, c1: Point, c2: Point, to: Point) -> &mut Self {
        let (_, cursor) = self
            .state
            .as_mut()
            .expect("OutlineBuilder::cubic_to called before move_to");
        push_cubic_as_quads(*cursor, c1, c2, to, &mut self.segments);
        *cursor = to;
        self
    }

    /// Close the active contour back to its starting point if it has any
    /// segments, appending a closing line when `cursor != start`.
    pub fn close(&mut self) -> &mut Self {
        let Some((start, cursor)) = self.state.as_mut() else {
            return self;
        };
        if self.segments.is_empty() {
            *cursor = *start;
            return self;
        }
        if *cursor != *start {
            self.segments.push(Segment::Line {
                from: *cursor,
                to: *start,
            });
            *cursor = *start;
        }
        self.contours.push(
            Contour::new(std::mem::take(&mut self.segments)).expect(
                "every segment starts where the last ended, and the last ends at the start",
            ),
        );
        self
    }

    /// Finish building the [`Outline`], auto-closing any open contour.
    #[must_use]
    pub fn build(&mut self) -> Outline {
        self.close();
        self.state = None;
        Outline {
            contours: std::mem::take(&mut self.contours),
        }
    }
}

/// The forward affine map `x' = a·x + b·y + tx, y' = c·x + d·y + ty`, stored
/// row-major as `[a, b, c, d, tx, ty]`.
///
/// Not TrueType's order: a component's 2×2 is stored `xscale, scale01,
/// scale10, yscale`, and `scale01` multiplies `x` into `y'`, so it is this
/// map's `c` and `scale10` its `b` (`Font::compound` swaps them as it reads).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Affine(pub [f32; 6]);

impl Affine {
    /// The map that changes nothing.
    pub const IDENTITY: Self = Self([1.0, 0.0, 0.0, 1.0, 0.0, 0.0]);

    /// A pure translation.
    #[must_use]
    pub fn translation(tx: f32, ty: f32) -> Self {
        Self([1.0, 0.0, 0.0, 1.0, tx, ty])
    }

    /// `m(p)`.
    #[must_use]
    pub fn apply(self, [x, y]: Point) -> Point {
        let [a, b, c, d, tx, ty] = self.0;
        [a * x + b * y + tx, c * x + d * y + ty]
    }

    /// Whether the map reflects: its linear part has a negative
    /// determinant. A reflection turns every contour it moves inside out,
    /// so a curve that wound +1 around its ink winds −1.
    #[must_use]
    pub(crate) fn mirrors(self) -> bool {
        let [a, b, c, d, ..] = self.0;
        a * d - b * c < 0.0
    }

    /// The map that applies `self` first and then `outer`: `outer ∘ self`.
    #[must_use]
    pub fn then(self, outer: Self) -> Self {
        let [a, b, c, d, tx, ty] = self.0;
        let [oa, ob, oc, od, otx, oty] = outer.0;
        Self([
            oa * a + ob * c,
            oa * b + ob * d,
            oc * a + od * c,
            oc * b + od * d,
            oa * tx + ob * ty + otx,
            oc * tx + od * ty + oty,
        ])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every contour a font produces is closed, segment to segment: that is
    /// the property every winding computation depends on, and the implicit
    /// midpoint expansion is where it would break. [`Contour::new`] (which
    /// [`Contour::from_truetype_points`] itself routes through) already
    /// refuses anything that fails this, so a `Some` result is proof — this
    /// restates the check directly, in the caller's own terms, as the
    /// property this module exists to protect.
    fn assert_closed(contour: &Contour) {
        let n = contour.segments().len();
        for (i, s) in contour.segments().iter().enumerate() {
            let next = contour.segments()[(i + 1) % n];
            assert_eq!(
                s.to(),
                next.from(),
                "segment {i} does not meet segment {}",
                (i + 1) % n
            );
        }
    }

    #[test]
    fn all_on_curve_points_make_lines() {
        let c = Contour::from_truetype_points(&[
            (0.0, 0.0, true),
            (4.0, 0.0, true),
            (4.0, 4.0, true),
            (0.0, 4.0, true),
        ])
        .expect("four points make a contour");
        assert_eq!(c.segments().len(), 4);
        assert!(
            c.segments()
                .iter()
                .all(|s| matches!(s, Segment::Line { .. }))
        );
        assert_closed(&c);
    }

    #[test]
    fn consecutive_off_curve_points_imply_a_midpoint() {
        // A circle-ish contour of four off-curve points and no on-curve ones:
        // four implied midpoints, four quadratics, starting at a midpoint.
        let c = Contour::from_truetype_points(&[
            (1.0, 0.0, false),
            (1.0, 1.0, false),
            (0.0, 1.0, false),
            (0.0, 0.0, false),
        ])
        .expect("four points make a contour");
        assert_eq!(c.segments().len(), 4);
        assert!(
            c.segments()
                .iter()
                .all(|s| matches!(s, Segment::Quad { .. }))
        );
        assert_eq!(c.segments()[0].from(), [1.0, 0.5]);
        assert_closed(&c);
    }

    #[test]
    fn a_contour_starting_off_curve_is_rotated_to_an_on_curve_start() {
        let c =
            Contour::from_truetype_points(&[(0.0, 1.0, false), (1.0, 0.0, true), (2.0, 2.0, true)])
                .expect("three points make a contour");
        assert_eq!(c.segments().len(), 2);
        assert_eq!(c.segments()[0].from(), [1.0, 0.0]);
        assert!(matches!(c.segments()[1], Segment::Quad { .. }));
        assert_closed(&c);
    }

    #[test]
    fn a_single_off_curve_point_is_a_degenerate_quad() {
        let c = Contour::from_truetype_points(&[(3.0, 3.0, false)])
            .expect("one point makes a degenerate contour");
        assert_eq!(c.segments().len(), 1);
        assert_eq!(
            c.segments()[0],
            Segment::Quad {
                from: [3.0, 3.0],
                control: [3.0, 3.0],
                to: [3.0, 3.0]
            }
        );
    }

    #[test]
    fn an_empty_point_list_is_no_contour_at_all() {
        assert!(Contour::from_truetype_points(&[]).is_none());
    }

    /// The finding this module's constructor exists for: a single edge that
    /// never returns to its own start is not a boundary, and building one by
    /// hand must be refused rather than silently accepted as a "contour"
    /// that a winding computation would then misread as a filled half-plane.
    #[test]
    fn a_single_open_line_is_refused() {
        let err = Contour::new(vec![Segment::Line {
            from: [0.0, 0.0],
            to: [0.0, 10.0],
        }])
        .expect_err("a line's `to` does not equal its own `from`");
        assert_eq!(err, ContourError::NotClosed { at: 0 });
    }

    /// A chain with every join sound but one: refused at the joint that
    /// breaks, not merely "eventually" — [`ContourError::NotClosed`]'s `at`
    /// names the segment.
    #[test]
    fn a_chain_with_one_gap_is_refused() {
        let segments = vec![
            Segment::Line {
                from: [0.0, 0.0],
                to: [4.0, 0.0],
            },
            Segment::Line {
                from: [4.0, 0.0],
                to: [4.0, 4.0],
            },
            // Should return to [0.0, 0.0] to close the loop; instead it
            // stops short, leaving a gap only the last segment can see.
            Segment::Line {
                from: [4.0, 4.0],
                to: [0.0, 4.0],
            },
        ];
        let err = Contour::new(segments).expect_err("the loop never returns to [0.0, 0.0]");
        assert_eq!(err, ContourError::NotClosed { at: 2 });
    }

    #[test]
    fn an_empty_segment_list_is_refused() {
        assert_eq!(Contour::new(vec![]), Err(ContourError::Empty));
    }

    /// A closed square and a closed ring — the shapes
    /// `tests/loop_blinn_winding.rs` winds against an independent oracle —
    /// are accepted. This only pins acceptance of the constructor itself;
    /// the winding tests already cover what `loop_blinn::glyph` does with
    /// the result.
    #[test]
    fn a_closed_square_and_ring_are_accepted() {
        let square = Contour::new(
            (0..4)
                .map(|i| {
                    let pts = [[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]];
                    Segment::Line {
                        from: pts[i],
                        to: pts[(i + 1) % 4],
                    }
                })
                .collect(),
        );
        assert!(square.is_ok());

        let on = [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]];
        let off = [[1.0, 1.0], [-1.0, 1.0], [-1.0, -1.0], [1.0, -1.0]];
        let ring = Contour::new(
            (0..4)
                .map(|i| Segment::Quad {
                    from: on[i],
                    control: off[i],
                    to: on[(i + 1) % 4],
                })
                .collect(),
        );
        assert!(ring.is_ok());
    }

    /// Reversal runs every segment backwards in reverse order: it closes,
    /// it undoes itself, and each segment of the result is one of the
    /// original's with its ends swapped and its control kept.
    #[test]
    fn a_reversed_contour_is_the_same_curve_run_backwards() {
        let c = Contour::from_truetype_points(&[
            (0.0, 0.0, true),
            (4.0, 0.0, true),
            (4.0, 4.0, false),
            (0.0, 4.0, true),
        ])
        .expect("four points make a contour");
        let r = c.reversed();
        assert_closed(&r);
        assert_eq!(r.reversed(), c);
        for (forward, backward) in c.segments().iter().zip(r.segments().iter().rev()) {
            let expected = match *forward {
                Segment::Line { from, to } => Segment::Line { from: to, to: from },
                Segment::Quad { from, control, to } => Segment::Quad {
                    from: to,
                    control,
                    to: from,
                },
            };
            assert_eq!(*backward, expected);
        }
    }

    #[test]
    fn only_a_reflection_mirrors() {
        assert!(!Affine::IDENTITY.mirrors());
        assert!(!Affine::translation(5.0, -3.0).mirrors());
        // A half-turn reverses both axes and so neither orientation.
        assert!(!Affine([-1.0, 0.0, 0.0, -1.0, 0.0, 0.0]).mirrors());
        assert!(Affine([-1.0, 0.0, 0.0, 1.0, 520.0, 0.0]).mirrors());
        assert!(Affine([1.0, 0.0, 0.0, -0.5, 0.0, 0.0]).mirrors());
        // Swapping the axes is a reflection across the diagonal.
        assert!(Affine([0.0, 1.0, 1.0, 0.0, 0.0, 0.0]).mirrors());
    }

    #[test]
    fn affine_composition_applies_left_to_right() {
        let scale = Affine([2.0, 0.0, 0.0, 3.0, 0.0, 0.0]);
        let shift = Affine::translation(1.0, -1.0);
        let p = [1.0, 1.0];
        assert_eq!(scale.then(shift).apply(p), shift.apply(scale.apply(p)));
        assert_eq!(scale.then(shift).apply(p), [3.0, 2.0]);
        assert_eq!(Affine::IDENTITY.then(scale), scale);
    }

    #[test]
    fn bounds_cover_control_points() {
        let mut o = Outline::default();
        // Closed by a straight edge back to the start; its own control
        // points ([1,1] and [0,0]) fall inside the quadratic's bounds, so
        // the expected box is unchanged by adding it.
        o.contours.push(
            Contour::new(vec![
                Segment::Quad {
                    from: [0.0, 0.0],
                    control: [5.0, -2.0],
                    to: [1.0, 1.0],
                },
                Segment::Line {
                    from: [1.0, 1.0],
                    to: [0.0, 0.0],
                },
            ])
            .expect("the line closes the quadratic's loop"),
        );
        assert_eq!(o.bounds(), Some([0.0, -2.0, 5.0, 1.0]));
        assert_eq!(Outline::default().bounds(), None);
        assert!(Outline::default().is_empty());
    }

    /// Exact signed area of a closed outline via Green's theorem in `f64`:
    /// `A = ½ ∮ (x·y' − y·x') dt`. For a quadratic Bézier `(p0, p1, p2)`,
    /// `x·y' − y·x'` has degree 2, so 2-point Gauss–Legendre is exact.
    fn exact_outline_area_f64(outline: &Outline) -> f64 {
        const GL2_X: [f64; 2] = [-0.577_350_269_189_625_7, 0.577_350_269_189_625_7];
        let mut area = 0.0f64;
        for seg in outline.segments() {
            match seg {
                Segment::Line { from, to } => {
                    let (x0, y0) = (f64::from(from[0]), f64::from(from[1]));
                    let (x1, y1) = (f64::from(to[0]), f64::from(to[1]));
                    area += 0.5 * (x0 * y1 - y0 * x1);
                }
                Segment::Quad { from, control, to } => {
                    let p0 = [f64::from(from[0]), f64::from(from[1])];
                    let p1 = [f64::from(control[0]), f64::from(control[1])];
                    let p2 = [f64::from(to[0]), f64::from(to[1])];
                    let mut seg_int = 0.0;
                    for &xi in &GL2_X {
                        let t = 0.5 + 0.5 * xi;
                        let s = 1.0 - t;
                        let x = s * s * p0[0] + 2.0 * s * t * p1[0] + t * t * p2[0];
                        let y = s * s * p0[1] + 2.0 * s * t * p1[1] + t * t * p2[1];
                        let dx = 2.0 * (s * (p1[0] - p0[0]) + t * (p2[0] - p1[0]));
                        let dy = 2.0 * (s * (p1[1] - p0[1]) + t * (p2[1] - p1[1]));
                        seg_int += 0.5 * (x * dy - y * dx);
                    }
                    area += 0.5 * seg_int;
                }
            }
        }
        area
    }

    /// Exact signed area of a closed sequence of cubic Béziers via Green's
    /// theorem in `f64` (3-point Gauss–Legendre integrates degree-5
    /// `x·y' − y·x'` exactly).
    type CubicF64 = ([f64; 2], [f64; 2], [f64; 2], [f64; 2]);

    fn exact_cubic_loop_area_f64(cubics: &[CubicF64]) -> f64 {
        const GL3_X: [f64; 3] = [-0.774_596_669_241_483_4, 0.0, 0.774_596_669_241_483_4];
        const GL3_W: [f64; 3] = [5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0];
        let mut area = 0.0;
        for &(p0, p1, p2, p3) in cubics {
            let mut seg_int = 0.0;
            for (&xi, &w) in GL3_X.iter().zip(&GL3_W) {
                let t = 0.5 + 0.5 * xi;
                let s = 1.0 - t;
                let x = s * s * s * p0[0]
                    + 3.0 * s * s * t * p1[0]
                    + 3.0 * s * t * t * p2[0]
                    + t * t * t * p3[0];
                let y = s * s * s * p0[1]
                    + 3.0 * s * s * t * p1[1]
                    + 3.0 * s * t * t * p2[1]
                    + t * t * t * p3[1];
                let dx = 3.0
                    * (s * s * (p1[0] - p0[0])
                        + 2.0 * s * t * (p2[0] - p1[0])
                        + t * t * (p3[0] - p2[0]));
                let dy = 3.0
                    * (s * s * (p1[1] - p0[1])
                        + 2.0 * s * t * (p2[1] - p1[1])
                        + t * t * (p3[1] - p2[1]));
                seg_int += 0.5 * w * (x * dy - y * dx);
            }
            area += 0.5 * seg_int;
        }
        area
    }

    #[test]
    fn outline_builder_cubics_match_svg_accuracy() {
        // Radius-20 circle approximated by 4 standard cubic quarter-arcs.
        let r = 20.0f32;
        let k = 0.552_284_8 * r;
        let cubics = [
            ([r, 0.0], [r, k], [k, r], [0.0, r]),
            ([0.0, r], [-k, r], [-r, k], [-r, 0.0]),
            ([-r, 0.0], [-r, -k], [-k, -r], [0.0, -r]),
            ([0.0, -r], [k, -r], [r, -k], [r, 0.0]),
        ];
        let mut builder = Outline::builder();
        builder.move_to(cubics[0].0);
        for &(_, c1, c2, to) in &cubics {
            builder.cubic_to(c1, c2, to);
        }
        let outline = builder.close().build();
        assert_eq!(outline.contours.len(), 1);
        assert_closed(&outline.contours[0]);

        let cubics_f64: Vec<_> = cubics
            .iter()
            .map(|&(a, b, c, d)| {
                (
                    a.map(f64::from),
                    b.map(f64::from),
                    c.map(f64::from),
                    d.map(f64::from),
                )
            })
            .collect();
        let exact = exact_cubic_loop_area_f64(&cubics_f64);
        let approx = exact_outline_area_f64(&outline);
        // Perimeter ~125 px, tolerance 0.02 px -> area error well under 0.5 px².
        assert!(
            (approx - exact).abs() < 0.5,
            "cubic outline area {approx} vs exact {exact} (diff {})",
            (approx - exact).abs()
        );
    }

    #[test]
    fn outline_builder_auto_closes_and_chains() {
        let outline = Outline::builder()
            .move_to([0.0, 0.0])
            .line_to([4.0, 0.0])
            .quad_to([4.0, 4.0], [0.0, 4.0])
            .build();
        assert_eq!(outline.contours.len(), 1);
        assert_closed(&outline.contours[0]);
        assert_eq!(outline.contours[0].segments().len(), 3);
    }

    #[test]
    #[should_panic(expected = "move_to")]
    fn outline_builder_panics_before_move_to() {
        let mut b = Outline::builder();
        b.line_to([1.0, 0.0]);
    }
}
