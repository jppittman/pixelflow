//! Shared `kernel!` definitions for Loop–Blinn exact pixel-area coverage and
//! Stokes footprint filtering.
//!
//! Because `kernel!` resolves helper functions and constants only within its
//! enclosing macro block, both the axis-aligned glyph fold (`loop_blinn::run`)
//! and the inverse-Jacobian footprint filter (`footprint::coverage_with`) live
//! here and share one definition of `ROOT_FLOOR`, [`PIXEL_HALF`], `ONE_THIRD`,
//! `monotone_root`, `slope_through`, and `clamped_box_area`.
//!
//! The `Scalar` library-field carrier used to stage open-binder scalar
//! expressions through `kernel!` stays private to this module; callers pass
//! rows and receive [`Kernel`] directly.

use pixelflow_core::Kernel;

pub(super) use staged::PIXEL_HALF;

/// One piece's signed area term `σ·A(X, S·Y)`, cut to the rows the piece
/// reaches: `0` outside `(rows_lo, rows_hi)`.
///
/// Expects the 10-column piece row `[x0, e0x, e1x, y0, e0y, e1y, sigma,
/// reflect, rows_lo, rows_hi]`.
pub(super) fn piece_term(row: [Kernel; super::PIECE_ROW_COLS]) -> Kernel {
    let [x0, e0x, e1x, y0, e0y, e1y, sigma, reflect, rows_lo, rows_hi] = row;
    staged::piece_term(
        x0,
        e0x,
        e1x,
        y0,
        e0y,
        e1y,
        sigma,
        reflect,
        rows_lo,
        rows_hi,
        staged::Scalar::sink(),
    )
    .0
}

/// Local tangent pullback of a coordinate map `(u, v)` — sample position,
/// 2×2 Jacobian `[[∂u/∂X, ∂u/∂Y], [∂v/∂X, ∂v/∂Y]]`, and reciprocal determinant
/// `1 / det(J)` computed once outside the segment fold.
pub(super) struct Pullback {
    u: Kernel,
    v: Kernel,
    a: Kernel,
    b: Kernel,
    c: Kernel,
    d: Kernel,
    inv_det: Kernel,
}

impl Pullback {
    pub(super) fn from_uv(u: &Kernel, v: &Kernel) -> Self {
        let [a, b, c, d] = [u.dx(), u.dy(), v.dx(), v.dy()];
        let inv_det = staged::inv_det(
            a.clone(),
            b.clone(),
            c.clone(),
            d.clone(),
            staged::Scalar::sink(),
        )
        .0;
        Self {
            u: u.clone(),
            v: v.clone(),
            a,
            b,
            c,
            d,
            inv_det,
        }
    }

    /// Signed box-filtered Stokes area contribution of one segment table row
    /// `[p0x, p0y, s0x, s0y, b0x, b0y]`.
    pub(super) fn stokes_piece_box(&self, segment: [Kernel; 6]) -> Kernel {
        let [p0x, p0y, s0x, s0y, b0x, b0y] = segment;
        staged::stokes_piece_box(
            p0x,
            p0y,
            s0x,
            s0y,
            b0x,
            b0y,
            self.u.clone(),
            self.v.clone(),
            self.a.clone(),
            self.b.clone(),
            self.c.clone(),
            self.d.clone(),
            self.inv_det.clone(),
            staged::Scalar::sink(),
        )
        .0
    }

    /// Signed smooth-filtered Stokes area contribution of one segment table row
    /// `[p0x, p0y, s0x, s0y, b0x, b0y]`.
    pub(super) fn stokes_piece_smooth(&self, segment: [Kernel; 6]) -> Kernel {
        let [p0x, p0y, s0x, s0y, b0x, b0y] = segment;
        staged::stokes_piece_smooth(
            p0x,
            p0y,
            s0x,
            s0y,
            b0x,
            b0y,
            self.u.clone(),
            self.v.clone(),
            self.a.clone(),
            self.b.clone(),
            self.c.clone(),
            self.d.clone(),
            self.inv_det.clone(),
            staged::Scalar::sink(),
        )
        .0
    }

    /// Zero coverage outside the outline's bounding box `[left, top, right,
    /// bottom]` dilated by the filter's pixel footprint
    /// `reach · (|∂u/∂X| + |∂u/∂Y|)`.
    pub(super) fn mask_to_bounds(&self, cov: Kernel, bounds: [f32; 4], reach: f32) -> Kernel {
        let [left, top, right, bottom] = bounds;
        staged::mask_to_bounds(
            cov,
            self.u.clone(),
            self.v.clone(),
            self.a.clone(),
            self.b.clone(),
            self.c.clone(),
            self.d.clone(),
            left,
            right,
            top,
            bottom,
            reach,
            staged::Scalar::sink(),
        )
        .0
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "kernel! staged field entries lower each scalar parameter to one spliced Kernel"
)]
mod staged {
    use pixelflow_compiler::kernel;
    use pixelflow_core::Kernel;

    /// Library-field carrier so `kernel!` lowers staged scalar expressions via
    /// `splice_term` — preserving table reads and open fold binders without
    /// minting uniform slots.
    #[derive(Clone)]
    pub(super) struct Scalar(pub(super) Kernel);

    impl Scalar {
        pub(super) fn sink() -> Self {
            Self(Kernel::constant(0.0))
        }

        fn at(&self, [value, _]: [&Kernel; 2]) -> Self {
            Self(value.clone())
        }
    }

    kernel! {
        /// One monotone rise `q(t) = t·(2·step + bend·t)` for `t ∈ [0, 1]`,
        /// with `step = p₁ − p₀` and `bend = (p₂ − p₁) − step` along that axis.
        ///
        /// **Certified to rise.** Whoever builds one floors both
        /// control-polygon steps at `0` first (`piece_term`,
        /// `canonicalize_piece`), so `q′(t) = 2·((1 − t)·step + t·(step + bend))`
        /// is never negative, whatever number a row holds. The closed form's
        /// case analysis stands on that — the arc crosses each row and each
        /// column of the pixel at most once — and the host's orientation
        /// (`Piece::oriented`, in `loop_blinn.rs`) is what makes the
        /// certified arc the glyph's arc: for a real row the floor moves
        /// nothing.
        pub struct Rise {
            pub step: f32,
            pub bend: f32,
        }

        /// One oriented rising quadratic arc from `(x0, y0)` with certified rises
        /// along both axes.
        pub struct RisingArc {
            pub x0: f32,
            pub y0: f32,
            pub rx_step: f32,
            pub rx_bend: f32,
            pub ry_step: f32,
            pub ry_bend: f32,
        }

        /// One projected quadratic component `p + 2·step·t + bend·t²`.
        pub struct Axis {
            pub p: f32,
            pub step: f32,
            pub bend: f32,
        }

        /// Control points `(a, b, c)` of a quadratic sub-arc.
        pub struct Section {
            pub a: f32,
            pub b: f32,
            pub c: f32,
        }

        /// Parameter sub-interval `[start, end] ⊆ [0, 1]` of a monotone sub-arc.
        pub struct Span {
            pub start: f32,
            pub end: f32,
        }

        enum Visibility {
            Hidden,
            Visible,
        }

        /// Quadratic segment `p0 + 2·s0·t + b0·t²` in outline coordinates.
        struct QuadSegment {
            p0x: f32,
            p0y: f32,
            s0x: f32,
            s0y: f32,
            b0x: f32,
            b0y: f32,
        }

        /// Local coordinate sample `(u, v)`, Jacobian `(a, b; c, d)`, and `1 / det`.
        struct LocalFrame {
            u: f32,
            v: f32,
            a: f32,
            b: f32,
            c: f32,
            d: f32,
            inv: f32,
        }

        /// Segment pulled into pixel-relative coordinates with sorted turning points.
        struct PulledSegment {
            xp: f32,
            x_step: f32,
            x_bend: f32,
            yp: f32,
            y_step: f32,
            y_bend: f32,
            first: f32,
            last: f32,
        }

        /// Canonicalized monotone sub-arc oriented with increasing `x` and `y`
        /// with visibility relative to `[-half, half]`.
        struct CanonicalArc {
            x_start: f32,
            rx_step: f32,
            rx_bend: f32,
            y_start: f32,
            ry_step: f32,
            ry_bend: f32,
            direction: f32,
            visibility: Visibility,
        }

        fn pull_segment(seg: QuadSegment, frame: LocalFrame) -> PulledSegment {
            let dx0 = seg.p0x - frame.u;
            let dy0 = seg.p0y - frame.v;
            let x = Axis {
                p: (frame.d * dx0 - frame.b * dy0) * frame.inv,
                step: (frame.d * seg.s0x - frame.b * seg.s0y) * frame.inv,
                bend: (frame.d * seg.b0x - frame.b * seg.b0y) * frame.inv,
            };
            let y = Axis {
                p: (frame.a * dy0 - frame.c * dx0) * frame.inv,
                step: (frame.a * seg.s0y - frame.c * seg.s0x) * frame.inv,
                bend: (frame.a * seg.b0y - frame.c * seg.b0x) * frame.inv,
            };
            let tx = axis_turn(x);
            let ty = axis_turn(y);
            PulledSegment {
                xp: x.p,
                x_step: x.step,
                x_bend: x.bend,
                yp: y.p,
                y_step: y.step,
                y_bend: y.bend,
                first: tx.min(ty),
                last: tx.max(ty),
            }
        }

        /// Restrict a pulled segment to `span`, reorient so `x` and `y` increase,
        /// and test visibility relative to `[-half, half]`.
        fn canonicalize_piece(pulled: PulledSegment, span: Span, half: f32) -> CanonicalArc {
            let x = Axis {
                p: pulled.xp,
                step: pulled.x_step,
                bend: pulled.x_bend,
            };
            let y = Axis {
                p: pulled.yp,
                step: pulled.y_step,
                bend: pulled.y_bend,
            };
            let sx = axis_section(x, span);
            let sy = axis_section(y, span);
            let backwards = sx.c < sx.a;
            let direction = if sy.c < sy.a { -1.0 } else { 1.0 };
            let reflect = if backwards { -direction } else { direction };

            let x_start = sx.a.min(sx.c);
            let x_end = sx.a.max(sx.c);
            let y_start = (if backwards { sy.c } else { sy.a }) * reflect;
            let y_end = (if backwards { sy.a } else { sy.c }) * reflect;
            let y_mid = sy.b * reflect;

            let visible = (y_start < half) & (y_end > -half) & (y_end > y_start);

            let rx_step = (sx.b - x_start).max(0.0);
            let rx_bend = (x_end - sx.b).max(0.0) - rx_step;
            let ry_step = (y_mid - y_start).max(0.0);
            let ry_bend = (y_end - y_mid).max(0.0) - ry_step;


            CanonicalArc {
                x_start,
                rx_step,
                rx_bend,
                y_start,
                ry_step,
                ry_bend,
                direction,
                visibility: if visible {
                    Visibility::Visible
                } else {
                    Visibility::Hidden
                },
            }
        }

        /// Half the pixel's side: the pixel about `(x, y)` is
        /// `[x − ½, x + ½) × [y − ½, y + ½)`.
        pub const PIXEL_HALF: f32 = 0.5;

        /// `⅓`, rounded once: the closed form's cubic coefficient is a product by
        /// it, never a quotient by `3`.
        const ONE_THIRD: f32 = 1.0 / 3.0;

        /// Half-width of the C¹ cubic smoothstep filter `[-1, 1]²`.
        const SMOOTH_HALF: f32 = 1.0;

        /// 4-point Gauss–Legendre abscissae and weights on `[-1, 1]`.
        const GL4_X0: f32 = 0.339_981_04;
        const GL4_X1: f32 = 0.861_136_3;
        const GL4_W0: f32 = 0.652_145_15;
        const GL4_W1: f32 = 0.347_854_85;

        /// `2⁻¹⁰⁰`: normal denominator floor for `monotone_root`.
        ///
        /// Must stay **normal**, not merely positive: fast-math workers run with
        /// denormals-are-zero (`FastMathGuard`), where a subnormal floor flushes
        /// to zero and evaluates `0 / 0`. Checked at compile time below.
        pub const ROOT_FLOOR: f32 = 1.0 / 1_267_650_600_228_229_401_496_703_205_376.0;

        /// `τ(δ) = δ / max(step + √max(step² + bend·δ, 0), ROOT_FLOOR)`: the
        /// parameter at which the rise reaches `δ` — the one definition.
        ///
        /// **Law.** `q(t) = δ` is `bend·t² + 2·step·t − δ = 0`, whose increasing
        /// root `(√(step² + bend·δ) − step)/bend` is, rationalized, `τ(δ)` — a
        /// form that holds at `bend = 0` too, and loses nothing to cancellation.
        /// For a certified rise (`Rise`), and up to the floor below:
        /// - on `[0, q(1)]`, `τ` is `q`'s inverse, so `τ(q(t)) = t`;
        /// - below it `τ < 0` (a negative numerator over a positive
        ///   denominator), and above it `τ > 1` — past the arc's end the
        ///   increasing root is past `1`, and past the height a falling parabola
        ///   (`bend < 0`) peaks at, the radicand's floor leaves `δ/step`, which is
        ///   past `1` there because the peak, at `t = −step/bend ≥ 1`, is at least
        ///   `step` high;
        /// - so `[0 ≤ τ(δ) < 1]` is `[0 ≤ δ < q(1)]`: the arc's band.
        ///
        /// **The floors.** The radicand's, `max(·, 0)`, is part of the root's
        /// definition, not a tunable: below zero `√` is NaN, and above it the
        /// floor would move the root wherever the radicand is small but real.
        /// It is active only off the band, where no real root exists. The
        /// denominator's, `ROOT_FLOOR`, is active only where
        /// `step + √(step² + bend·δ)` is below it; inside the band the true
        /// root `t*` is then at least `δ/ROOT_FLOOR`, so `δ ≤ ROOT_FLOOR`. The
        /// root is exact at every height the band holds but a sliver of
        /// `2⁻¹⁰⁰` at its start, and never divides by zero.
        ///
        /// **Floating point.** The product, the sum, the square root, the
        /// reciprocal and the product by it each round once, so `τ` is good to a
        /// few ulps of itself away from the band's start; the parameter's
        /// absolute resolution is `2⁻²⁴` near `1`, which is what an arc's length
        /// multiplies (`clamped_box_area`, "Floating point"). The floor is
        /// normal, so `1/denominator ≤ 2¹²⁶` is finite and `δ` times it is
        /// never `0·∞`.
        ///
        /// **Emitted as `δ·(1/d)`**, the reciprocal an exact `Div`, not as `δ/d`.
        /// Where `d` does not vary — the bend is zero, so the radicand drops `δ` —
        /// the e-graph's `MulRecip` canonicalization turns `δ/d` into
        /// `δ·recip(d)`, computed once and priced below a quotient per sample;
        /// and `recip` is an *estimate* (AGENTS.md, "Floating point at the
        /// edges"). Spelled with `1/d`, the reciprocal's class holds the exact
        /// quotient too, which the latency prior prices below `Recip`, so the one
        /// computed once is exact. Measured, a line read through one step column
        /// with `δ/d` extracted a `recip`: `3.9e-2` of coverage wrong at AVX2,
        /// `3.5e-3` at AVX-512 (`adversarial`'s one-step-column case pins it).
        fn monotone_root(rise: Rise, delta: f32) -> f32 {
            delta * (1.0 / (rise.step + (rise.step * rise.step + rise.bend * delta).max(0.0).sqrt()).max(ROOT_FLOOR))
        }

        /// `2·step + bend·s`: a rise `q(t) = t·(2·step + bend·t)` is `t` times it
        /// at `s = t`, and climbs `(t − s)` times it at `s + t` from `s` to `t`:
        /// `Δ(s, t) = q(t) − q(s) = (t − s)·(2·step + bend·(s + t))`, one
        /// product, so an empty span climbs exactly `0`.
        fn slope_through(rise: Rise, s: f32) -> f32 {
            rise.step + rise.step + rise.bend * s
        }

        /// **The area of the pixel about `(x, y)` left of the arc, within the
        /// arc's band of rows**, in closed form.
        ///
        /// ## Derivation
        ///
        /// The arc is `x(t) = x₀ + q_x(t)`, `y(t) = y₀ + q_y(t)` for
        /// `t ∈ [0, 1]`, both rising (`Rise`; `rx` and `ry` below). The pixel
        /// is `[L, L + 1) × [y − ½, y + ½)`, `L = x − ½`. Each of its rows the
        /// arc crosses is ink from `L` to the arc, `clamp(x_arc − L, 0, 1)` of
        /// the row, and a row the arc does not cross holds none of this
        /// piece's ink. So the area is an integral over the rows the pixel and
        /// the band share, and with `v = y(t)`, `dv = y′(t)·dt` it runs along
        /// the arc:
        ///
        /// ```text
        /// A = ∫_{t₀}^{t₁} clamp(x(t) − L, 0, 1)·y′(t) dt
        ///
        /// t₀ = clamp(τ_y(y − ½ − y₀), 0, 1)      t₁ = clamp(τ_y(y + ½ − y₀), 0, 1)
        /// ```
        ///
        /// `τ` is a rise's inverse (`monotone_root`), so `t₀` and `t₁` are
        /// where the arc enters and leaves the pixel's rows, held to the arc.
        /// `x` rises, so the clamp is `0` until the arc reaches the pixel's
        /// left edge, `1` once it has passed the right one, and `x(t) − L`
        /// between — three pieces:
        ///
        /// ```text
        /// t_L = clamp(τ_x(L − x₀), t₀, t₁)      t_R = clamp(τ_x(L + 1 − x₀), t₀, t₁)
        ///
        /// A = ∫_{t_R}^{t₁} y′(t) dt + ∫_{t_L}^{t_R} (x(t) − L)·y′(t) dt
        ///   = Δ_y(t_R, t₁)          + F(t_R) − F(t_L)
        /// ```
        ///
        /// `Δ_y(s, t) = q_y(t) − q_y(s)` is the rows the arc climbs from `s` to
        /// `t` (`slope_through`): the first term, `right_of_pixel`, is the
        /// rows where the arc is right of the pixel, wholly inked. `F` is an
        /// antiderivative of `(x(t) − L)·y′(t)`, a quartic, and
        /// `F(t_R) − F(t_L)` is not evaluated as two values and their
        /// difference — each is the size of the arc's whole moment about `L`,
        /// which its extent sets, while the difference is at most a pixel —
        /// but as what it is, the area left of the sub-arc from `t_L` to `t_R`
        /// over the rows it climbs: its chord's `trapezoid`, plus the region
        /// between the sub-arc and its chord (`bow`), which for a quadratic
        /// depends on nothing but the span `w = t_R − t_L`, its second
        /// derivative being the same everywhere:
        ///
        /// ```text
        /// F(t_R) − F(t_L) = ½·(x̂(t_L) + x̂(t_R))·Δ_y(t_L, t_R) + K·w³
        ///
        /// x̂(t) = x(t) − L = q_x(t) − (L − x₀)      K = (β·a − b·α)/3
        /// ```
        ///
        /// with `b`, `a` the `y` rise's step and bend (`ry`) and `β`, `α` the
        /// `x` rise's (`rx`). Expanded in `w` about `t_L`, the two sides agree
        /// in `w`, `w²` and `w⁴`; in `w³` they differ by
        /// `(x′(t_L)·a − α·y′(t_L))/6`, which is `2·(β·a − b·α)/6` wherever
        /// `t_L` is.
        ///
        /// No case needs an arm of its own. An arc left of the pixel has
        /// `t_L = t_R = t₁`, one right of it `t_L = t_R = t₀`, and a band that
        /// misses the pixel's rows `t₀ = t₁`; a horizontal arc (`b = a = 0`)
        /// climbs nothing, and a vertical one (`β = α = 0`) divides by the
        /// root's floor and saturates to `t₀` or `t₁`. Each lands on the
        /// formula through a clamp, and where its area is `0` it is exactly `0`:
        /// every term is then a product with an empty span's `t − s`.
        ///
        /// ## Floating point
        ///
        /// - `x − x₀` and `y − y₀` are taken before the pixel's `±½`, so where
        ///   the pixel is relative to the arc is a difference of the two
        ///   coordinates, exact when they are close, rather than a rounded edge
        ///   less a coordinate.
        /// - The only quotients are the roots', `δ·(1/d)` with `d` floored at a
        ///   positive literal (`monotone_root`, "Emitted as `δ·(1/d)`"): never
        ///   a `Recip` estimate, whatever the algebra proves about `d`. `⅓`
        ///   and `½` are products by literals.
        /// - The parameters resolve to about `2⁻²⁴`, and a parameter moved by
        ///   `ε` moves a height by at most `ε·y′`: the error grows with the
        ///   arc's extent, and a pixel wholly inside a region sums to `1` only
        ///   to a few ulps (`COVERAGE_SNAP`, in `loop_blinn.rs`). Measured
        ///   within `2⁻²²·(1 + |X| + |Y| + 2·extent)` per texel of a glyph
        ///   (`tests/glyph_exact_area.rs`, `tests/glyph_area_edge_cases.rs`),
        ///   and within `2⁻²⁰·(1 + extent)` arc by arc (`loop_blinn`'s
        ///   `adversarial` tests).
        fn clamped_box_area(arc: RisingArc, x: f32, y: f32) -> f32 {
            let rx = Rise { step: arc.rx_step, bend: arc.rx_bend };
            let ry = Rise { step: arc.ry_step, bend: arc.ry_bend };
            let across = x - arc.x0;
            let up = y - arc.y0;
            // `L − x₀` and `L + 1 − x₀`: the pixel's left and right edges,
            // measured from the arc's start.
            let left = across - PIXEL_HALF;
            let right = across + PIXEL_HALF;

            let t0 = monotone_root(ry, up - PIXEL_HALF).clamp(0.0, 1.0);
            let t1 = monotone_root(ry, up + PIXEL_HALF).clamp(0.0, 1.0);
            let t_left = monotone_root(rx, left).clamp(t0, t1);
            let t_right = monotone_root(rx, right).clamp(t0, t1);

            let right_of_pixel = (t1 - t_right) * slope_through(ry, t_right + t1);
            let x_left = t_left * slope_through(rx, t_left) - left;
            let x_right = t_right * slope_through(rx, t_right) - left;
            let rise = (t_right - t_left) * slope_through(ry, t_left + t_right);
            let trapezoid = PIXEL_HALF * (x_left + x_right) * rise;
            let w = t_right - t_left;
            let bow = ONE_THIRD * (rx.step * ry.bend - ry.step * rx.bend) * (w * w * w);
            right_of_pixel + (trapezoid + bow)
        }

        /// One piece's signed area term `σ·A(X, S·Y)`, cut to the rows the piece
        /// reaches: `0` outside `(rows_lo, rows_hi)`.
        pub fn piece_term(
            x0: f32,
            e0x: f32,
            e1x: f32,
            y0: f32,
            e0y: f32,
            e1y: f32,
            sigma: f32,
            reflect: f32,
            rows_lo: f32,
            rows_hi: f32,
            out: Scalar,
        ) -> Scalar {
            let rx_step = e0x.max(0.0);
            let rx_bend = e1x.max(0.0) - rx_step;
            let ry_step = e0y.max(0.0);
            let ry_bend = e1y.max(0.0) - ry_step;
            let arc = RisingArc {
                x0,
                y0,
                rx_step,
                rx_bend,
                ry_step,
                ry_bend,
            };
            let signed = sigma * clamped_box_area(arc, X, reflect * Y);
            out.at(if (Y > rows_lo) & (Y < rows_hi) { signed } else { 0.0 }, 0.0)
        }

        /// Exact reciprocal determinant `1 / (a·d − b·c)`, evaluated once outside the fold.
        pub fn inv_det(a: f32, b: f32, c: f32, d: f32, out: Scalar) -> Scalar {
            out.at(1.0 / (a * d - b * c), 0.0)
        }

        /// Zero coverage outside the outline's bounding box dilated by the
        /// filter's pixel footprint `reach · (|∂u/∂X| + |∂u/∂Y|)`.
        pub fn mask_to_bounds(
            cov: f32,
            u: f32,
            v: f32,
            a: f32,
            b: f32,
            c: f32,
            d: f32,
            left: f32,
            right: f32,
            top: f32,
            bottom: f32,
            reach: f32,
            out: Scalar,
        ) -> Scalar {
            let rx = (a.abs() + b.abs()) * reach;
            let ry = (c.abs() + d.abs()) * reach;
            let inside = (u >= left - rx)
                & (u <= right + rx)
                & (v >= top - ry)
                & (v <= bottom + ry);
            out.at(if inside { cov } else { 0.0 }, 0.0)
        }

        /// Interior extremum parameter in `(0, 1)` where `step + bend·t = 0`, or `1.0` if none.
        fn axis_turn(ax: Axis) -> f32 {
            let turns = ax.step * (ax.step + ax.bend) < 0.0;
            let denom = if turns { ax.bend } else { 1.0 };
            if turns { -ax.step * (1.0 / denom) } else { 1.0 }
        }

        fn axis_at(ax: Axis, t: f32) -> f32 {
            ax.p + t * (ax.step + ax.step + t * ax.bend)
        }

        /// Restrict quadratic `ax` to `[span.start, span.end]` as Bézier control points `(a, b, c)`.
        fn axis_section(ax: Axis, span: Span) -> Section {
            let a = axis_at(ax, span.start);
            let b = a + (span.end - span.start) * (ax.step + ax.bend * span.start);
            let c = axis_at(ax, span.end);
            Section { a, b, c }
        }

        /// Exact box-filtered Stokes integral on one monotone sub-arc `span`,
        /// delegated to [`clamped_box_area`] at the pixel-relative origin `(0, 0)`.
        fn box_piece(pulled: PulledSegment, span: Span) -> f32 {
            let piece = canonicalize_piece(pulled, span, PIXEL_HALF);
            let arc = RisingArc {
                x0: piece.x_start,
                y0: piece.y_start,
                rx_step: piece.rx_step,
                rx_bend: piece.rx_bend,
                ry_step: piece.ry_step,
                ry_bend: piece.ry_bend,
            };
            let area = clamped_box_area(arc, 0.0, 0.0);
            match piece.visibility {
                Visibility::Visible => piece.direction * area,
                Visibility::Hidden => 0.0,
            }
        }

        /// Horizontal CDF `Φ(u) = smoothstep((u + 1) / 2)` for `φ(u) = ¾(1 − u²)` on `[-1, 1]`.
        fn smooth_cdf(x: f32) -> f32 {
            let u = (0.5 * x + 0.5).clamp(0.0, 1.0);
            u * u * (3.0 - 2.0 * u)
        }

        /// Unnormalized smooth integrand `Φ(x(t)) · (1 − y(t)²) · (ry_step + ry_bend·t)`.
        fn smooth_eval(arc: RisingArc, t: f32) -> f32 {
            let rx = Rise { step: arc.rx_step, bend: arc.rx_bend };
            let ry = Rise { step: arc.ry_step, bend: arc.ry_bend };
            let x = arc.x0 + t * slope_through(rx, t);
            let y = arc.y0 + t * slope_through(ry, t);
            let psi = (1.0 - y * y).max(0.0);
            smooth_cdf(x) * psi * (arc.ry_step + arc.ry_bend * t)
        }

        /// Smooth C¹ Stokes integral on one monotone sub-arc `span`:
        ///
        /// `∫_{t₀}^{t₁} Φ(x(t)) · ¾(1 − y(t)²) · y'(t) dt`
        ///
        /// evaluated by 4-point Gauss–Legendre on the row-clipped span `[t₀, t₁]`.
        fn smooth_piece(pulled: PulledSegment, span: Span) -> f32 {
            let piece = canonicalize_piece(pulled, span, SMOOTH_HALF);
            let arc = RisingArc {
                x0: piece.x_start,
                y0: piece.y_start,
                rx_step: piece.rx_step,
                rx_bend: piece.rx_bend,
                ry_step: piece.ry_step,
                ry_bend: piece.ry_bend,
            };
            let ry = Rise { step: arc.ry_step, bend: arc.ry_bend };
            let t0 = monotone_root(ry, -SMOOTH_HALF - arc.y0).clamp(0.0, 1.0);
            let t1 = monotone_root(ry, SMOOTH_HALF - arc.y0).clamp(0.0, 1.0);
            let w = t1 - t0;
            let m = 0.5 * (t0 + t1);
            let h = 0.5 * w;
            let d0 = h * GL4_X0;
            let d1 = h * GL4_X1;
            let q0 = smooth_eval(arc, m - d0) + smooth_eval(arc, m + d0);
            let q1 = smooth_eval(arc, m - d1) + smooth_eval(arc, m + d1);
            let area = 0.75 * w * (GL4_W0 * q0 + GL4_W1 * q1);

            match piece.visibility {
                Visibility::Visible => piece.direction * area,
                Visibility::Hidden => 0.0,
            }
        }

        /// Signed box-filtered Stokes area contribution of one segment table row.
        pub fn stokes_piece_box(
            p0x: f32,
            p0y: f32,
            s0x: f32,
            s0y: f32,
            b0x: f32,
            b0y: f32,
            u: f32,
            v: f32,
            a: f32,
            b: f32,
            c: f32,
            d: f32,
            inv: f32,
            out: Scalar,
        ) -> Scalar {
            let pulled = pull_segment(
                QuadSegment { p0x, p0y, s0x, s0y, b0x, b0y },
                LocalFrame { u, v, a, b, c, d, inv },
            );
            let first = pulled.first;
            let last = pulled.last;

            let p1 = box_piece(pulled, Span { start: 0.0, end: first });
            let p2 = if last > first {
                box_piece(pulled, Span { start: first, end: last })
            } else {
                0.0
            };
            let p3 = if last < 1.0 {
                box_piece(pulled, Span { start: last, end: 1.0 })
            } else {
                0.0
            };
            out.at(p1 + p2 + p3, 0.0)
        }

        /// Signed smooth-filtered Stokes area contribution of one segment table row.
        pub fn stokes_piece_smooth(
            p0x: f32,
            p0y: f32,
            s0x: f32,
            s0y: f32,
            b0x: f32,
            b0y: f32,
            u: f32,
            v: f32,
            a: f32,
            b: f32,
            c: f32,
            d: f32,
            inv: f32,
            out: Scalar,
        ) -> Scalar {
            let pulled = pull_segment(
                QuadSegment { p0x, p0y, s0x, s0y, b0x, b0y },
                LocalFrame { u, v, a, b, c, d, inv },
            );
            let first = pulled.first;
            let last = pulled.last;

            let p1 = smooth_piece(pulled, Span { start: 0.0, end: first });
            let p2 = if last > first {
                smooth_piece(pulled, Span { start: first, end: last })
            } else {
                0.0
            };
            let p3 = if last < 1.0 {
                smooth_piece(pulled, Span { start: last, end: 1.0 })
            } else {
                0.0
            };
            out.at(p1 + p2 + p3, 0.0)
        }
    }

    // Compile-time normality check for `ROOT_FLOOR`: normal and exact `2⁻¹⁰⁰`.
    const _: () = assert!(ROOT_FLOOR.is_normal() && ROOT_FLOOR == f32::from_bits(0x0d80_0000));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vector::loop_blinn::{PIECE_ROW_COLS, Piece, piece_row, row_at};
    use crate::vector::monotone::MonotoneQuad;
    use pixelflow_core::{DiscreteManifold, Lattice};

    #[test]
    fn wrappers_preserve_table_backed_open_binder_without_minting_uniforms() {
        // 1. Axis-aligned piece_term over a table-backed open fold binder.
        let arc = MonotoneQuad::split([0.0, 0.0], [2.0, 2.0], [4.0, 4.0])[0];
        let piece = Piece::oriented(arc).expect("diagonal is not horizontal");
        let row = piece_row(piece);
        let piece_table = DiscreteManifold::new(row.to_vec(), PIECE_ROW_COLS, 1).kernel();

        let area = Kernel::<pixelflow_core::Real>::sum_over(1, |i| {
            piece_term(core::array::from_fn(row_at(&piece_table, i)))
        });
        assert!(
            area.uniforms().is_empty(),
            "piece_term minted unexpected uniforms: {:?}",
            area.uniforms()
        );
        let compiled = pixelflow_core::Lattice::new([4, 4]).compile(&area);
        assert!(
            compiled.uniforms().is_empty(),
            "compiled piece_term fold minted unexpected uniforms: {:?}",
            compiled.uniforms()
        );
        let baked = Lattice::frame(4, 4).collapse(&compiled).into_buffer();
        assert!(baked.iter().all(|v| v.is_finite()));
        assert!(
            baked.iter().any(|&v| v != 0.0),
            "expected non-zero coverage from table-backed open binder"
        );

        // 2. Pullback Stokes wrappers (box, smooth, mask_to_bounds) over a table-backed open binder.
        let seg_rows = vec![
            0.0f32, 0.0, 2.0, 0.0, 0.0, 0.0, // bottom
            4.0, 0.0, 0.0, 2.0, 0.0, 0.0, // right
            4.0, 4.0, -2.0, 0.0, 0.0, 0.0, // top
            0.0, 4.0, 0.0, -2.0, 0.0, 0.0, // left
        ];
        let seg_table = DiscreteManifold::new(seg_rows, 6, 4).kernel();
        let x = Kernel::x();
        let y = Kernel::y();
        let frame = Pullback::from_uv(&x, &y);

        for (label, reach, use_smooth) in [("box", 0.5f32, false), ("smooth", 1.0f32, true)] {
            let stokes = Kernel::<pixelflow_core::Real>::sum_over(4, |i| {
                let seg = core::array::from_fn(row_at(&seg_table, i));
                if use_smooth {
                    frame.stokes_piece_smooth(seg)
                } else {
                    frame.stokes_piece_box(seg)
                }
            });
            let masked = frame.mask_to_bounds(stokes, [0.0, 0.0, 4.0, 4.0], reach);
            assert!(
                masked.uniforms().is_empty(),
                "{label}: pullback wrapper minted unexpected uniforms: {:?}",
                masked.uniforms()
            );
            let compiled = pixelflow_core::Lattice::new([6, 6]).compile(&masked);
            assert!(
                compiled.uniforms().is_empty(),
                "{label}: compiled pullback fold minted unexpected uniforms: {:?}",
                compiled.uniforms()
            );
            let baked = Lattice::frame(6, 6).collapse(&compiled).into_buffer();
            assert!(baked.iter().all(|v| v.is_finite()));
            assert!(
                baked.iter().any(|&v| v != 0.0),
                "{label}: expected non-zero coverage from table-backed open binder"
            );
        }
    }
}
