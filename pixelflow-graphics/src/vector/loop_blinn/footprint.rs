//! Coverage of an outline under any differentiable, locally invertible
//! coordinate map via Stokes' theorem and Gauss–Legendre quadrature.
//!
//! Pulling the outline's quadratic control points through the local inverse
//! Jacobian `J⁻¹` places the sample at `(0, 0)` and the pixel filter in fixed
//! pixel-relative coordinates (`[-½, ½]²` for [`Filter::Box`], `[-1, 1]²` for
//! [`Filter::Smooth`]). Original segments are kept unsplit until pullback
//! because a rotation or warp can turn any edge vertical or introduce new
//! interior extrema.

use super::{FillRule, SignedArea, constant as k, row_at};
use crate::vector::outline::{Outline, Segment};
use pixelflow_core::{DiscreteManifold, Kernel, Monoid};

/// Separable pixel filter used by [`coverage_with`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Filter {
    /// Exact unit box filter `W = 1_{[-½, ½]²}`, evaluated by exact 2-point
    /// Gauss–Legendre Stokes quadrature on `[t_left, t_right]` plus the
    /// right-edge term `y(t₁) − y(t_right)`.
    #[default]
    Box,
    /// Separable C¹ cubic smoothstep filter on `[-1, 1]²`:
    /// `φ(u) = ¾(1 − u²)`, `ψ(v) = ¾(1 − v²)`, CDF
    /// `Φ(u) = smoothstep((u + 1) / 2)` clamped to `[0, 1]`, evaluated by
    /// 4-point Gauss–Legendre Stokes quadrature on `[t₀, t₁]` without
    /// horizontal root clipping.
    Smooth,
}

impl Filter {
    fn half_width(self) -> f32 {
        match self {
            Self::Box => 0.5,
            Self::Smooth => 1.0,
        }
    }
}

/// Filter an outline through the pixel footprint derived from the two
/// local coordinates under [`FillRule::NonZero`] and [`Filter::Box`].
///
/// Supply coordinates at pixel centers, before filtering. For nonsingular
/// affine maps this uses the full transformed square. Smooth nonlinear maps
/// use their tangent at each sample. The caller must provide a differentiable,
/// locally invertible map over the drawing.
#[must_use]
pub fn coverage_at(outline: &Outline, uv: [&Kernel; 2]) -> Kernel {
    coverage_with(outline, uv, FillRule::NonZero, Filter::Box)
}

/// Filter an outline through the pixel footprint derived from `[u, v]` under
/// an explicit [`FillRule`] and separable pixel [`Filter`].
#[must_use]
pub fn coverage_with(
    outline: &Outline,
    [u, v]: [&Kernel; 2],
    rule: FillRule,
    filter: Filter,
) -> Kernel {
    let Some([left, top, right, bottom]) = outline.bounds() else {
        return k(0.0);
    };
    let bounds = stokes::Bounds {
        left,
        top,
        right,
        bottom,
    };
    let mut rows = Vec::new();
    for segment in outline.segments() {
        let p = segment.from();
        let q = segment.to();
        if p == q {
            continue;
        }
        let (step, bend) = match segment {
            Segment::Line { .. } => ([(q[0] - p[0]) * 0.5, (q[1] - p[1]) * 0.5], [0.0, 0.0]),
            Segment::Quad { control, .. } => {
                let step = [control[0] - p[0], control[1] - p[1]];
                (
                    step,
                    [q[0] - control[0] - step[0], q[1] - control[1] - step[1]],
                )
            }
        };
        // Only the starting point translates; extrema depend on the linear part alone.
        rows.extend([p[0], p[1], step[0], step[1], bend[0], bend[1]]);
    }
    if rows.is_empty() {
        return k(0.0);
    }
    let count = rows.len() / 6;
    let table = DiscreteManifold::new(rows, 6, count).kernel();
    let frame = stokes::Frame::from_uv([u, v]);

    let area = Kernel::over(
        Monoid::SUM,
        0..u32::try_from(count).expect("too many segments"),
        |i| {
            let row = row_at(&table, i);
            let segment = stokes::Segment {
                start: [row(0), row(1)],
                step: [row(2), row(3)],
                bend: [row(4), row(5)],
            };
            stokes::piece(filter, segment, &frame)
        },
    );

    let cov = rule.coverage(&SignedArea(area));
    frame.mask_to_bounds(cov, bounds, filter)
}

mod stokes {
    use super::Filter;
    use pixelflow_core::Kernel;

    /// One outline quadratic segment `start + 2·step·t + bend·t²` read from the segment table.
    pub(super) struct Segment {
        pub(super) start: [Kernel; 2],
        pub(super) step: [Kernel; 2],
        pub(super) bend: [Kernel; 2],
    }

    /// Outline bounding box in outline coordinates.
    #[derive(Clone, Copy)]
    pub(super) struct Bounds {
        pub(super) left: f32,
        pub(super) top: f32,
        pub(super) right: f32,
        pub(super) bottom: f32,
    }

    /// Local coordinate sample `(u, v)`, its Jacobian `(∂u/∂X, ∂u/∂Y; ∂v/∂X, ∂v/∂Y)`,
    /// and its reciprocal determinant `1 / det(J)`, evaluated once outside the segment fold.
    pub(super) struct Frame {
        u: Kernel,
        v: Kernel,
        du_dx: Kernel,
        du_dy: Kernel,
        dv_dx: Kernel,
        dv_dy: Kernel,
        inv_det: Kernel,
    }

    impl Frame {
        pub(super) fn from_uv([u, v]: [&Kernel; 2]) -> Self {
            let du_dx = u.dx();
            let du_dy = u.dy();
            let dv_dx = v.dx();
            let dv_dy = v.dy();
            let inv_det = generated::inv_det(
                du_dx.clone(),
                du_dy.clone(),
                dv_dx.clone(),
                dv_dy.clone(),
                generated::Scalar::sink(),
            )
            .0;
            Self {
                u: u.clone(),
                v: v.clone(),
                du_dx,
                du_dy,
                dv_dx,
                dv_dy,
                inv_det,
            }
        }

        pub(super) fn mask_to_bounds(&self, cov: Kernel, bounds: Bounds, filter: Filter) -> Kernel {
            generated::mask_to_bounds(
                cov,
                self.u.clone(),
                self.v.clone(),
                self.du_dx.clone(),
                self.du_dy.clone(),
                self.dv_dx.clone(),
                self.dv_dy.clone(),
                bounds.left,
                bounds.right,
                bounds.top,
                bounds.bottom,
                filter.half_width(),
                generated::Scalar::sink(),
            )
            .0
        }
    }

    /// Signed Stokes area contribution of one segment table row under `filter` and `frame`.
    pub(super) fn piece(filter: Filter, segment: Segment, frame: &Frame) -> Kernel {
        let [p0x, p0y] = segment.start;
        let [s0x, s0y] = segment.step;
        let [b0x, b0y] = segment.bend;
        let eval = match filter {
            Filter::Box => {
                generated::stokes_piece_box as fn(_, _, _, _, _, _, _, _, _, _, _, _, _, _) -> _
            }
            Filter::Smooth => generated::stokes_piece_smooth,
        };
        eval(
            p0x,
            p0y,
            s0x,
            s0y,
            b0x,
            b0y,
            frame.u.clone(),
            frame.v.clone(),
            frame.du_dx.clone(),
            frame.du_dy.clone(),
            frame.dv_dx.clone(),
            frame.dv_dy.clone(),
            frame.inv_det.clone(),
            generated::Scalar::sink(),
        )
        .0
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "kernel! lowers each parameter to one scalar field of the program"
    )]
    mod generated {
        use pixelflow_compiler::kernel;
        use pixelflow_core::Kernel;

        /// Library-field carrier so `kernel!` lowers staged scalar expressions via
        /// `splice_term` — preserving segment-table reads and open fold binders
        /// without minting uniform slots.
        #[derive(Clone)]
        pub(super) struct Scalar(pub(super) Kernel);

        impl Scalar {
            pub(super) fn sink() -> Self {
                Self(Kernel::constant(0.0))
            }

            fn at(&self, value: &Kernel, _unused: &Kernel) -> Self {
                Self(value.clone())
            }
        }

        kernel! {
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

            /// Whether a canonicalized sub-arc overlaps the filter's vertical band.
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

            /// Monotone parameter sub-interval `[start, end] ⊆ [0, 1]`.
            struct Span {
                start: f32,
                end: f32,
            }

            /// Canonicalized monotone sub-arc oriented with increasing `x` and `y`
            /// and vertically clamped to `[-half, half]`.
            struct CanonicalArc {
                x_start: f32,
                rx_step: f32,
                rx_bend: f32,
                y_start: f32,
                ry_step: f32,
                ry_bend: f32,
                t0: f32,
                t1: f32,
                direction: f32,
                visibility: Visibility,
            }

            const BOX_HALF: f32 = 0.5;
            const SMOOTH_HALF: f32 = 1.0;

            /// `1 / (2·√3)`: half-width multiplier for 2-point Gauss–Legendre nodes
            /// `m ± w / (2·√3)` on `[t_left, t_right]`.
            const GL2_HALF_OFFSET: f32 = 0.288_675_13;

            /// 4-point Gauss–Legendre abscissae and weights on `[-1, 1]`.
            const GL4_X0: f32 = 0.339_981_04;
            const GL4_X1: f32 = 0.861_136_3;
            const GL4_W0: f32 = 0.652_145_15;
            const GL4_W1: f32 = 0.347_854_85;

            /// Normal denominator floor `2⁻¹⁰⁰` for `monotone_root` (matches `loop_blinn.rs`).
            const ROOT_FLOOR: f32 = 1.0 / 1_267_650_600_228_229_401_496_703_205_376.0;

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

            /// Restrict quadratic `ax` to `[s, t]` as Bézier control points `(a, b, c)`.
            fn axis_section(ax: Axis, s: f32, t: f32) -> Section {
                let a = axis_at(ax, s);
                let b = a + (t - s) * (ax.step + ax.bend * s);
                let c = axis_at(ax, t);
                Section { a, b, c }
            }

            /// Increasing root of `t·(2·step + bend·t) = delta`, exact at `bend = 0`.
            fn monotone_root(delta: f32, step: f32, bend: f32) -> f32 {
                delta * (1.0 / (step + (step * step + bend * delta).max(0.0).sqrt()).max(ROOT_FLOOR))
            }

            /// Pull one outline quadratic segment through the local inverse Jacobian
            /// and compute its sorted interior turning points in `(0, 1]`.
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
            /// and clamp vertically to `[-half, half]`.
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
                let sx = axis_section(x, span.start, span.end);
                let sy = axis_section(y, span.start, span.end);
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

                let t0 = monotone_root(-half - y_start, ry_step, ry_bend).clamp(0.0, 1.0);
                let t1 = monotone_root(half - y_start, ry_step, ry_bend).clamp(0.0, 1.0);

                CanonicalArc {
                    x_start,
                    rx_step,
                    rx_bend,
                    y_start,
                    ry_step,
                    ry_bend,
                    t0,
                    t1,
                    direction,
                    visibility: if visible {
                        Visibility::Visible
                    } else {
                        Visibility::Hidden
                    },
                }
            }

            /// Exact box-filtered Stokes integral on one monotone sub-arc `span`:
            ///
            /// `∫_{t₀}^{t₁} clamp(x(t) + ½, 0, 1) · y'(t) dt`
            ///   `= (y(t₁) − y(t_R)) + ∫_{t_L}^{t_R} (x(t) + ½) · y'(t) dt`.
            ///
            /// Since `(x(t) + ½) · y'(t)` has degree 3, 2-point Gauss–Legendre is exact.
            fn box_piece(pulled: PulledSegment, span: Span) -> f32 {
                let arc = canonicalize_piece(pulled, span, BOX_HALF);
                let t_left = monotone_root(-BOX_HALF - arc.x_start, arc.rx_step, arc.rx_bend)
                    .clamp(arc.t0, arc.t1);
                let t_right = monotone_root(BOX_HALF - arc.x_start, arc.rx_step, arc.rx_bend)
                    .clamp(arc.t0, arc.t1);

                let right_of_pixel = (arc.t1 - t_right)
                    * (arc.ry_step + arc.ry_step + arc.ry_bend * (t_right + arc.t1));

                // h · y'(t) = 0.5·(t_R − t_L) · 2·(ry_step + ry_bend·t) = w · (ry_step + ry_bend·t).
                let w = t_right - t_left;
                let m = 0.5 * (t_left + t_right);
                let off = w * GL2_HALF_OFFSET;
                let tm = m - off;
                let tp = m + off;
                let xm = (arc.x_start + BOX_HALF) + tm * (arc.rx_step + arc.rx_step + arc.rx_bend * tm);
                let xp = (arc.x_start + BOX_HALF) + tp * (arc.rx_step + arc.rx_step + arc.rx_bend * tp);
                let between = w
                    * (xm * (arc.ry_step + arc.ry_bend * tm) + xp * (arc.ry_step + arc.ry_bend * tp));

                match arc.visibility {
                    Visibility::Visible => arc.direction * (right_of_pixel + between),
                    Visibility::Hidden => 0.0,
                }
            }

            /// Horizontal CDF `Φ(u) = smoothstep((u + 1) / 2)` for `φ(u) = ¾(1 − u²)` on `[-1, 1]`.
            fn smooth_cdf(x: f32) -> f32 {
                let u = (0.5 * x + 0.5).clamp(0.0, 1.0);
                u * u * (3.0 - 2.0 * u)
            }

            /// Unnormalized smooth integrand `Φ(x(t)) · (1 − y(t)²) · (ry_step + ry_bend·t)`.
            fn smooth_eval(arc: CanonicalArc, t: f32) -> f32 {
                let x = arc.x_start + t * (arc.rx_step + arc.rx_step + arc.rx_bend * t);
                let y = arc.y_start + t * (arc.ry_step + arc.ry_step + arc.ry_bend * t);
                let psi = (1.0 - y * y).max(0.0);
                smooth_cdf(x) * psi * (arc.ry_step + arc.ry_bend * t)
            }

            /// Smooth C¹ Stokes integral on one monotone sub-arc `span`:
            ///
            /// `∫_{t₀}^{t₁} Φ(x(t)) · ¾(1 − y(t)²) · y'(t) dt`
            ///
            /// evaluated by 4-point Gauss–Legendre on the row-clipped span `[t₀, t₁]`.
            /// Because `Φ` is C¹ at `x = ±1`, no horizontal root clipping (`t_left`, `t_right`)
            /// is needed, and interior/exterior arcs (`Φ ∈ {0, 1}`) have degree 5 so
            /// 4-point Gauss–Legendre (exact to degree 7) reproduces 0 and 1 exactly.
            fn smooth_piece(pulled: PulledSegment, span: Span) -> f32 {
                let arc = canonicalize_piece(pulled, span, SMOOTH_HALF);

                let w = arc.t1 - arc.t0;
                let m = 0.5 * (arc.t0 + arc.t1);
                let h = 0.5 * w;
                let d0 = h * GL4_X0;
                let d1 = h * GL4_X1;
                let q0 = smooth_eval(arc, m - d0) + smooth_eval(arc, m + d0);
                let q1 = smooth_eval(arc, m - d1) + smooth_eval(arc, m + d1);
                let area = 0.75 * w * (GL4_W0 * q0 + GL4_W1 * q1);

                match arc.visibility {
                    Visibility::Visible => arc.direction * area,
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
                let p1 = box_piece(pulled, Span { start: 0.0, end: pulled.first });
                let p2 = if pulled.last > pulled.first {
                    box_piece(pulled, Span { start: pulled.first, end: pulled.last })
                } else {
                    0.0
                };
                let p3 = if pulled.last < 1.0 {
                    box_piece(pulled, Span { start: pulled.last, end: 1.0 })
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
                let p1 = smooth_piece(pulled, Span { start: 0.0, end: pulled.first });
                let p2 = if pulled.last > pulled.first {
                    smooth_piece(pulled, Span { start: pulled.first, end: pulled.last })
                } else {
                    0.0
                };
                let p3 = if pulled.last < 1.0 {
                    smooth_piece(pulled, Span { start: pulled.last, end: 1.0 })
                } else {
                    0.0
                };
                out.at(p1 + p2 + p3, 0.0)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vector::loop_blinn::glyph;
    use pixelflow_core::{Lattice, Manifold};

    fn bake(kernel: &Kernel, width: usize, height: usize) -> Vec<f32> {
        let compiled = Manifold::compile(kernel, [width as u32, height as u32]);
        Lattice::frame(width, height)
            .collapse(&compiled)
            .into_buffer()
    }

    fn quad_disk(cx: f32, cy: f32, r: f32) -> Outline {
        let on = [[cx + r, cy], [cx, cy + r], [cx - r, cy], [cx, cy - r]];
        let off = [
            [cx + r, cy + r],
            [cx - r, cy + r],
            [cx - r, cy - r],
            [cx + r, cy - r],
        ];
        let mut b = Outline::builder();
        b.move_to(on[0]);
        for i in 0..4 {
            b.quad_to(off[i], on[(i + 1) % 4]);
        }
        b.close().build()
    }

    fn crescent_outline(cx: f32, cy: f32, r: f32) -> Outline {
        Outline::builder()
            .move_to([cx, cy - r])
            .quad_to([cx + 1.35 * r, cy], [cx, cy + r])
            .quad_to([cx + 0.35 * r, cy], [cx, cy - r])
            .close()
            .build()
    }

    fn sharp_hook(cx: f32, cy: f32) -> Outline {
        Outline::builder()
            .move_to([cx - 8.0, cy - 6.0])
            .quad_to([cx + 18.0, cy + 16.0], [cx + 2.0, cy - 10.0])
            .quad_to([cx - 12.0, cy + 10.0], [cx - 8.0, cy - 6.0])
            .close()
            .build()
    }

    #[test]
    fn stokes_gauss_legendre_matches_loop_blinn_exact_area() {
        let (w, h) = (48, 48);
        let x = Kernel::x();
        let y = Kernel::y();
        for (name, outline) in [
            ("disk", quad_disk(24.3, 23.7, 14.5)),
            ("crescent", crescent_outline(20.2, 24.4, 15.0)),
            ("sharp_hook", sharp_hook(24.0, 24.0)),
        ] {
            let ref_buf = bake(&glyph(&outline).kernel(), w, h);
            let gl_buf = bake(&coverage_at(&outline, [&x, &y]), w, h);
            let max_diff = ref_buf
                .iter()
                .zip(&gl_buf)
                .map(|(&a, &b)| {
                    assert!(b.is_finite(), "{name}: non-finite coverage");
                    (a - b).abs()
                })
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-5,
                "{name}: 2-pt GL Stokes diverged from loop_blinn by {max_diff}"
            );
        }
    }

    #[test]
    fn coverage_with_smooth_filter_is_in_unit_range_and_exact_inside_outside() {
        let (w, h) = (48, 48);
        let outline = quad_disk(24.0, 24.0, 12.0);
        let x = Kernel::x();
        let y = Kernel::y();
        let buf = bake(
            &coverage_with(&outline, [&x, &y], FillRule::NonZero, Filter::Smooth),
            w,
            h,
        );
        let mut saw_edge = false;
        for py in 0..h {
            for px in 0..w {
                let c = buf[py * w + px];
                assert!(
                    c.is_finite() && (0.0..=1.0).contains(&c),
                    "smooth coverage out of [0, 1] at ({px}, {py}): {c}"
                );
                if c > 0.05 && c < 0.95 {
                    saw_edge = true;
                }
            }
        }
        assert!(saw_edge, "expected smooth fractional values on edges");
        // Deep inside (center at 24, 24) must be exact 1.0.
        assert_eq!(buf[24 * w + 24], 1.0, "center must read exact 1.0");
        assert_eq!(buf[22 * w + 26], 1.0, "interior pixel must read exact 1.0");
        // Far outside must be exact 0.0.
        assert_eq!(buf[2 * w + 2], 0.0, "exterior pixel must read exact 0.0");
        assert_eq!(buf[45 * w + 45], 0.0, "exterior pixel must read exact 0.0");
    }

    #[test]
    fn coverage_with_even_odd_punches_holes() {
        let (w, h) = (48, 48);
        // Two concentric disks with the SAME winding direction.
        let mut outline = quad_disk(24.0, 24.0, 16.0);
        outline.append(quad_disk(24.0, 24.0, 7.0));
        let x = Kernel::x();
        let y = Kernel::y();

        for filter in [Filter::Box, Filter::Smooth] {
            let nz = bake(
                &coverage_with(&outline, [&x, &y], FillRule::NonZero, filter),
                w,
                h,
            );
            let eo = bake(
                &coverage_with(&outline, [&x, &y], FillRule::EvenOdd, filter),
                w,
                h,
            );
            // Center (winding = 2): filled under NonZero, punched hole under EvenOdd.
            assert_eq!(nz[24 * w + 24], 1.0, "{filter:?}: NonZero center filled");
            assert_eq!(eo[24 * w + 24], 0.0, "{filter:?}: EvenOdd center punched");
            // Ring midpoint (x = 35, y = 24, distance 11 from center, between r=7 and r=16): filled under both.
            assert_eq!(nz[24 * w + 35], 1.0, "{filter:?}: NonZero ring filled");
            assert_eq!(eo[24 * w + 35], 1.0, "{filter:?}: EvenOdd ring filled");
            // Outside: empty under both.
            assert_eq!(nz[2 * w + 2], 0.0, "{filter:?}: NonZero outside empty");
            assert_eq!(eo[2 * w + 2], 0.0, "{filter:?}: EvenOdd outside empty");
        }
    }

    #[test]
    fn coverage_at_under_nonlinear_warp_and_rotation() {
        let (w, h) = (48, 48);
        // Local quadratic disk centered at (0, 0) of radius 10.
        let outline = quad_disk(0.0, 0.0, 10.0);

        // Smooth nonlinear map: rotation + squash + gentle sinusoidal bend.
        let theta = 0.55f32;
        let (sin_t, cos_t) = theta.sin_cos();
        let sx = 0.85f32;
        let sy = 1.25f32;
        let amp = 1.5f32;
        let freq = 0.12f32;

        let x = Kernel::x().sub(&k(24.0));
        let y = Kernel::y().sub(&k(24.0));
        let rx = x.mul(&k(cos_t)).add(&y.mul(&k(sin_t)));
        let ry = y.mul(&k(cos_t)).sub(&x.mul(&k(sin_t)));
        let u = rx.mul(&k(sx)).add(&ry.mul(&k(freq)).sin().mul(&k(amp)));
        let v = ry.mul(&k(sy));

        let actual = bake(&coverage_at(&outline, [&u, &v]), w, h);

        // Independent f64 supersampled area oracle on the exact warped map.
        let map_f64 = |px: f64, py: f64| -> (f64, f64) {
            let x = px - 24.0;
            let y = py - 24.0;
            let rx = x * f64::from(cos_t) + y * f64::from(sin_t);
            let ry = y * f64::from(cos_t) - x * f64::from(sin_t);
            let uu = rx * f64::from(sx) + (ry * f64::from(freq)).sin() * f64::from(amp);
            let vv = ry * f64::from(sy);
            (uu, vv)
        };
        let inside_quad_disk = |uu: f64, vv: f64| -> bool {
            let r = 10.0f64;
            let ax = uu.abs();
            let ay = vv.abs();
            if ax > r || ay > r {
                return false;
            }
            let t = 1.0 - (1.0 - ay / r).max(0.0).sqrt();
            let x_edge = r * (1.0 - t * t);
            ax < x_edge
        };

        let sub = 16usize;
        let inv_n2 = 1.0 / ((sub * sub) as f64);
        let mut max_err = 0.0f64;
        for py in 0..h {
            for px in 0..w {
                let mut hits = 0usize;
                for sy_i in 0..sub {
                    let y_s = py as f64 - 0.5 + (sy_i as f64 + 0.5) / sub as f64;
                    for sx_i in 0..sub {
                        let x_s = px as f64 - 0.5 + (sx_i as f64 + 0.5) / sub as f64;
                        let (uu, vv) = map_f64(x_s, y_s);
                        if inside_quad_disk(uu, vv) {
                            hits += 1;
                        }
                    }
                }
                let expected = hits as f64 * inv_n2;
                let got = f64::from(actual[py * w + px]);
                assert!(got.is_finite());
                max_err = max_err.max((got - expected).abs());
            }
        }
        assert!(
            max_err < 0.025,
            "warped & rotated coverage max error vs 16x16 f64 oracle: {max_err}"
        );
    }

    #[test]
    fn outline_coverage_at_map_matches_coverage_at_under_affine_and_nonlinear_warps() {
        use crate::coord::Map;

        let (w, h) = (36, 36);
        let outline = quad_disk(0.0, 0.0, 8.0);
        let base = outline.coverage();

        // 1. Identity map.
        let id = Map::id();
        assert_eq!(
            bake(base.at(&id).kernel(), w, h),
            bake(&coverage_at(&outline, id.pair()), w, h),
            "identity map mismatch"
        );

        // 2. Translate + rotate + anisotropic scale.
        let affine = Map::translate(18.0, 18.0)
            .then(Map::rotate(0.65))
            .then(Map::scale(1.3, 0.8));
        let via_at = bake(base.at(&affine).kernel(), w, h);
        let via_direct = bake(&coverage_at(&outline, affine.pair()), w, h);
        for (i, (&a, &b)) in via_at.iter().zip(&via_direct).enumerate() {
            assert!(
                (a - b).abs() < 1e-4,
                "affine .at mismatch at {i}: {a} vs {b}"
            );
        }

        // 3. Nonlinear swirl warp.
        let swirl = Map::translate(18.0, 18.0)
            .then(Map::rotate(Kernel::x().hypot(&Kernel::y()).mul(&k(0.05))));
        let via_at = bake(base.at(&swirl).kernel(), w, h);
        let via_direct = bake(&coverage_at(&outline, swirl.pair()), w, h);
        for (i, (&a, &b)) in via_at.iter().zip(&via_direct).enumerate() {
            assert!(
                (a - b).abs() < 1e-4,
                "swirl .at mismatch at {i}: {a} vs {b}"
            );
        }

        // 4. Smooth + EvenOdd composed through Map.
        let smooth_cov = outline.coverage_with(FillRule::EvenOdd, Filter::Smooth);
        let via_at = bake(smooth_cov.at(&affine).kernel(), w, h);
        let via_direct = bake(
            &coverage_with(&outline, affine.pair(), FillRule::EvenOdd, Filter::Smooth),
            w,
            h,
        );
        for (i, (&a, &b)) in via_at.iter().zip(&via_direct).enumerate() {
            assert!(
                (a - b).abs() < 1e-4,
                "smooth .at mismatch at {i}: {a} vs {b}"
            );
        }
    }

    #[test]
    fn coverage_with_sheared_frame_matches_oracle() {
        let (w, h) = (48, 48);
        let outline = quad_disk(0.0, 0.0, 10.0);

        // Asymmetric affine shear: J = [[1.0, 0.8], [-0.25, 1.0]], det(J) = 1.2.
        // Distinct off-diagonal entries (du/dy = 0.8, dv/dx = -0.25) ensure
        // swapping the off-diagonal Jacobian terms fails loudly on both filters.
        let b_shear = 0.8f32;
        let c_shear = -0.25f32;

        let x = Kernel::x().sub(&k(24.0));
        let y = Kernel::y().sub(&k(24.0));
        let u = x.add(&y.mul(&k(b_shear)));
        let v = x.mul(&k(c_shear)).add(&y);

        let map_f64 = |px: f64, py: f64| -> (f64, f64) {
            let x = px - 24.0;
            let y = py - 24.0;
            (x + f64::from(b_shear) * y, f64::from(c_shear) * x + y)
        };
        let inside_quad_disk = |uu: f64, vv: f64| -> bool {
            let r = 10.0f64;
            let ax = uu.abs();
            let ay = vv.abs();
            if ax > r || ay > r {
                return false;
            }
            let t = 1.0 - (1.0 - ay / r).max(0.0).sqrt();
            let x_edge = r * (1.0 - t * t);
            ax < x_edge
        };

        let transposed_map_f64 = |px: f64, py: f64| -> (f64, f64) {
            let x = px - 24.0;
            let y = py - 24.0;
            (x + f64::from(c_shear) * y, f64::from(b_shear) * x + y)
        };

        // 1. Box filter on [-0.5, 0.5]^2.
        let actual_box = bake(
            &coverage_with(&outline, [&u, &v], FillRule::NonZero, Filter::Box),
            w,
            h,
        );
        let sub_box = 16usize;
        let inv_n2 = 1.0 / ((sub_box * sub_box) as f64);
        let mut max_box_err = 0.0f64;
        let mut max_box_transposed_diff = 0.0f64;
        for py in 0..h {
            for px in 0..w {
                let mut hits = 0usize;
                let mut transposed_hits = 0usize;
                for sy_i in 0..sub_box {
                    let y_s = py as f64 - 0.5 + (sy_i as f64 + 0.5) / sub_box as f64;
                    for sx_i in 0..sub_box {
                        let x_s = px as f64 - 0.5 + (sx_i as f64 + 0.5) / sub_box as f64;
                        let (uu, vv) = map_f64(x_s, y_s);
                        if inside_quad_disk(uu, vv) {
                            hits += 1;
                        }
                        let (tu, tv) = transposed_map_f64(x_s, y_s);
                        if inside_quad_disk(tu, tv) {
                            transposed_hits += 1;
                        }
                    }
                }
                let expected = hits as f64 * inv_n2;
                let transposed = transposed_hits as f64 * inv_n2;
                let got = f64::from(actual_box[py * w + px]);
                assert!(got.is_finite());
                max_box_err = max_box_err.max((got - expected).abs());
                max_box_transposed_diff = max_box_transposed_diff.max((got - transposed).abs());
            }
        }
        assert!(
            max_box_err < 0.02,
            "sheared Box coverage max error vs 16x16 f64 oracle: {max_box_err}"
        );
        assert!(
            max_box_transposed_diff > 0.5,
            "sheared Box test should distinguish transposed Jacobian: {max_box_transposed_diff}"
        );

        // 2. Smooth filter on [-1, 1]^2 with separable weight 3/4 * (1 - d^2).
        let actual_smooth = bake(
            &coverage_with(&outline, [&u, &v], FillRule::NonZero, Filter::Smooth),
            w,
            h,
        );
        let sub_smooth = 24usize;
        let mut max_smooth_err = 0.0f64;
        let mut max_smooth_transposed_diff = 0.0f64;
        for py in 0..h {
            for px in 0..w {
                let mut weight_hit = 0.0f64;
                let mut weight_transposed = 0.0f64;
                let mut weight_total = 0.0f64;
                for sy_i in 0..sub_smooth {
                    let dy = -1.0 + 2.0 * (sy_i as f64 + 0.5) / sub_smooth as f64;
                    let wy = 0.75 * (1.0 - dy * dy);
                    let y_s = py as f64 + dy;
                    for sx_i in 0..sub_smooth {
                        let dx = -1.0 + 2.0 * (sx_i as f64 + 0.5) / sub_smooth as f64;
                        let wx = 0.75 * (1.0 - dx * dx);
                        let w_xy = wx * wy;
                        weight_total += w_xy;
                        let (uu, vv) = map_f64(px as f64 + dx, y_s);
                        if inside_quad_disk(uu, vv) {
                            weight_hit += w_xy;
                        }
                        let (tu, tv) = transposed_map_f64(px as f64 + dx, y_s);
                        if inside_quad_disk(tu, tv) {
                            weight_transposed += w_xy;
                        }
                    }
                }
                let expected = weight_hit / weight_total;
                let transposed = weight_transposed / weight_total;
                let got = f64::from(actual_smooth[py * w + px]);
                assert!(got.is_finite());
                max_smooth_err = max_smooth_err.max((got - expected).abs());
                max_smooth_transposed_diff =
                    max_smooth_transposed_diff.max((got - transposed).abs());
            }
        }
        assert!(
            max_smooth_err < 0.08,
            "sheared Smooth coverage max error vs 24x24 f64 oracle: {max_smooth_err}"
        );
        assert!(
            max_smooth_transposed_diff > 0.5,
            "sheared Smooth test should distinguish transposed Jacobian: {max_smooth_transposed_diff}"
        );
    }
}
