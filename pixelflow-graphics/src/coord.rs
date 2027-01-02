//! Smooth 2-D coordinate maps (`ℝ² → ℝ²`) and contravariant pullback.
//!
//! [`Map`] forms a category under [`Map::id`] and [`Map::then`]:
//!
//! ```text
//! id(x, y)       = (x, y)
//! (f.then(g))(p) = g(f(p))
//! ```
//!
//! Every scalar field ([`Kernel`]), unit field ([`crate::unit::Unit`]), record
//! ([`RecordKernel`]), and color ([`Rgba`]) is a contravariant functor on
//! `Map`:
//!
//! ```text
//! id.apply(f)          = f
//! a.then(b).apply(f)   = a.apply(&b.apply(f))
//! ```
//!
//! Rigid rotation, vortex swirls, storm eyes, and Archimedean spirals are all
//! one generator — [`Map::rotate`] — evaluated with a constant, uniform, or
//! spatially varying angle field. Heightfield refraction ([`Map::refract`])
//! and divergence-free curl flow ([`Map::curl`]) are induced directly by
//! symbolic derivatives (`Kernel::dx` / `Kernel::dy`).

use crate::colors::Rgba;
use core::f32::consts::{PI, TAU};
use pixelflow_core::{Kernel, Record, RecordKernel};

fn k(v: f32) -> Kernel {
    Kernel::constant(v)
}

mod fields {
    use pixelflow_compiler::kernel;

    kernel! {
        const TAU: f32 = 6.2831855;

        /// A 2-D coordinate pair `(u, v)`.
        pub struct Point2 {
            pub u: f32,
            pub v: f32,
        }

        /// Canonical `[0, 1] × ℝ` segment coordinates plus segment length.
        pub struct SegmentFrame {
            pub u: f32,
            pub v: f32,
            pub len: f32,
        }

        /// Centered periodic tile local coordinates `(u, v)` plus integer cell `(cx, cy)`.
        pub struct TileFrame {
            pub u: f32,
            pub v: f32,
            pub cx: f32,
            pub cy: f32,
        }

        /// Safe division `X / (Y == 0 ? 1 : Y)` for coordinate scaling.
        pub fn safe_div() -> f32 {
            let safe = if Y == 0.0 { 1.0 } else { Y };
            X / safe
        }

        /// Pullback rotation `(X cos θ + Y sin θ, Y cos θ - X sin θ)` via versine
        /// `cos θ - 1 = -2 sin²(θ/2)` so `θ == 0` is bit-for-bit exact `(X, Y)`.
        pub fn rotate_map(angle: impl Fn(f32, f32) -> f32) -> Point2 {
            let a = angle(X, Y);
            let half = 0.5 * a;
            let sh = half.sin();
            let ch = half.cos();
            let cm1 = -2.0 * sh * sh;
            let sa = 2.0 * sh * ch;
            Point2 {
                u: X + X * cm1 + Y * sa,
                v: Y + Y * cm1 - X * sa,
            }
        }

        /// Dihedral `n`-fold radial fold into half-sector `[0, π/n]`.
        pub fn fold_radial_map(
            sector: impl Fn(f32, f32) -> f32,
            half: impl Fn(f32, f32) -> f32,
        ) -> Point2 {
            let r = X.hypot(Y);
            let zero = (X == 0.0) & (Y == 0.0);
            let safe_x = if zero { 1.0 } else { X };
            let theta = Y.atan2(safe_x);
            let sec = sector(X, Y);
            let h = half(X, Y);
            let wrapped = theta - (theta / sec).floor() * sec;
            let folded = h - (wrapped - h).abs();
            Point2 {
                u: r * folded.cos(),
                v: r * folded.sin(),
            }
        }

        /// Polar coordinates `(hypot(X, Y), atan2(Y, X) / TAU)`, finite at `(0, 0)`.
        pub fn polar_map() -> Point2 {
            let r = X.hypot(Y);
            let zero = (X == 0.0) & (Y == 0.0);
            let safe_x = if zero { 1.0 } else { X };
            Point2 {
                u: r,
                v: Y.atan2(safe_x) / TAU,
            }
        }

        /// Orientation-preserving similarity mapping `a -> (0, 0)` and `b -> (1, 0)`.
        pub fn segment_map(
            ax: impl Fn(f32, f32) -> f32,
            ay: impl Fn(f32, f32) -> f32,
            bx: impl Fn(f32, f32) -> f32,
            by: impl Fn(f32, f32) -> f32,
        ) -> SegmentFrame {
            let ax0 = ax(X, Y);
            let ay0 = ay(X, Y);
            let dx = bx(X, Y) - ax0;
            let dy = by(X, Y) - ay0;
            let len_sq = dx * dx + dy * dy;
            let len = len_sq.sqrt();
            let inv_len_sq = 1.0 / len_sq.max(1e-12);
            let rx = X - ax0;
            let ry = Y - ay0;
            SegmentFrame {
                u: (rx * dx + ry * dy) * inv_len_sq,
                v: (ry * dx - rx * dy) * inv_len_sq,
                len,
            }
        }

        // A reciprocal estimate can miss by several cells far from the
        // origin. Recenter once in local units, then resolve the half-open
        // boundary by comparing distances in the original coordinate system.
        fn tile_index(x: f32, period: f32) -> f32 {
            let coarse = (x / period).round();
            let offset = ((x - coarse * period) / period).round();
            let candidate = coarse + offset;
            let distance = x - candidate * period;
            let twice = distance + distance;
            if twice >= period {
                candidate + 1.0
            } else if twice < -period {
                candidate - 1.0
            } else {
                candidate
            }
        }

        /// Centered periodic tiling into `[-w/2, w/2) × [-h/2, h/2)` plus integer cell `(cx, cy)`.
        pub fn tile_map(
            w: impl Fn(f32, f32) -> f32,
            h: impl Fn(f32, f32) -> f32,
        ) -> TileFrame {
            let ww = w(X, Y);
            let hh = h(X, Y);
            let cx = tile_index(X, ww);
            let cy = tile_index(Y, hh);
            TileFrame {
                u: X - cx * ww,
                v: Y - cy * hh,
                cx,
                cy,
            }
        }
    }
}

/// A smooth 2-D coordinate map `(X, Y) ↦ (u, v)` over $\mathbb{R}^2$.
#[derive(Clone)]
pub struct Map {
    u: Kernel,
    v: Kernel,
}

impl Map {
    // ─────────────────── core category & inspection ───────────────────

    /// The identity map `(X, Y)`.
    #[must_use]
    pub fn id() -> Self {
        Self {
            u: Kernel::x(),
            v: Kernel::y(),
        }
    }

    /// Construct a coordinate map from explicit `(u, v)` kernels.
    #[must_use]
    pub fn new(u: impl Into<Kernel>, v: impl Into<Kernel>) -> Self {
        Self {
            u: u.into(),
            v: v.into(),
        }
    }

    fn from_point2(p: RecordKernel<fields::Point2>) -> Self {
        Self {
            u: p.project(fields::Point2::U),
            v: p.project(fields::Point2::V),
        }
    }

    /// The first output coordinate `u(X, Y)`.
    #[must_use]
    pub fn u(&self) -> &Kernel {
        &self.u
    }

    /// The second output coordinate `v(X, Y)`.
    #[must_use]
    pub fn v(&self) -> &Kernel {
        &self.v
    }

    /// Borrow both output coordinates `[&u, &v]`.
    #[must_use]
    pub fn pair(&self) -> [&Kernel; 2] {
        [&self.u, &self.v]
    }

    /// Compose maps in diagram order: `(self.then(next))(p) = next(self(p))`.
    ///
    /// Satisfies contravariant pullback: `self.then(next).apply(f) == self.apply(&next.apply(f))`.
    #[must_use]
    pub fn then(self, next: Self) -> Self {
        Self {
            u: next.u.at(&self.u, &self.v),
            v: next.v.at(&self.u, &self.v),
        }
    }

    /// Pull a scalar [`Kernel`] back along this map (`f.at(&self.u, &self.v)`).
    #[must_use]
    pub fn apply(&self, f: &Kernel) -> Kernel {
        f.at(&self.u, &self.v)
    }

    /// Pull a [`RecordKernel`] back along this map (`r.at(&self.u, &self.v)`).
    #[must_use]
    pub fn apply_record<R: Record>(&self, r: &RecordKernel<R>) -> RecordKernel<R> {
        r.at(&self.u, &self.v)
    }

    /// Pull an [`Rgba`] paint field back along this map (`color.at(&self.u, &self.v)`).
    #[must_use]
    pub fn pull(&self, color: &Rgba) -> Rgba {
        color.at(&self.u, &self.v)
    }

    /// Signed Jacobian determinant `∂u/∂X · ∂v/∂Y − ∂u/∂Y · ∂v/∂X` via symbolic derivatives.
    #[must_use]
    pub fn jacobian_det(&self) -> Kernel {
        self.u
            .dx()
            .mul(&self.v.dy())
            .sub(&self.u.dy().mul(&self.v.dx()))
    }

    // ─────────────────────── canonical generators ───────────────────────

    /// Translate coordinates by `(-dx, -dy)` so a shape at `(0, 0)` lands at `(dx, dy)`.
    #[must_use]
    pub fn translate(dx: impl Into<Kernel>, dy: impl Into<Kernel>) -> Self {
        let dx = dx.into();
        let dy = dy.into();
        Self {
            u: Kernel::x().sub(&dx),
            v: Kernel::y().sub(&dy),
        }
    }

    /// Displace sample coordinates by `(+du, +dv)` (samples at `p + Δ`).
    #[must_use]
    pub fn displace(du: impl Into<Kernel>, dv: impl Into<Kernel>) -> Self {
        let du = du.into();
        let dv = dv.into();
        Self {
            u: Kernel::x().add(&du),
            v: Kernel::y().add(&dv),
        }
    }

    /// Scale coordinates by `(1 / sx, 1 / sy)` so a shape scales by `(sx, sy)`.
    ///
    /// Guards zero scale factors safely so degenerate inputs stay finite.
    #[must_use]
    pub fn scale(sx: impl Into<Kernel>, sy: impl Into<Kernel>) -> Self {
        let sx = sx.into();
        let sy = sy.into();
        let div = fields::safe_div();
        Self {
            u: div.at(Kernel::x(), sx),
            v: div.at(Kernel::y(), sy),
        }
    }

    /// Pull back by `angle` radians: `(X cos θ + Y sin θ, Y cos θ - X sin θ)`.
    ///
    /// Works identically for constants, uniforms, and spatially varying fields
    /// (vortex swirls, storm eyes, Archimedean spirals). Uses the versine form
    /// `cos θ - 1 = -2 sin²(θ/2)` so `angle == 0` is bit-for-bit exact `(X, Y)`.
    #[must_use]
    pub fn rotate(angle: impl Into<Kernel>) -> Self {
        Self::from_point2(fields::rotate_map(angle.into()))
    }

    /// Reflect across the Y axis: `(-X, Y)`.
    #[must_use]
    pub fn mirror_x() -> Self {
        Self {
            u: Kernel::x().neg(),
            v: Kernel::y(),
        }
    }

    /// Reflect across the X axis: `(X, -Y)`.
    #[must_use]
    pub fn mirror_y() -> Self {
        Self {
            u: Kernel::x(),
            v: Kernel::y().neg(),
        }
    }

    /// Bilateral fold across the Y axis: `(|X|, Y)`.
    #[must_use]
    pub fn fold_x() -> Self {
        Self {
            u: Kernel::x().abs(),
            v: Kernel::y(),
        }
    }

    /// Bilateral fold across the X axis: `(X, |Y|)`.
    #[must_use]
    pub fn fold_y() -> Self {
        Self {
            u: Kernel::x(),
            v: Kernel::y().abs(),
        }
    }

    /// Dihedral `n`-fold radial symmetry folding the plane into half-sector `[0, π/n]`.
    ///
    /// # Panics
    /// Panics if `n` is not finite or `< 1.0`.
    #[must_use]
    pub fn fold_radial(n: f32) -> Self {
        assert!(
            n.is_finite() && n >= 1.0,
            "Map::fold_radial expects finite n >= 1.0, got {n}"
        );
        Self::from_point2(fields::fold_radial_map(k(TAU / n), k(PI / n)))
    }

    /// Polar coordinates `(hypot(X, Y), atan2(Y, X) / TAU)`.
    #[must_use]
    pub fn polar() -> Self {
        Self::from_point2(fields::polar_map())
    }

    /// Pinhole perspective ground plane `(X / max(Y, 1), focal / max(Y, 1))`.
    ///
    /// # Panics
    /// Panics if `focal` is not finite and positive.
    #[must_use]
    pub fn floor(focal: f32) -> Self {
        assert!(
            focal.is_finite() && focal > 0.0,
            "Map::floor expects finite positive focal length, got {focal}"
        );
        let denom = Kernel::y().max(&k(1.0));
        Self {
            u: Kernel::x().div(&denom),
            v: k(focal).div(&denom),
        }
    }

    /// Canonical `[0, 1] × ℝ` similarity frame for the segment `a -> b`, plus
    /// the Euclidean segment length.
    ///
    /// Maps `a -> (0, 0)`, `b -> (1, 0)`, and `(a + b) / 2 -> (0.5, 0)`.
    #[must_use]
    pub fn segment([ax, ay]: [&Kernel; 2], [bx, by]: [&Kernel; 2]) -> (Self, Kernel) {
        let frame = fields::segment_map(ax.clone(), ay.clone(), bx.clone(), by.clone());
        (
            Self {
                u: frame.project(fields::SegmentFrame::U),
                v: frame.project(fields::SegmentFrame::V),
            },
            frame.project(fields::SegmentFrame::LEN),
        )
    }

    /// Centered periodic tiling into `[-w/2, w/2) × [-h/2, h/2)` plus integer
    /// cell coordinates `[cell_x, cell_y]`.
    ///
    /// # Panics
    /// Panics if `w` or `h` is not finite and positive.
    #[must_use]
    pub fn tile(w: f32, h: f32) -> (Self, [Kernel; 2]) {
        assert!(
            w.is_finite() && w > 0.0 && h.is_finite() && h > 0.0,
            "Map::tile expects finite positive cell dimensions, got ({w}, {h})"
        );
        let frame = fields::tile_map(k(w), k(h));
        (
            Self {
                u: frame.project(fields::TileFrame::U),
                v: frame.project(fields::TileFrame::V),
            },
            [
                frame.project(fields::TileFrame::CX),
                frame.project(fields::TileFrame::CY),
            ],
        )
    }

    /// Heightfield-induced refraction displacement: `p + strength · ∇height`.
    #[must_use]
    pub fn refract(height: &Kernel, strength: impl Into<Kernel>) -> Self {
        let s = strength.into();
        Self::displace(s.mul(&height.dx()), s.mul(&height.dy()))
    }

    /// Divergence-free curl displacement from a scalar stream potential `ψ`:
    /// `p + strength · (∂ψ/∂Y, -∂ψ/∂X)`.
    #[must_use]
    pub fn curl(potential: &Kernel, strength: impl Into<Kernel>) -> Self {
        let s = strength.into();
        Self::displace(s.mul(&potential.dy()), s.mul(&potential.dx()).neg())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::f32::consts::FRAC_PI_2;
    use pixelflow_core::Lattice;

    fn eval_map(m: &Map, x: f32, y: f32) -> (f32, f32) {
        (Lattice::eval_at(m.u(), x, y), Lattice::eval_at(m.v(), x, y))
    }

    #[test]
    fn map_identity_and_associativity() {
        let f = Kernel::x()
            .mul(&Kernel::x())
            .add(&Kernel::y().mul(&k(3.0)))
            .sub(&Kernel::x().mul(&Kernel::y()));

        let id = Map::id();
        let grid = Lattice::frame(13, 9);
        let base = grid.bake(&f);
        let via_id = grid.bake(&id.apply(&f));
        assert_eq!(base.buffer(), via_id.buffer());

        // Contravariant composition: a.then(b).apply(f) == a.apply(&b.apply(f)).
        let a = Map::translate(3.0, -2.0).then(Map::scale(2.0, 0.5));
        let b = Map::rotate(0.7).then(Map::translate(-1.5, 4.0));
        let composed = a.clone().then(b.clone()).apply(&f);
        let staged = a.apply(&b.apply(&f));

        let c_buf = grid.bake(&composed);
        let s_buf = grid.bake(&staged);
        for (i, (&cv, &sv)) in c_buf.buffer().iter().zip(s_buf.buffer()).enumerate() {
            assert!(
                (cv - sv).abs() < 1e-3,
                "composition mismatch at {i}: {cv} vs {sv}"
            );
        }

        // Jacobian determinant of scale(2, 4) is 1 / (2 * 4) = 0.125.
        let jac = Map::scale(2.0, 4.0).jacobian_det();
        assert!((Lattice::eval_at(&jac, 3.0, 5.0) - 0.125).abs() < 1e-5);
    }

    #[test]
    fn rotate_zero_is_bit_exact_and_quarter_turn_and_swirl_match_oracles() {
        // Bit-exact identity at angle == 0.
        let r0 = Map::rotate(0.0);
        let grid = Lattice::frame(13, 9);
        let bx = grid.bake(&Kernel::x());
        let by = grid.bake(&Kernel::y());
        let rx = grid.bake(r0.u());
        let ry = grid.bake(r0.v());
        assert_eq!(bx.buffer(), rx.buffer());
        assert_eq!(by.buffer(), ry.buffer());

        // Quarter turn: (X cos π/2 + Y sin π/2, Y cos π/2 - X sin π/2) = (Y, -X).
        let r90 = Map::rotate(FRAC_PI_2);
        for (x, y) in [(1.0_f32, 0.0), (0.0, 1.0), (3.0, -4.0), (-2.5, 6.25)] {
            let (u, v) = eval_map(&r90, x, y);
            assert!((u - y).abs() < 1e-3, "r90.u({x},{y}) = {u}, want {y}");
            assert!((v - (-x)).abs() < 1e-3, "r90.v({x},{y}) = {v}, want {}", -x);
        }

        // Spatially varying twist * window(r) preserves exact radius everywhere.
        let r = Kernel::x().hypot(&Kernel::y());
        let win = k(1.0).sub(&r.div(&k(15.0))).clamp(&k(0.0), &k(1.0));
        let swirl = Map::rotate(win.mul(&win).mul(&k(2.5)));
        for (x, y) in [
            (3.0_f32, 4.0),
            (-5.0, 2.0),
            (0.0, 7.0),
            (8.0, -6.0),
            (20.0, 0.0),
        ] {
            let (u, v) = eval_map(&swirl, x, y);
            assert!(
                (u.hypot(v) - x.hypot(y)).abs() < 1e-3,
                "swirl changed radius at ({x},{y}): {} vs {}",
                u.hypot(v),
                x.hypot(y)
            );
        }
    }

    #[test]
    fn fold_radial_six_satisfies_dihedral_symmetry_oracle() {
        let fold = Map::fold_radial(6.0);
        // Origin stays finite and exact (0, 0).
        assert_eq!(eval_map(&fold, 0.0, 0.0), (0.0, 0.0));

        // Base point at radius 5, angle α = 0.15 rad ∈ (0, π/6).
        let r = 5.0_f32;
        let alpha = 0.15_f32;
        let want_u = r * alpha.cos();
        let want_v = r * alpha.sin();

        // All 12 dihedral images (±alpha + k * TAU/6) must fold to (want_u, want_v).
        for step in 0..6 {
            for sign in [-1.0_f32, 1.0] {
                let theta = sign * alpha + (step as f32) * (TAU / 6.0);
                let (u, v) = eval_map(&fold, r * theta.cos(), r * theta.sin());
                assert!(
                    (u - want_u).abs() < 1e-3 && (v - want_v).abs() < 1e-3,
                    "fold_radial(6) at step={step} sign={sign}: ({u},{v}) vs ({want_u},{want_v})"
                );
            }
        }
    }

    #[test]
    fn segment_maps_endpoints_and_midpoint_into_unit_frame() {
        let a = [k(1.0), k(2.0)];
        let b = [k(4.0), k(6.0)]; // 3-4-5 segment, len = 5
        let (seg, len) = Map::segment([&a[0], &a[1]], [&b[0], &b[1]]);

        assert!((Lattice::eval_at(&len, 0.0, 0.0) - 5.0).abs() < 1e-5);

        for (x, y, wu, wv) in [
            (1.0_f32, 2.0, 0.0, 0.0),         // a -> (0, 0)
            (4.0, 6.0, 1.0, 0.0),             // b -> (1, 0)
            (2.5, 4.0, 0.5, 0.0),             // midpoint -> (0.5, 0)
            (1.0 - 4.0, 2.0 + 3.0, 0.0, 1.0), // perpendicular offset of length 5 -> (0, 1)
        ] {
            let (u, v) = eval_map(&seg, x, y);
            assert!((u - wu).abs() < 2e-3, "seg.u({x},{y}) = {u}, want {wu}");
            assert!((v - wv).abs() < 2e-3, "seg.v({x},{y}) = {v}, want {wv}");
        }
    }

    #[test]
    fn tile_is_periodic_and_reports_centered_local_coords_and_cell_indices() {
        let (w, h) = (4.0_f32, 6.0_f32);
        let (local, [cx, cy]) = Map::tile(w, h);

        for (x, y, want_u, want_v, want_cx, want_cy) in [
            (0.0_f32, 0.0, 0.0, 0.0, 0.0, 0.0),
            (1.5, -2.5, 1.5, -2.5, 0.0, 0.0),
            (4.0, 6.0, 0.0, 0.0, 1.0, 1.0),
            (5.5, -8.5, 1.5, -2.5, 1.0, -1.0),
            (-4.0, -6.0, 0.0, 0.0, -1.0, -1.0),
            (-2.0, -3.0, -2.0, -3.0, 0.0, 0.0),
            (2.0, 3.0, -2.0, -3.0, 1.0, 1.0),
        ] {
            let (u, v) = eval_map(&local, x, y);
            let ix = Lattice::eval_at(&cx, x, y);
            let iy = Lattice::eval_at(&cy, x, y);
            assert!((u - want_u).abs() < 1e-5, "u({x},{y}) = {u}, want {want_u}");
            assert!((v - want_v).abs() < 1e-5, "v({x},{y}) = {v}, want {want_v}");
            assert!(
                (ix - want_cx).abs() < 1e-5,
                "cx({x},{y}) = {ix}, want {want_cx}"
            );
            assert!(
                (iy - want_cy).abs() < 1e-5,
                "cy({x},{y}) = {iy}, want {want_cy}"
            );
        }
    }

    #[test]
    fn tiles_resolve_both_sides_of_remote_and_signed_half_cells() {
        for width in [3.0_f32, 6.0, 3.75] {
            let (map, [cx, cy]) = Map::tile(width, width);
            for index in [-100_000, -2, -1, 0, 1, 100_000] {
                let edge = (index as f32 + 0.5) * width;
                for x in [edge.next_down(), edge, edge.next_up()] {
                    let want = (x as f64 / width as f64 + 0.5).floor();
                    let local = (x as f64 - want * width as f64) as f32;
                    for cell in [&cx, &cy] {
                        assert_eq!(Lattice::eval_at(cell, x, x), want as f32, "{x}/{width}");
                    }
                    assert_eq!(eval_map(&map, x, x), (local, local), "{x}/{width}");
                }
            }
        }
    }

    #[test]
    fn refract_matches_gradient_and_curl_is_divergence_free() {
        // Smooth 2-D trig potential: ψ(x, y) = sin(0.3 x) * cos(0.4 y) + 0.5 * cos(0.2 x + 0.5 y).
        let x = Kernel::x();
        let y = Kernel::y();
        let psi = x
            .mul(&k(0.3))
            .sin()
            .mul(&y.mul(&k(0.4)).cos())
            .add(&x.mul(&k(0.2)).add(&y.mul(&k(0.5))).cos().mul(&k(0.5)));

        // Zero strength is exact identity for both refract and curl.
        let grid = Lattice::frame(13, 9);
        let bx = grid.bake(&x);
        let by = grid.bake(&y);
        let r0 = Map::refract(&psi, 0.0);
        let c0 = Map::curl(&psi, 0.0);
        assert_eq!(grid.bake(r0.u()).buffer(), bx.buffer());
        assert_eq!(grid.bake(r0.v()).buffer(), by.buffer());
        assert_eq!(grid.bake(c0.u()).buffer(), bx.buffer());
        assert_eq!(grid.bake(c0.v()).buffer(), by.buffer());

        // Refract oracle on a quadratic heightfield h = 0.5 x² + y².
        let h = x.mul(&x).mul(&k(0.5)).add(&y.mul(&y));
        let refr = Map::refract(&h, 2.0);
        // ∇h = (x, 2y), so displace by 2 * (x, 2y) => (x + 2x, y + 4y) = (3x, 5y).
        let (u, v) = eval_map(&refr, 2.0, -3.0);
        assert!((u - 6.0).abs() < 1e-4 && (v - (-15.0)).abs() < 1e-4);

        // Curl is divergence-free: ∂(du)/∂X + ∂(dv)/∂Y == 0 everywhere.
        let curl = Map::curl(&psi, 3.5);
        let du = curl.u().sub(&x);
        let dv = curl.v().sub(&y);
        let div = du.dx().add(&dv.dy());
        for (i, &val) in grid.bake(&div).buffer().iter().enumerate() {
            assert!(
                val.abs() < 1e-4,
                "curl divergence non-zero at sample {i}: {val}"
            );
        }
    }

    #[test]
    fn polar_and_floor_and_mirror_fold_generators() {
        assert_eq!(eval_map(&Map::polar(), 0.0, 0.0), (0.0, 0.0));
        let (r, turn) = eval_map(&Map::polar(), 0.0, 4.0);
        assert!((r - 4.0).abs() < 1e-4 && (turn - 0.25).abs() < 1e-4);

        let fl = Map::floor(10.0);
        let (fu, fv) = eval_map(&fl, 6.0, 2.0);
        assert!(
            (fu - 3.0).abs() < 1e-4 && (fv - 5.0).abs() < 1e-4,
            "floor(10.0) at (6, 2): ({fu}, {fv})"
        );
        let (fu, fv) = eval_map(&fl, 6.0, -4.0);
        assert!(
            (fu - 6.0).abs() < 1e-4 && (fv - 10.0).abs() < 1e-4,
            "floor(10.0) at (6, -4): ({fu}, {fv})"
        );

        assert_eq!(eval_map(&Map::mirror_x(), 3.0, -2.0), (-3.0, -2.0));
        assert_eq!(eval_map(&Map::mirror_y(), 3.0, -2.0), (3.0, 2.0));
        assert_eq!(eval_map(&Map::fold_x(), -3.0, -2.0), (3.0, -2.0));
        assert_eq!(eval_map(&Map::fold_y(), -3.0, -2.0), (-3.0, 2.0));
    }

    #[test]
    fn apply_record_pull_and_zero_uniform_minting_for_constants() {
        let m = Map::translate(2.0, -3.0);
        let shifted = m.apply_record(&fields::polar_map());
        let r = shifted.project(fields::Point2::U);
        // At (5, 1): translated to (3, 4) -> r = 5.
        assert!((Lattice::eval_at(&r, 5.0, 1.0) - 5.0).abs() < 1e-4);

        let color = Rgba::new(Kernel::x().mul(&k(0.1)), Kernel::y().mul(&k(0.1)), 0.0, 1.0);
        let pulled = m.pull(&color);
        let packed = Lattice::eval_at(&pulled.packed_for::<crate::Rgba8>(), 7.0, 2.0);
        let [cr, cg, cb, ca] = packed.to_bits().to_le_bytes();
        // (7 - 2) * 0.1 = 0.5 -> 127, (2 - (-3)) * 0.1 = 0.5 -> 127
        assert!((i16::from(cr) - 127).abs() <= 1, "cr={cr}");
        assert!((i16::from(cg) - 127).abs() <= 1, "cg={cg}");
        assert_eq!([cb, ca], [0, 255]);

        // Constant generators must mint zero uniform slots.
        for map in [
            Map::translate(1.0, 2.0),
            Map::scale(2.0, 3.0),
            Map::rotate(0.5),
            Map::fold_radial(6.0),
            Map::polar(),
            Map::floor(10.0),
            Map::tile(4.0, 6.0).0,
        ] {
            assert!(map.u().uniforms().is_empty(), "map.u minted uniforms");
            assert!(map.v().uniforms().is_empty(), "map.v minted uniforms");
        }
    }

    #[test]
    fn fbm_noise_symbolic_derivatives_and_curl_are_exact_and_divergence_free() {
        let fbm = Map::scale(12.0, 12.0).apply(&crate::noise::fbm_noise(17.0));
        let df_dx = fbm.dx();
        let df_dy = fbm.dy();

        // Sample away from integer lattice boundaries where quintic gradient noise is C².
        let eps = 1e-3_f32;
        for (x, y) in [(3.7_f32, 5.3), (14.2, 8.6), (27.4, 19.8), (-6.3, 11.7)] {
            let num_dx = (Lattice::eval_at(&fbm, x + eps, y) - Lattice::eval_at(&fbm, x - eps, y))
                / (2.0 * eps);
            let num_dy = (Lattice::eval_at(&fbm, x, y + eps) - Lattice::eval_at(&fbm, x, y - eps))
                / (2.0 * eps);
            let sym_dx = Lattice::eval_at(&df_dx, x, y);
            let sym_dy = Lattice::eval_at(&df_dy, x, y);
            assert!(
                (sym_dx - num_dx).abs() < 2e-2,
                "fbm dx mismatch at ({x},{y}): sym={sym_dx} num={num_dx}"
            );
            assert!(
                (sym_dy - num_dy).abs() < 2e-2,
                "fbm dy mismatch at ({x},{y}): sym={sym_dy} num={num_dy}"
            );
        }

        // Curl of fBm is divergence-free: ∂(du)/∂X + ∂(dv)/∂Y == 0 via DXY - DYX.
        let curl = Map::curl(&fbm, 4.0);
        let du = curl.u().sub(&Kernel::x());
        let dv = curl.v().sub(&Kernel::y());
        let div = du.dx().add(&dv.dy());
        for (x, y) in [(3.7_f32, 5.3), (14.2, 8.6), (27.4, 19.8)] {
            let d = Lattice::eval_at(&div, x, y);
            assert!(
                d.abs() < 1e-3,
                "fbm curl divergence non-zero at ({x},{y}): {d}"
            );
        }
    }
}
