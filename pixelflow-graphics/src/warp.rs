//! Coordinate-displacement contramap monoid and screen-space color transforms.
//!
//! Every displacement kernel lives at `(0, 0)` and returns an [`Offset`] record
//! `{ du, dv }`. [`Warp`] wraps `(du, dv)` as an additive monoid (`Warp::zero`,
//! `Warp::then`) and applies the accumulated displacement to any [`Rgba`] field
//! with [`Warp::pull`].

use crate::colors::Rgba;
use pixelflow_compiler::kernel;
use pixelflow_core::{Kernel, RecordKernel};

fn k(v: f32) -> Kernel {
    Kernel::constant(v)
}

kernel! {
    const TAU: f32 = 6.2831855;

    /// A 2-D coordinate displacement `(du, dv)` returned by canonical warp kernels.
    pub struct Offset {
        pub du: f32,
        pub dv: f32,
    }

    fn wave(t: f32, cycles: f32, phase: f32) -> f32 {
        ((t * cycles + phase).fract() * TAU).sin()
    }

    /// Three-harmonic phase-wrapped oscillation in `[-1, 1]`, safe for `|t| > 2^20`.
    fn wobble(t: f32, seed: f32) -> f32 {
        0.55 * wave(t, 3.7, seed * 0.13)
            + 0.30 * wave(t, 6.1, seed * 0.37 + 0.19)
            + 0.15 * wave(t, 10.3, seed * 0.71 + 0.43)
    }

    /// Uniform trauma-squared camera shake offset using two decorrelated seeds.
    pub fn shake_offset(
        trauma: impl Fn(f32, f32) -> f32,
        age: impl Fn(f32, f32) -> f32,
        amp: f32,
    ) -> Offset {
        let tr = trauma(0.0, 0.0).clamp(0.0, 1.0);
        let t = age(0.0, 0.0);
        let mag = tr * tr * amp;
        Offset {
            du: mag * wobble(t, 1.0),
            dv: mag * wobble(t, 7.3),
        }
    }

    /// Radial zoom-punch displacement centered at `(0, 0)`: `(-X * a, -Y * a)`.
    pub fn punch_offset(amount: impl Fn(f32, f32) -> f32) -> Offset {
        let a = amount(0.0, 0.0);
        Offset {
            du: -X * a,
            dv: -Y * a,
        }
    }

    /// Compact radial shockwave ring centered at `(0, 0)` with crest at `radius`
    /// and support `|r - radius| < half_width`.
    pub fn shock_offset(
        radius: impl Fn(f32, f32) -> f32,
        gain: impl Fn(f32, f32) -> f32,
        half_width: f32,
    ) -> Offset {
        let r = X.hypot(Y);
        let u = ((r - radius(0.0, 0.0)) / half_width).clamp(-1.0, 1.0);
        let env = 1.0 - u * u;
        let disp = gain(0.0, 0.0) * env * env;
        let safe = r.max(1e-6);
        Offset {
            du: (X / safe) * disp,
            dv: (Y / safe) * disp,
        }
    }

    /// Compact vortex twist and radial pinch centered at `(0, 0)` within `radius`.
    /// Uses the versine identity `cos(a) - 1 = -2 * sin^2(a / 2)` so zero twist and
    /// zero pinch yield an exact zero displacement.
    pub fn swirl_offset(
        radius: impl Fn(f32, f32) -> f32,
        twist: impl Fn(f32, f32) -> f32,
        pinch: impl Fn(f32, f32) -> f32,
    ) -> Offset {
        let r = X.hypot(Y);
        let rad = radius(0.0, 0.0).max(1e-6);
        let t = (1.0 - r / rad).clamp(0.0, 1.0);
        let w = t * t;
        let a = twist(0.0, 0.0) * w;
        let p = pinch(0.0, 0.0) * w;
        let half = 0.5 * a;
        let sh = half.sin();
        let ch = half.cos();
        let c_minus_1 = -2.0 * sh * sh;
        let sin_a = 2.0 * sh * ch;
        let scale = 1.0 + p;
        let diag = scale * c_minus_1 + p;
        let off = scale * sin_a;
        Offset {
            du: X * diag - Y * off,
            dv: X * off + Y * diag,
        }
    }

    /// Radial vignette attenuation factor on the unit circle/ellipse at `(0, 0)`.
    /// Contramap by `.at((x - cx) / rx, (y - cy) / ry)` for arbitrary aspect ratios.
    pub fn vignette_factor(strength: impl Fn(f32, f32) -> f32) -> f32 {
        let m = X * X + Y * Y;
        1.0 - strength(0.0, 0.0) * (m * 0.8 - 0.2).clamp(0.0, 1.0)
    }
}

/// Additive 2-D coordinate displacement field `(du, dv)` applied by contramap.
#[derive(Clone)]
pub struct Warp {
    du: Kernel,
    dv: Kernel,
}

impl Warp {
    /// Construct a warp from explicit horizontal and vertical displacement fields.
    #[must_use]
    pub fn new(du: Kernel, dv: Kernel) -> Self {
        Self { du, dv }
    }

    /// Identity displacement `(0, 0)`.
    #[must_use]
    pub fn zero() -> Self {
        Self {
            du: k(0.0),
            dv: k(0.0),
        }
    }

    /// Construct a warp from a compiled [`Offset`] record kernel.
    #[must_use]
    pub fn from_offset(offset: RecordKernel<Offset>) -> Self {
        Self {
            du: offset.project(Offset::DU),
            dv: offset.project(Offset::DV),
        }
    }

    /// Horizontal displacement field.
    #[must_use]
    pub fn du(&self) -> &Kernel {
        &self.du
    }

    /// Vertical displacement field.
    #[must_use]
    pub fn dv(&self) -> &Kernel {
        &self.dv
    }

    /// Superpose two displacements (`self + other`).
    #[must_use]
    pub fn then(self, other: Self) -> Self {
        Self {
            du: self.du.add(&other.du),
            dv: self.dv.add(&other.dv),
        }
    }

    /// Uniform trauma-squared screen shake with peak displacement `amp`.
    ///
    /// # Panics
    /// Panics if `amp` is not finite.
    #[must_use]
    pub fn shake(trauma: &Kernel, age: &Kernel, amp: f32) -> Self {
        assert!(amp.is_finite(), "invalid shake amplitude {amp}");
        Self::from_offset(shake_offset(trauma.clone(), age.clone(), amp))
    }

    /// Radial zoom-punch centered at `[cx, cy]` in `[x, y]` space.
    #[must_use]
    pub fn punch([x, y]: [&Kernel; 2], [cx, cy]: [&Kernel; 2], amount: &Kernel) -> Self {
        Self::from_offset(punch_offset(amount.clone()).at([x.sub(cx), y.sub(cy)]))
    }

    /// Compact radial shockwave ring centered at `[cx, cy]` in `[x, y]` space.
    ///
    /// # Panics
    /// Panics if `half_width` is not finite and positive.
    #[must_use]
    pub fn shockwave(
        [x, y]: [&Kernel; 2],
        [cx, cy]: [&Kernel; 2],
        radius: &Kernel,
        gain: &Kernel,
        half_width: f32,
    ) -> Self {
        assert!(
            half_width.is_finite() && half_width > 0.0,
            "invalid shockwave half_width {half_width}"
        );
        Self::from_offset(
            shock_offset(radius.clone(), gain.clone(), half_width).at([x.sub(cx), y.sub(cy)]),
        )
    }

    /// Compact vortex twist and radial pinch centered at `[cx, cy]` in `[x, y]` space.
    #[must_use]
    pub fn swirl(
        [x, y]: [&Kernel; 2],
        [cx, cy]: [&Kernel; 2],
        radius: &Kernel,
        twist: &Kernel,
        pinch: &Kernel,
    ) -> Self {
        Self::from_offset(
            swirl_offset(radius.clone(), twist.clone(), pinch.clone()).at([x.sub(cx), y.sub(cy)]),
        )
    }

    /// Pull a screen-space `Rgba` field through this displacement scaled by `scale`
    /// screen pixels per displacement unit.
    ///
    /// # Panics
    /// Panics if `scale` is not finite.
    #[must_use]
    pub fn pull(&self, world: &Rgba, scale: f32) -> Rgba {
        assert!(scale.is_finite(), "invalid warp scale {scale}");
        let u = Kernel::x().add(&self.du.mul(&k(scale)));
        let v = Kernel::y().add(&self.dv.mul(&k(scale)));
        world.at(u, v)
    }
}

/// Rec. 709 relative luminance `0.2126 R + 0.7152 G + 0.0722 B`.
///
/// Composes directly on channel `Kernel`s so painted `Texture` tables work.
#[must_use]
pub fn luma(r: &Kernel, g: &Kernel, b: &Kernel) -> Kernel {
    r.mul(&k(0.2126))
        .add(&g.mul(&k(0.7152)))
        .add(&b.mul(&k(0.0722)))
}

/// Elliptical vignette factor in `[1 - strength, 1]` centered at `[cx, cy]`
/// with half-axes `[rx, ry]`.
///
/// # Panics
/// Panics if `cx`/`cy` are non-finite or `rx`/`ry` are not finite and positive.
#[must_use]
pub fn vignette(
    [x, y]: [&Kernel; 2],
    [cx, cy]: [f32; 2],
    [rx, ry]: [f32; 2],
    strength: &Kernel,
) -> Kernel {
    assert!(
        cx.is_finite()
            && cy.is_finite()
            && rx.is_finite()
            && rx > 0.0
            && ry.is_finite()
            && ry > 0.0,
        "invalid vignette ellipse ({cx}, {cy}), ({rx}, {ry})"
    );
    let u = x.sub(&k(cx)).mul(&k(1.0 / rx));
    let v = y.sub(&k(cy)).mul(&k(1.0 / ry));
    vignette_factor(strength.clone()).at([u, v])
}

fn channel(color: &Rgba, index: usize) -> Kernel {
    color.fold(&|c| c[index].clone(), &|mask, yes: Kernel, no| {
        mask.select(&yes, &no)
    })
}

/// Radial RGB chromatic dispersion around an optical center.
pub struct Chromatic {
    /// The optical center, which stays in registration.
    pub center: [Kernel; 2],
    /// How far the channels separate. Zero is the identity.
    pub amount: Kernel,
    /// Distance from the center at which `amount` is the whole shift.
    pub half_w: f32,
    /// Pixels per unit of shift.
    pub scale: f32,
}

impl Chromatic {
    /// Disperse `world`, sampled at `[x, y]`.
    ///
    /// Shifts red outward and blue inward by `(x - cx, y - cy) / half_w * amount * scale`
    /// while leaving green and alpha anchored. Skips shifted samples completely when
    /// `amount == 0`.
    ///
    /// # Panics
    /// Panics if `half_w` is not finite and positive or `scale` is not finite.
    #[must_use]
    pub fn disperse(&self, [x, y]: [&Kernel; 2], world: &Rgba) -> Rgba {
        let Self {
            center: [cx, cy],
            amount,
            half_w,
            scale,
        } = self;
        let (half_w, scale) = (*half_w, *scale);
        assert!(
            half_w.is_finite() && half_w > 0.0,
            "invalid chromatic half_w {half_w}"
        );
        assert!(scale.is_finite(), "invalid chromatic scale {scale}");
        let red_warp = Warp::punch([x, y], [cx, cy], &amount.mul(&k(-1.0 / half_w)));
        let blue_warp = Warp::punch([x, y], [cx, cy], &amount.mul(&k(1.0 / half_w)));
        let r = channel(&red_warp.pull(world, scale), 0);
        let g = channel(world, 1);
        let b = channel(&blue_warp.pull(world, scale), 2);
        let a = channel(world, 3);
        let active = amount.abs().gt(&k(0.0));
        Rgba::new(r, g, b, a).select(&active, world)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Rgba8;
    use pixelflow_core::Lattice;

    fn eval_warp(w: &Warp, x: f32, y: f32) -> (f32, f32) {
        (
            Lattice::eval_at(w.du(), x, y),
            Lattice::eval_at(w.dv(), x, y),
        )
    }

    #[test]
    fn every_warp_and_chromatic_is_identity_at_zero() {
        let [x, y] = [Kernel::x(), Kernel::y()];
        let [cx, cy] = [k(10.0), k(7.0)];
        let zero = k(0.0);

        let warps = [
            ("zero", Warp::zero()),
            ("shake", Warp::shake(&zero, &k(12.5), 14.0)),
            ("punch", Warp::punch([&x, &y], [&cx, &cy], &zero)),
            (
                "shockwave",
                Warp::shockwave([&x, &y], [&cx, &cy], &k(8.0), &zero, 3.0),
            ),
            (
                "swirl",
                Warp::swirl([&x, &y], [&cx, &cy], &k(12.0), &zero, &zero),
            ),
        ];

        for (name, w) in &warps {
            for (px, py) in [(0.0, 0.0), (10.0, 7.0), (15.5, 3.25), (-4.0, 19.0)] {
                let (du, dv) = eval_warp(w, px, py);
                assert_eq!(
                    (du, dv),
                    (0.0, 0.0),
                    "{name} was not exact zero at ({px}, {py})"
                );
            }
        }

        let world = Rgba::new(
            x.mul(&k(0.05)).clamp(&k(0.0), &k(1.0)),
            y.mul(&k(0.08)).clamp(&k(0.0), &k(1.0)),
            k(0.4),
            k(1.0),
        );
        let grid = Lattice::frame(13, 9);
        let base = grid.bake(&world.packed_for::<Rgba8>());
        let pulled = grid.bake(&Warp::zero().pull(&world, 2.0).packed_for::<Rgba8>());
        let chrom = grid.bake(
            &Chromatic {
                center: [cx.clone(), cy.clone()],
                amount: zero.clone(),
                half_w: 10.0,
                scale: 1.0,
            }
            .disperse([&x, &y], &world)
            .packed_for::<Rgba8>(),
        );
        assert_eq!(base.as_ref().unwrap(), pulled.as_ref().unwrap());
        assert_eq!(base.unwrap(), chrom.unwrap());
    }

    #[test]
    fn punch_shockwave_and_swirl_match_closed_form_oracles() {
        let [x, y] = [Kernel::x(), Kernel::y()];
        let [cx, cy] = [k(3.0), k(4.0)];

        // Punch oracle: du = -(x - cx) * a, dv = -(y - cy) * a.
        let p = Warp::punch([&x, &y], [&cx, &cy], &k(0.25));
        for (px, py) in [(3.0, 4.0), (11.0, 4.0), (-5.0, 12.0)] {
            let (du, dv) = eval_warp(&p, px, py);
            assert!((du - (-(px - 3.0) * 0.25)).abs() < 1e-4);
            assert!((dv - (-(py - 4.0) * 0.25)).abs() < 1e-4);
        }

        // Shockwave oracle: crest at r = 10, half_width = 4, gain = 6.
        let s = Warp::shockwave([&x, &y], [&cx, &cy], &k(10.0), &k(6.0), 4.0);
        // At (13, 4): dx = 10, dy = 0 -> on crest (u = 0, disp = 6).
        let (du, dv) = eval_warp(&s, 13.0, 4.0);
        assert!((du - 6.0).abs() < 2e-3 && dv.abs() < 2e-3);
        // At (15, 4): dx = 12 -> u = 0.5, env = 0.75, disp = 6 * 9/16 = 3.375.
        let (du, dv) = eval_warp(&s, 15.0, 4.0);
        assert!((du - 3.375).abs() < 2e-3 && dv.abs() < 2e-3);
        // Outside support (r = 15 >= 14): exact zero.
        assert_eq!(eval_warp(&s, 18.0, 4.0), (0.0, 0.0));
        // At center (r = 0): finite zero.
        assert_eq!(eval_warp(&s, 3.0, 4.0), (0.0, 0.0));

        // Pure-twist swirl preserves exact radius from center and vanishes outside radius.
        let sw = Warp::swirl([&x, &y], [&cx, &cy], &k(20.0), &k(2.0), &k(0.0));
        for (dx, dy) in [(5.0_f32, 0.0), (3.0, 4.0), (-6.0, 8.0), (10.0, -5.0)] {
            let r = dx.hypot(dy);
            let w = (1.0 - r / 20.0).clamp(0.0, 1.0).powi(2);
            let a = 2.0 * w;
            let (du, dv) = eval_warp(&sw, 3.0 + dx, 4.0 + dy);
            let rx = dx + du;
            let ry = dy + dv;
            assert!(
                (rx.hypot(ry) - r).abs() < 1e-3,
                "pure twist changed radius: {} vs {}",
                rx.hypot(ry),
                r
            );
            let want_x = dx * a.cos() - dy * a.sin();
            let want_y = dx * a.sin() + dy * a.cos();
            assert!((rx - want_x).abs() < 1e-3 && (ry - want_y).abs() < 1e-3);
        }
        assert_eq!(eval_warp(&sw, 25.0, 4.0), (0.0, 0.0));
    }

    #[test]
    fn superposition_adds_displacements_and_long_clock_shake_stays_finite() {
        let [x, y] = [Kernel::x(), Kernel::y()];
        let a = Warp::new(k(2.5), k(-1.25));
        let b = Warp::punch([&x, &y], [&k(0.0), &k(0.0)], &k(0.5));
        let combined = a.then(b);
        let (du, dv) = eval_warp(&combined, 4.0, 6.0);
        assert!((du - 0.5).abs() < 1e-4 && (dv - (-4.25)).abs() < 1e-4);

        // Long-running clocks far beyond 2^20 stay finite and within [-amp, amp].
        let amp = 12.0;
        for age in [0.0_f32, 1_500_000.0, 10_000_000.0, 100_000_000.0] {
            let sh = Warp::shake(&k(1.0), &k(age), amp);
            let (du, dv) = eval_warp(&sh, 0.0, 0.0);
            assert!(
                du.is_finite()
                    && dv.is_finite()
                    && du.abs() <= amp + 1e-3
                    && dv.abs() <= amp + 1e-3,
                "shake at age={age} gave ({du}, {dv})"
            );
        }
    }

    #[test]
    fn luma_vignette_and_chromatic_shift_channels_predictably() {
        let lum = luma(&k(0.5), &k(0.5), &k(0.5));
        assert!((Lattice::eval_at(&lum, 0.0, 0.0) - 0.5).abs() < 1e-5);
        let red_lum = luma(&k(1.0), &k(0.0), &k(0.0));
        assert!((Lattice::eval_at(&red_lum, 0.0, 0.0) - 0.2126).abs() < 1e-5);

        let [x, y] = [Kernel::x(), Kernel::y()];
        let vig = vignette([&x, &y], [10.0, 5.0], [10.0, 5.0], &k(0.5));
        assert!((Lattice::eval_at(&vig, 10.0, 5.0) - 1.0).abs() < 1e-5);
        assert!((Lattice::eval_at(&vig, 20.0, 10.0) - 0.5).abs() < 1e-5);

        // Linear ramp in X: red pulls from X + ox, green stays at X, blue pulls from X - ox.
        let ramp = x.mul(&k(0.05));
        let world = Rgba::new(ramp.clone(), ramp.clone(), ramp, k(1.0));
        let disp = Chromatic {
            center: [k(5.0), k(0.0)],
            amount: k(2.0),
            half_w: 5.0,
            scale: 1.0,
        }
        .disperse([&x, &y], &world);
        // At x = 10: ox = (10 - 5) / 5 * 2 = 2 -> R samples x=12 (0.6), G x=10 (0.5), B x=8 (0.4).
        let packed = Lattice::frame(1, 1)
            .bake(
                &disp
                    .packed_for::<Rgba8>()
                    .at([Kernel::from(10.0), Kernel::from(0.0)]),
            )
            .unwrap()[0];
        let [r, g, b, a] = packed.to_le_bytes();
        assert!((i16::from(r) - 153).abs() <= 1, "r={r}");
        assert!((i16::from(g) - 127).abs() <= 1, "g={g}");
        assert!((i16::from(b) - 102).abs() <= 1, "b={b}");
        assert_eq!(a, 255);
    }
}
