//! Periodic, sine-free procedural noise fields centered at `(0, 0)`.
//!
//! Each axis wraps modulo [`PERIOD`] by keeping eight address bits. The
//! resulting cells feed Dave Hoskins's sine-free `hash13` and are interpolated
//! with Perlin's quintic fade `6t^5 - 15t^4 + 10t^3`. Scale, shift, or tile
//! any field by contramap (`.at(...)`).

use pixelflow_compiler::kernel;

kernel! {
    /// Integer lattice period shared by all noise fields.
    pub const PERIOD: f32 = 256.0;

    const TAU: f32 = 6.2831855;
    const SQRT_2: f32 = 1.4142135;
    const OCTAVES: usize = 5;
    const COARSE_OCTAVES: usize = 3;
    // Normalization for geometric amplitudes 2^-k: 1 / (2 - 2^(1 - N)).
    const FBM_NORM: f32 = 16.0 / 31.0;
    const COARSE_NORM: f32 = 4.0 / 7.0;

    struct Point2 {
        x: f32,
        y: f32,
    }

    // Signed word range ends here. The same scale encodes a unit phase
    // with 31 fractional bits and a clear sign bit.
    const SIGNED_LIMIT: f32 = 2_147_483_648.0;

    // A finite binary32 coordinate of magnitude >= 2^31 is already a multiple
    // of 256. Project it to zero before signed conversion on every target.
    fn cell(whole: f32) -> u32 {
        let small = if whole.abs() < SIGNED_LIMIT { whole } else { 0.0 };
        small.trunc_to_int() & 255
    }

    fn next_cell(i: u32) -> u32 {
        i.wrapping_add(1) & 255
    }

    fn wrap(n: f32) -> f32 {
        cell(n.floor()).int_to_float() + n.fract()
    }

    // The low 31 bits are the fractional part of the fixed-point product.
    // round(2^31 * 1031/10000) introduces at most 255 / 2^32 phase error
    // on the 256 cells. Only the final conversion rounds to a real lane.
    fn phase(i: u32) -> f32 {
        let low = i.wrapping_mul(221_405_564) & 0x7fffffff;
        low.int_to_float() * (1.0 / SIGNED_LIMIT)
    }

    fn lerp(a: f32, b: f32, t: f32) -> f32 {
        a + (b - a) * t
    }

    fn bilerp(c00: f32, c10: f32, c01: f32, c11: f32, u: f32, v: f32) -> f32 {
        lerp(lerp(c00, c10, u), lerp(c01, c11, u), v)
    }

    fn fade(t: f32) -> f32 {
        t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
    }

    fn hash(ix: u32, iy: u32, seed: f32) -> f32 {
        let px = phase(ix);
        let py = phase(iy);
        let pz = (seed * 0.1031).fract();
        let d = (px * (pz + 33.33) + py * (py + 33.33) + pz * (px + 33.33)).fract();
        let qx = px + d;
        let qy = py + d;
        let qz = pz + d;
        ((qx + qy) * qz).fract()
    }

    fn vnoise(x: f32, y: f32, seed: f32) -> f32 {
        let ix = x.floor();
        let iy = y.floor();
        let cx = cell(ix);
        let cy = cell(iy);
        let u = fade(x - ix);
        let v = fade(y - iy);
        bilerp(
            hash(cx, cy, seed),
            hash(next_cell(cx), cy, seed),
            hash(cx, next_cell(cy), seed),
            hash(next_cell(cx), next_cell(cy), seed),
            u,
            v,
        )
    }

    fn grad(ix: u32, iy: u32, dx: f32, dy: f32, seed: f32) -> f32 {
        let angle = hash(ix, iy, seed) * TAU;
        dx * angle.cos() + dy * angle.sin()
    }

    fn gnoise(x: f32, y: f32, seed: f32) -> f32 {
        let ix = x.floor();
        let iy = y.floor();
        let cx = cell(ix);
        let cy = cell(iy);
        let fx = x - ix;
        let fy = y - iy;
        let u = fade(fx);
        let v = fade(fy);
        bilerp(
            grad(cx, cy, fx, fy, seed),
            grad(next_cell(cx), cy, fx - 1.0, fy, seed),
            grad(cx, next_cell(cy), fx, fy - 1.0, seed),
            grad(next_cell(cx), next_cell(cy), fx - 1.0, fy - 1.0, seed),
            u,
            v,
        ) * SQRT_2
    }

    fn octave(x: f32, y: f32, seed: f32, k: f32) -> f32 {
        let freq = k.exp2();
        let amp = (-k).exp2();
        gnoise(x * freq + k * 17.3, y * freq - k * 11.7, seed + k * 19.19) * amp
    }

    fn fbm(x: f32, y: f32, seed: f32) -> f32 {
        let wx = wrap(x);
        let wy = wrap(y);
        (0..OCTAVES)
            .map(|i| octave(wx, wy, seed, i as f32))
            .sum::<f32>()
            * FBM_NORM
    }

    fn fbm_coarse(x: f32, y: f32, seed: f32) -> f32 {
        let wx = wrap(x);
        let wy = wrap(y);
        (0..COARSE_OCTAVES)
            .map(|i| octave(wx, wy, seed, i as f32))
            .sum::<f32>()
            * COARSE_NORM
    }

    fn warp_coords(x: f32, y: f32, curl: f32, morph: f32, seed: f32) -> Point2 {
        let bx = wrap(x);
        let by = wrap(y);
        let wx = fbm_coarse(bx + morph + 5.2, by - morph * 0.7 + 1.3, seed + 31.7);
        let wy = fbm_coarse(bx - morph * 0.6 + 8.3, by + morph + 2.8, seed + 67.3);
        Point2 {
            x: bx + curl * wx,
            y: by + curl * wy,
        }
    }

    fn warped(x: f32, y: f32, curl: f32, morph: f32, seed: f32) -> f32 {
        let p = warp_coords(x, y, curl, morph, seed);
        fbm(p.x, p.y, seed)
    }

    /// Periodic cell hash in `[0, 1)` constant on each unit square `[ix, ix+1) x [iy, iy+1)`.
    pub fn cell_hash(seed: f32) -> f32 {
        hash(cell(X.floor()), cell(Y.floor()), seed)
    }

    /// Smooth periodic value noise in `[0, 1]`.
    pub fn value_noise(seed: f32) -> f32 {
        vnoise(X, Y, seed)
    }

    /// Smooth periodic gradient noise in `[-1, 1]`.
    pub fn gradient_noise(seed: f32) -> f32 {
        gnoise(X, Y, seed)
    }

    /// Five-octave periodic fractional Brownian motion in `[-1, 1]`.
    pub fn fbm_noise(seed: f32) -> f32 {
        fbm(X, Y, seed)
    }

    /// Domain-warped five-octave periodic fBm in `[-1, 1]`.
    /// `curl` sets displacement amplitude; `morph` smoothly evolves the warp field.
    pub fn warped_noise(curl: f32, morph: f32, seed: f32) -> f32 {
        warped(X, Y, curl, morph, seed)
    }

    /// Two-octave value noise in `[0, 1]` composed by contramap, suited to soft masks.
    pub fn value_fbm2(seed: f32) -> f32 {
        0.62 * value_noise(seed)
            + 0.38 * value_noise(seed + 1.0).at(X * 2.3 + 17.0, Y * 2.3 - 5.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pixelflow_core::{Kernel, Lattice};

    fn fract64(v: f64) -> f64 {
        v - v.floor()
    }

    fn wrap64(n: f64) -> f64 {
        let p = f64::from(PERIOD);
        n - (n / p).floor() * p
    }

    fn fade64(t: f64) -> f64 {
        t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
    }

    fn lerp64(a: f64, b: f64, t: f64) -> f64 {
        a + (b - a) * t
    }

    fn hash64(ix: f64, iy: f64, seed: f64) -> f64 {
        let px = fract64(wrap64(ix) * 0.1031);
        let py = fract64(wrap64(iy) * 0.1031);
        let pz = fract64(seed * 0.1031);
        let d = fract64(px * (pz + 33.33) + py * (py + 33.33) + pz * (px + 33.33));
        let qx = px + d;
        let qy = py + d;
        let qz = pz + d;
        fract64((qx + qy) * qz)
    }

    fn grad64(ix: f64, iy: f64, dx: f64, dy: f64, seed: f64) -> f64 {
        let angle = hash64(ix, iy, seed) * std::f64::consts::TAU;
        dx * angle.cos() + dy * angle.sin()
    }

    fn gnoise64(x: f64, y: f64, seed: f64) -> f64 {
        let ix = x.floor();
        let iy = y.floor();
        let fx = x - ix;
        let fy = y - iy;
        let u = fade64(fx);
        let v = fade64(fy);
        let a = lerp64(
            grad64(ix, iy, fx, fy, seed),
            grad64(ix + 1.0, iy, fx - 1.0, fy, seed),
            u,
        );
        let b = lerp64(
            grad64(ix, iy + 1.0, fx, fy - 1.0, seed),
            grad64(ix + 1.0, iy + 1.0, fx - 1.0, fy - 1.0, seed),
            u,
        );
        lerp64(a, b, v) * std::f64::consts::SQRT_2
    }

    fn fbm64(x: f64, y: f64, seed: f64) -> f64 {
        let mut sum = 0.0;
        for i in 0..5 {
            let k = f64::from(i);
            let freq = k.exp2();
            let amp = (-k).exp2();
            sum += gnoise64(x * freq + k * 17.3, y * freq - k * 11.7, seed + k * 19.19) * amp;
        }
        sum * (16.0 / 31.0)
    }

    #[test]
    fn cell_hash_gradient_and_fbm_match_f64_oracles() {
        let seed = 3.75_f32;
        let ch = cell_hash(seed);
        let gn = gradient_noise(seed);
        let fb = fbm_noise(seed);

        for (x, y) in [
            (0.25_f32, 0.75_f32),
            (3.4, -2.6),
            (-11.2, 7.8),
            (41.625, 19.125),
            (255.7, 255.3),
        ] {
            let got_h = Lattice::eval_at(&ch, x, y);
            let want_h = hash64(f64::from(x.floor()), f64::from(y.floor()), f64::from(seed)) as f32;
            assert!(
                (got_h - want_h).abs() < 1e-3,
                "cell_hash({x}, {y}) = {got_h}, want {want_h}"
            );

            let got_g = Lattice::eval_at(&gn, x, y);
            let want_g = gnoise64(f64::from(x), f64::from(y), f64::from(seed)) as f32;
            assert!(
                (got_g - want_g).abs() < 1e-3,
                "gradient_noise({x}, {y}) = {got_g}, want {want_g}"
            );

            let got_f = Lattice::eval_at(&fb, x, y);
            let want_f = fbm64(f64::from(x), f64::from(y), f64::from(seed)) as f32;
            assert!(
                (got_f - want_f).abs() < 2e-3,
                "fbm_noise({x}, {y}) = {got_f}, want {want_f}"
            );
        }
    }

    #[test]
    fn exact_lattice_pinning_and_periodicity() {
        let seed = 5.25_f32;
        let ch = cell_hash(seed);
        let vn = value_noise(seed);
        let gn = gradient_noise(seed);
        let fb = fbm_noise(seed);
        let wn = warped_noise(1.5, 0.4, seed);

        // Lattice pinning: value_noise equals cell_hash and gradient_noise is 0 at integers.
        for (ix, iy) in [(0.0, 0.0), (7.0, 13.0), (-5.0, 19.0), (255.0, -1.0)] {
            let h = Lattice::eval_at(&ch, ix, iy);
            let v = Lattice::eval_at(&vn, ix, iy);
            let g = Lattice::eval_at(&gn, ix, iy);
            assert!(
                (v - h).abs() < 1e-4,
                "value_noise({ix}, {iy}) = {v}, cell_hash = {h}"
            );
            assert!(g.abs() < 1e-6, "gradient_noise({ix}, {iy}) = {g}, want 0");
        }

        // Exact PERIOD periodicity across every periodic entry (dyadic coordinates
        // avoid f32 input rounding when adding PERIOD = 256.0).
        for (x, y) in [(1.375, 2.75), (-14.25, 9.625), (120.5, -33.75)] {
            for (name, field) in [
                ("cell_hash", &ch),
                ("value_noise", &vn),
                ("gradient_noise", &gn),
                ("fbm_noise", &fb),
                ("warped_noise", &wn),
            ] {
                let base = Lattice::eval_at(field, x, y);
                let sx = Lattice::eval_at(field, x + PERIOD, y);
                let sy = Lattice::eval_at(field, x, y + PERIOD);
                let sxy = Lattice::eval_at(field, x - PERIOD, y + PERIOD);
                assert!(
                    (base - sx).abs() < 1e-5
                        && (base - sy).abs() < 1e-5
                        && (base - sxy).abs() < 1e-5,
                    "{name} broke PERIOD periodicity at ({x}, {y}): base={base}, sx={sx}, sy={sy}, sxy={sxy}"
                );
            }
        }

        // Zero curl reduces warped_noise to fbm_noise.
        let unwarped = warped_noise(0.0, 2.5, seed);
        for (x, y) in [(0.3, 0.7), (5.2, -3.8), (-9.4, 11.1)] {
            let a = Lattice::eval_at(&unwarped, x, y);
            let b = Lattice::eval_at(&fb, x, y);
            assert!(
                (a - b).abs() < 1e-4,
                "warped_noise(0)={a} != fbm_noise={b} at ({x}, {y})"
            );
        }
    }

    #[test]
    fn non_power_of_two_extent_finiteness_range_and_smoothness() {
        let grid = Lattice::frame(19, 11);
        let scale = Kernel::constant(0.125);
        let sx = Kernel::x().mul(&scale);
        let sy = Kernel::y().mul(&scale);

        let ch = grid.bake(&cell_hash(1.5));
        for &v in ch.buffer() {
            assert!(v.is_finite() && (0.0..1.0).contains(&v), "cell_hash={v}");
        }

        for (name, field, lo, hi, max_step) in [
            (
                "value_noise",
                value_noise(2.0).at([&sx, &sy]),
                0.0,
                1.0,
                0.35,
            ),
            ("value_fbm2", value_fbm2(2.0).at([&sx, &sy]), 0.0, 1.0, 0.50),
            (
                "gradient_noise",
                gradient_noise(2.0).at([&sx, &sy]),
                -1.0,
                1.0,
                0.55,
            ),
            ("fbm_noise", fbm_noise(2.0).at([&sx, &sy]), -1.0, 1.0, 0.90),
            (
                "warped_noise",
                warped_noise(1.25, 0.6, 2.0).at([&sx, &sy]),
                -1.0,
                1.0,
                1.25,
            ),
        ] {
            let table = grid.bake(&field);
            let buf = table.buffer();
            for &v in buf {
                assert!(
                    v.is_finite() && (lo..=hi).contains(&v),
                    "{name} out of [{lo}, {hi}]: {v}"
                );
            }
            // Adjacent step smoothness check at step size 0.125.
            for row in 0..11 {
                for col in 0..18 {
                    let a = buf[row * 19 + col];
                    let b = buf[row * 19 + col + 1];
                    assert!(
                        (a - b).abs() <= max_step,
                        "{name} jumped by {} at ({col}, {row})",
                        (a - b).abs()
                    );
                }
            }
        }
    }
}
