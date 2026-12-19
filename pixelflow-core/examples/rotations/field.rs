use pixelflow_core::{Kernel as K, lattice::quotient::action::Action};

pub(super) struct Rotation(pub(super) u32);
impl Action for Rotation {
    fn components(&self) -> u32 {
        2
    }
    fn period(&self) -> u32 {
        self.0
    }
    fn apply(&self, t: &K, c: &K, v: &dyn Fn(&K) -> K) -> K {
        let angle = t.mul(&K::constant(-std::f32::consts::TAU / self.0 as f32));
        let (co, si) = (angle.cos(), angle.sin());
        let a = v(&K::constant(0.));
        let b = v(&K::constant(1.));
        c.lt(&K::constant(0.5))
            .select(a.mul(&co).sub(&b.mul(&si)), a.mul(&si).add(&b.mul(&co)))
    }
}

pub(super) fn input(n: usize, seed: usize) -> Vec<f32> {
    (0..2 * n)
        .map(|i| ((i * i + 11 * i + seed * 7) % 31) as f32 / 16. - 1.)
        .collect()
}

pub(super) fn check_rotation(values: &[f32], result: &[f32], m: u32, sign: f64) {
    let n = values.len() / 2;
    assert_eq!(result.len(), 2 * n);
    for j in 0..n {
        let mut real = 0.;
        let mut imag = 0.;
        for i in 0..n {
            let theta = sign * std::f64::consts::TAU * ((i * j) % m as usize) as f64 / f64::from(m);
            let (si, co) = theta.sin_cos();
            let (a, b) = (f64::from(values[i]), f64::from(values[i + n]));
            real += a * co - b * si;
            imag += a * si + b * co;
        }
        for (x, r) in [(j, real), (n + j, imag)] {
            let actual = f64::from(result[x]);
            assert!(
                (actual - r).abs() <= 2e-6 * n as f64,
                "n={n}, m={m}, component {x}: {actual} vs {r}"
            );
        }
    }
}
