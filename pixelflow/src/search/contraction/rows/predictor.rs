//! Offline fit of log latency relative to the amount of leaf work.
//! Only A determines which rows are visited. B is read as whole words.
use super::{Frontier, Plan};
use crate::ir::contraction::PackedRows;
use core::time::Duration;

/// Host-specific regression coefficients. No calibration data or matrix
/// contents are read at selection time.
pub struct LatencyModel(pub [f64; 32]);

impl Plan {
    /// Baseline time scale and regression features shared by training and
    /// inference. Density is the expected fraction of set bits in A.
    #[must_use]
    pub fn predictors(self, density: f64) -> (f64, [f64; 32]) {
        let [m, k, n] = self.product().dimensions();
        let d = self.depth();
        let w = (n / 32) >> d;
        let panel = self.panel();
        let bytes = (w * panel * 4) as f64;
        // Of the seven left operands, two are single quadrants and five
        // are XORs. A sum of t independent bits has odd parity with
        // probability (1-(1-2p)^t)/2. Propagate the mixture, not its mean.
        let p = density.clamp(0., 1.);
        let mut q = p;
        let mut live = 0.;
        for count in match d {
            0 => &[1.][..],
            1 => &[2., 5.],
            2 => &[4., 20., 25.],
            _ => &[8., 60., 150., 125.],
        } {
            live += count * q;
            q = 2. * q * (1. - q);
        }
        let leaves = [1., 7., 49., 343.][d];
        let density = live / leaves;
        let words = w as f64;
        let [scan, traffic, updates, sums, ..] = self.work().features;
        let base = traffic * density + scan * (density * 12. + 0.6) + updates * 2. + sums * 4.;
        let width = words.log2() - 5.;
        let tail = w % 64;
        let generic = f64::from(tail != 0 && !matches!(w, 4 | 8 | 16 | 32));
        let pressure = (bytes / 65536.).log2();
        let short = 64. / panel as f64;
        let depth = d as f64;
        let large = f64::from(bytes > 131072.);
        let chunks = w.div_ceil(64) as f64;
        let sparse = 1. / (1. + density * 32.);
        let x = [
            1.,
            density,
            sparse,
            width,
            width * width,
            depth,
            depth * depth,
            generic,
            generic * tail as f64 / words,
            generic * width,
            generic * short,
            chunks - 1.,
            short,
            short * short,
            short * sparse,
            f64::from(bytes > 65536.),
            large,
            pressure.max(0.),
            large * density,
            large * generic,
            large * depth,
            large * width,
            f64::from(w == 64),
            f64::from(w == 32),
            f64::from(w == 16),
            f64::from(w <= 8),
            (m as f64 / 512.).log2(),
            (k as f64 / 1024.).log2(),
            sums / base,
            updates / base,
            depth * density,
            generic * sparse,
        ];
        (base, x)
    }
}
impl LatencyModel {
    /// Estimate a warm CPU execution without touching either input.
    #[must_use]
    pub fn latency(&self, plan: Plan, density: f64) -> Duration {
        let (base, x) = plan.predictors(density);
        let log = x.into_iter().zip(self.0).map(|(x, w)| x * w).sum::<f64>();
        Duration::from_nanos((base * log.exp()).round() as u64)
    }
    /// Predicted latency vs exact temporary bytes. Reject invalid density
    /// metadata. The frontier can be repriced without further inference.
    #[must_use]
    pub fn predict(&self, product: PackedRows, density: f64) -> Option<Frontier> {
        (0.0..=1.0)
            .contains(&density)
            .then(|| Frontier::measure(product, usize::MAX, |p| self.latency(p, density)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::arena::{BufferDecl, BufferIdentity};
    use crate::search::contraction::rows::candidates;

    #[test]
    fn prediction_is_metadata_only_and_obeys_caps() {
        let decl = |[height, width]: [u32; 2]| BufferDecl {
            id: BufferIdentity::mint(),
            width,
            height,
        };
        let product = PackedRows::new(decl([1024, 128]), decl([4096, 128])).unwrap();
        let model = LatencyModel([0.; 32]);
        for invalid in [-1., 1.01, f64::NAN] {
            assert!(model.predict(product, invalid).is_none());
        }
        for density in [0., 0.05, 0.5, 0.98, 1.] {
            let f = model.predict(product, density).unwrap();
            assert!(f.points().windows(2).all(|p|p[0].scratch_bytes<p[1].scratch_bytes&&p[0].latency>p[1].latency));
            for cap in [0, 131072, 1048576, usize::MAX] {
                let winner = f.pick(cap, Duration::ZERO);
                assert!(winner.scratch_bytes <= cap);
                assert_eq!(
                    winner.latency,
                    candidates(product)
                        .filter(|p| p.work().scratch_words * 4 <= cap)
                        .map(|p| model.latency(p, density))
                        .min()
                        .unwrap()
                );
            }
        }
    }
}
