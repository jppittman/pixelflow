//! Candidate set for packed GF(2). Only the shared dimension is panelled.
//! A split halves all axes. Both child matrices must still have whole words.
use pixelflow_ir::contraction::PackedRows;

/// A legal factorization and traversal for a specific pair of operands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan {
    product: PackedRows,
    depth: usize,
    panel: usize,
}

/// Relative work and temporary storage, independent of prices.
#[derive(Debug, Clone, Copy)]
pub struct Work {
    /// Peak number of temporary words with depth-first reuse.
    pub scratch_words: usize,
    /// Fixed feature order used by the calibration harness.
    pub features: [f64; 7],
}

/// Enumerate the flat product first for deterministic ties. Filter out
/// panels covering the whole reduction and splits leaving tiny leaves.
pub fn candidates(product: PackedRows) -> impl Iterator<Item = Plan> {
    let [m, k, n] = product.dimensions();
    (0..=3)
        .filter(move |&d| {
            let s = 1 << d;
            d == 0
                || (m % s == 0
                    && k % (32 * s) == 0
                    && n % (32 * s) == 0
                    && m.min(n).min(k) / s >= 128)
        })
        .flat_map(move |depth| {
            let inner = k >> depth;
            [inner, 64, 128, 256, 512]
                .into_iter()
                .enumerate()
                .filter(move |&(i, p)| i == 0 || p < inner)
                .map(move |(_, panel)| Plan {
                    product,
                    depth,
                    panel,
                })
        })
}

impl Plan {
    /// Checked operand domain for this plan.
    #[must_use]
    pub fn product(self) -> PackedRows {
        self.product
    }
    /// Recursive seven-product levels.
    #[must_use]
    pub fn depth(self) -> usize {
        self.depth
    }
    /// Number of rows of B per panel.
    #[must_use]
    pub fn panel(self) -> usize {
        self.panel
    }

    /// Estimate a random dense product at half occupancy. A leaf scan
    /// handles at most 64 output words at a time.
    #[must_use]
    pub fn work(self) -> Work {
        let [mut m, mut k, mut n] = self.product.dimensions();
        let mut scratch_words = 0;
        let mut leaves = 1.0;
        let mut sums = 0.0;
        for _ in 0..self.depth {
            m /= 2;
            k /= 2;
            n /= 2;
            scratch_words += (m * k + k * n + m * n) / 32;
            sums += leaves * (5 * (m * k / 32) + 5 * (k * n / 32) + 12 * (m * n / 32)) as f64;
            leaves *= 7.0;
        }
        let words = n / 32;
        let scans = leaves * (m * k) as f64 * words.div_ceil(64) as f64;
        let traffic = leaves * (m * k) as f64 * words as f64;
        let panels = k.div_ceil(self.panel);
        let footprint = self.panel * words * 4;
        Work {
            scratch_words,
            features: [
                scans,
                traffic,
                leaves * (m * words) as f64 * panels as f64,
                sums,
                if footprint > 65536 { traffic } else { 0.0 },
                if footprint > 131072 { traffic } else { 0.0 },
                leaves * panels as f64,
            ],
        }
    }

    /// Linear schedule estimate. No machine code is executed by the picker.
    #[must_use]
    pub fn score(self) -> f64 {
        // M2 Max dense calibration. A prior for unmeasured hosts.
        let prices = [16., 1., 1., 1., 0.05, 0., 1.];
        self.work()
            .features
            .into_iter()
            .zip(prices)
            .map(|(x, w)| x * w)
            .sum()
    }
}

/// Pick the lowest-priced legal schedule.
#[must_use]
pub fn select(product: PackedRows) -> Plan {
    candidates(product)
        .min_by(|a, b| a.score().total_cmp(&b.score()))
        .expect("flat product")
}

use core::time::Duration;

/// A measured or predicted implementation. Bytes count temporary words only, excluding
/// the caller's two inputs and the one output common to every schedule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Point<P = Plan> {
    pub plan: P,
    pub latency: Duration,
    pub scratch_bytes: usize,
}

/// Nondominated plans for a single product, ordered by increasing
/// temporary storage and strictly decreasing latency.
pub struct Frontier<P = Plan>(Vec<Point<P>>);

impl Frontier {
    /// Visit every legal plan fitting the profiling budget once. The caller
    /// supplies a comparable latency statistic for each plan. Equal points
    /// retain the first enumerated plan.
    #[must_use]
    pub fn measure(
        product: PackedRows,
        max_bytes: usize,
        mut latency: impl FnMut(Plan) -> Duration,
    ) -> Self {
        let points: Vec<_> = candidates(product)
            .filter_map(|plan| {
                let scratch_bytes = plan.work().scratch_words * size_of::<u32>();
                (scratch_bytes <= max_bytes).then(|| Point {
                    plan,
                    scratch_bytes,
                    latency: latency(plan),
                })
            })
            .collect();
        Self::from_points(points)
    }
}

impl<P: Copy> Frontier<P> {
    // The same dominance and tie rules apply to full plans and exact updates.
    fn from_points(mut points: Vec<Point<P>>) -> Self {
        points.sort_by_key(|p| (p.scratch_bytes, p.latency));
        let mut fastest = None;
        points.retain(|p| {
            if fastest.is_some_and(|t| t <= p.latency) {
                return false;
            }
            fastest = Some(p.latency);
            true
        });
        Self(points)
    }

    /// Includes the zero-scratch plan and any unsupported Pareto points
    /// that cannot win a linear scalarization.
    #[must_use]
    pub fn points(&self) -> &[Point<P>] {
        &self.0
    }

    /// Minimize time plus a nonnegative time penalty per MiB, subject
    /// to a hard scratch limit. Equal costs favor the smaller workspace.
    /// A zero penalty selects the fastest feasible point.
    #[must_use]
    pub fn pick(&self, max_bytes: usize, penalty_per_mib: Duration) -> Point<P> {
        let score = |p: &Point<P>| {
            p.latency.as_nanos() * (1 << 20) + penalty_per_mib.as_nanos() * p.scratch_bytes as u128
        };
        self.0
            .iter()
            .take_while(|p| p.scratch_bytes <= max_bytes)
            .copied()
            .min_by_key(score)
            .expect("expected a feasible zero-scratch traversal")
    }
}

mod predictor;
pub use predictor::LatencyModel;

mod panel;
pub use panel::Panel;

/// Plan Boolean demand under the same prices as parity and signed updates.
pub mod demand;
/// Price replacement and exact delta products with the same operands.
pub mod updates;
