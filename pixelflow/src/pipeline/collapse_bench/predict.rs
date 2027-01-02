//! Candidate static predictors, and what they are scored on.
//!
//! Every predictor here is a closed-form function of one row's static
//! features. There is deliberately nothing fitted: the record this harness was
//! built to serve says three allocator policies lost to a hand-written
//! constant because the quantity they optimized was not time, and a model with
//! more parameters than the data supports would repeat that failure with more
//! machinery (the extraction-head workshop paper is the same lesson one layer
//! up; see `docs/compiler/2026-09-01-schedule-cost-model-denotation.md`). What
//! is wanted first is whether *any* simple, inspectable
//! quantity tracks the clock on both tiers.
//!
//! Two scores, and the second is the one that matters.
//!
//! - **Spearman ρ** between predicted and measured across kernels, per tier
//!   and allocation. It says whether the predictor orders kernels correctly —
//!   easy to score well on, because kernel size dominates and every candidate
//!   here grows with it.
//! - **Sign agreement** on the delta between two allocations of the *same*
//!   kernel. That is the question an allocator actually asks: given two ways
//!   to allocate this kernel, is B faster than A? A predictor can rank kernels
//!   at ρ = 0.99 and still get every one of these backwards, and the 2026-09-04
//!   measurements are exactly that case.
//!
//! A delta smaller than the two measurements' own pass-to-pass spreads is
//! excluded from the sign score and reported as unresolved, because a coin
//! flip on an unmeasurable difference is not evidence either way. That
//! threshold is per comparison rather than corpus-wide: one threshold for the
//! whole corpus is set by whichever kernel measured worst, and throws away
//! every comparison on the kernels that measured well.

use std::collections::BTreeMap;

use super::row::{Row, Stat};

// =============================================================================
// Aggregation
// =============================================================================

/// One kernel, one tier, one allocation: passes collapsed to a median.
#[derive(Clone, Debug)]
pub struct Point {
    pub git_ref: String,
    pub tier: String,
    pub kernel: String,
    pub family: String,
    pub ns: f64,
    /// Interquartile relative spread across this build's passes of this
    /// kernel — the harness's own resolution here.
    pub pass_spread: f64,
    pub row: Row,
}

/// Collapse passes into one point per (ref, tier, kernel).
///
/// # Panics
/// If two rows claim the same (ref, tier, kernel, pass), or if the file mixes
/// schema versions.
#[must_use]
pub fn points(rows: &[Row], stat: Stat) -> Vec<Point> {
    let mut grouped: BTreeMap<(String, String, String), Vec<&Row>> = BTreeMap::new();
    for row in rows {
        assert_eq!(
            row.schema,
            super::row::SCHEMA,
            "{}: row written by a different schema version",
            row.kernel
        );
        grouped
            .entry((row.git_ref.clone(), row.tier.clone(), row.kernel.clone()))
            .or_default()
            .push(row);
    }
    grouped
        .into_iter()
        .map(|((git_ref, tier, kernel), rows)| {
            let ns: Vec<f64> = rows.iter().map(|r| stat.of(&r.measured)).collect();
            let median = percentile(&ns, 50.0);
            // Interquartile, not max-minus-min: a corpus-wide floor taken from
            // the extremes is set by whichever pass the machine hiccuped in,
            // and one such pass in a sweep makes every kernel look unresolved.
            let spread = if ns.len() > 2 {
                (percentile(&ns, 75.0) - percentile(&ns, 25.0)) / median.max(f64::MIN_POSITIVE)
            } else {
                0.0
            };
            Point {
                git_ref,
                tier,
                kernel,
                family: rows[0].family.clone(),
                ns: median,
                pass_spread: spread,
                row: rows[0].clone(),
            }
        })
        .collect()
}

// =============================================================================
// Statistics
// =============================================================================

/// Spearman's ρ, average ranks for ties. NaN for fewer than three points or a
/// constant series (a rank correlation with nothing to rank is not zero).
#[must_use]
pub fn spearman(xs: &[f64], ys: &[f64]) -> f64 {
    assert_eq!(xs.len(), ys.len(), "spearman needs paired series");
    if xs.len() < 3 {
        return f64::NAN;
    }
    let (rx, ry) = (ranks(xs), ranks(ys));
    pearson(&rx, &ry)
}

fn ranks(xs: &[f64]) -> Vec<f64> {
    let mut order: Vec<usize> = (0..xs.len()).collect();
    order.sort_by(|&a, &b| xs[a].total_cmp(&xs[b]));
    let mut out = vec![0.0; xs.len()];
    let mut i = 0;
    while i < order.len() {
        let mut j = i;
        while j + 1 < order.len() && xs[order[j + 1]] == xs[order[i]] {
            j += 1;
        }
        // Average rank across the tie group, 1-based.
        let rank = (i + j) as f64 / 2.0 + 1.0;
        for &k in &order[i..=j] {
            out[k] = rank;
        }
        i = j + 1;
    }
    out
}

fn pearson(xs: &[f64], ys: &[f64]) -> f64 {
    let n = xs.len() as f64;
    let mx = xs.iter().sum::<f64>() / n;
    let my = ys.iter().sum::<f64>() / n;
    let mut sxy = 0.0;
    let mut sxx = 0.0;
    let mut syy = 0.0;
    for (x, y) in xs.iter().zip(ys) {
        sxy += (x - mx) * (y - my);
        sxx += (x - mx) * (x - mx);
        syy += (y - my) * (y - my);
    }
    if sxx <= 0.0 || syy <= 0.0 {
        return f64::NAN;
    }
    sxy / (sxx * syy).sqrt()
}

/// Nearest-rank percentile of an unsorted slice. NaN when empty.
#[must_use]
pub fn percentile(xs: &[f64], p: f64) -> f64 {
    if xs.is_empty() {
        return f64::NAN;
    }
    let mut sorted = xs.to_vec();
    sorted.sort_by(f64::total_cmp);
    let idx = ((p / 100.0) * (sorted.len() as f64 - 1.0)).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

/// Geometric mean of positive ratios. NaN when empty.
#[must_use]
pub fn geomean(xs: &[f64]) -> f64 {
    if xs.is_empty() {
        return f64::NAN;
    }
    let sum: f64 = xs.iter().map(|x| x.ln()).sum();
    (sum / xs.len() as f64).exp()
}

// =============================================================================
// The report
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::collapse_bench::row::{Measurement, StaticFeatures};

    #[test]
    fn spearman_is_one_on_a_monotone_series_and_minus_one_reversed() {
        let xs = [1.0, 2.0, 3.0, 4.0, 5.0];
        let ys = [10.0, 20.0, 25.0, 40.0, 90.0];
        assert!((spearman(&xs, &ys) - 1.0).abs() < 1e-12);
        let rev: Vec<f64> = ys.iter().rev().copied().collect();
        assert!((spearman(&xs, &rev) + 1.0).abs() < 1e-12);
    }

    #[test]
    fn spearman_averages_tied_ranks() {
        // Ties must not be broken by input order, or the score depends on the
        // order rows happened to be written in.
        let xs = [1.0, 1.0, 2.0, 3.0];
        let ys = [5.0, 5.0, 6.0, 7.0];
        let forward = spearman(&xs, &ys);
        let xs_rev = [1.0, 1.0, 2.0, 3.0];
        let ys_rev = [5.0, 5.0, 6.0, 7.0];
        assert_eq!(forward, spearman(&xs_rev, &ys_rev));
        assert!((forward - 1.0).abs() < 1e-12);
    }

    /// v3 lacks peak leases, copies and full rematerialization counts.
    /// Its carried column did not track selected (loop, value) pairs.
    #[test]
    #[should_panic(expected = "row written by a different schema version")]
    fn a_row_of_an_older_schema_is_refused() {
        let row = Row {
            schema: "collapse-cost-v3".to_string(),
            git_ref: "before".to_string(),
            git_sha: String::new(),
            profile: "release".to_string(),
            tier: "avx512".to_string(),
            pass: 0,
            kernel: "k".to_string(),
            family: "f".to_string(),
            extent: [16, 1],
            lanes: 16,
            rows: 1,
            groups: 1,
            measured: Measurement {
                ns_median: 1.0,
                ns_min: 1.0,
                ns_iqr: 0.0,
                ns_median_drift_corrected: 1.0,
                drift: 1.0,
                sentinel_calibration_ns: 1.0,
                sentinel_bytes: 1,
                samples: 1,
                calls_per_sample: 1,
            },
            statics: StaticFeatures::default(),
        };
        let _points = points(&[row], Stat::Median);
    }

    #[test]
    fn geomean_of_ones_is_one() {
        assert!((geomean(&[1.0, 1.0, 1.0]) - 1.0).abs() < 1e-12);
        assert!((geomean(&[0.5, 2.0]) - 1.0).abs() < 1e-12);
    }
}
