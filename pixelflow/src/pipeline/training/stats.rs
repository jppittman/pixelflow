//! Pure numerical, correlation, and sampling helpers shared by training and
//! evaluation binaries.

use std::collections::HashSet;
use std::fmt::Write;

/// Numerically stable logistic sigmoid.
#[must_use]
pub fn sigmoid(z: f32) -> f32 {
    if z >= 0.0 {
        1.0 / (1.0 + (-z).exp())
    } else {
        let e = z.exp();
        e / (1.0 + e)
    }
}

/// Weighted BCE-with-logits, PyTorch's stable form:
/// `(1-y)*z + (1 + (pos_weight-1)*y) * (log(1+exp(-|z|)) + max(-z, 0))`.
#[must_use]
pub fn weighted_bce_loss(z: f32, y: f32, pos_weight: f32) -> f32 {
    let log_weight = 1.0 + (pos_weight - 1.0) * y;
    (1.0 - y) * z + log_weight * ((-z.abs()).exp().ln_1p() + (-z).max(0.0))
}

/// `dLoss/dz` for weighted BCE-with-logits: `pos_weight*(p-1)` for a positive
/// label, `p` for a negative one.
#[must_use]
pub fn weighted_bce_grad(p: f32, y: f32, pos_weight: f32) -> f32 {
    if y > 0.5 { pos_weight * (p - 1.0) } else { p }
}

/// Deterministic LCG step (same multiplier constant `SaturationHead::randomize` uses).
#[must_use]
pub fn lcg_next(state: &mut u64) -> u64 {
    *state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
    *state
}

/// Fisher-Yates shuffle of `0..n`, seeded deterministically so a training
/// run's epoch order is reproducible from `--seed` alone.
#[must_use]
pub fn shuffled_indices(n: usize, seed: u64) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..n).collect();
    let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    for i in (1..n).rev() {
        let r = (lcg_next(&mut state) >> 33) as usize % (i + 1);
        idx.swap(i, r);
    }
    idx
}

/// Pearson correlation coefficient.
///
/// Returns `None` when `xs.len() < 2` or either input has zero variance.
///
/// # Panics
///
/// Panics if `xs.len() != ys.len()` or if either slice contains `NaN`.
#[must_use]
pub fn pearson(xs: &[f64], ys: &[f64]) -> Option<f64> {
    assert_eq!(xs.len(), ys.len(), "pearson: mismatched lengths");
    assert!(
        xs.iter().all(|x| !x.is_nan()) && ys.iter().all(|y| !y.is_nan()),
        "pearson: NaN input"
    );
    if xs.len() < 2 {
        return None;
    }
    let n = xs.len() as f64;
    let mean_x = xs.iter().sum::<f64>() / n;
    let mean_y = ys.iter().sum::<f64>() / n;
    let (mut cov, mut vx, mut vy) = (0.0, 0.0, 0.0);
    for i in 0..xs.len() {
        let dx = xs[i] - mean_x;
        let dy = ys[i] - mean_y;
        cov += dx * dy;
        vx += dx * dx;
        vy += dy * dy;
    }
    if vx == 0.0 || vy == 0.0 {
        return None;
    }
    Some(cov / (vx.sqrt() * vy.sqrt()))
}

/// Average-rank Spearman rank correlation.
///
/// Returns `None` when `xs.len() < 2` or either input has zero variance.
///
/// # Panics
///
/// Panics if `xs.len() != ys.len()` or if either slice contains `NaN`.
#[must_use]
pub fn spearman(xs: &[f64], ys: &[f64]) -> Option<f64> {
    assert_eq!(xs.len(), ys.len(), "spearman: mismatched lengths");
    if xs.len() < 2 {
        return None;
    }
    let rank = |v: &[f64]| -> Vec<f64> {
        let mut idx: Vec<usize> = (0..v.len()).collect();
        idx.sort_by(|&a, &b| v[a].partial_cmp(&v[b]).expect("spearman: NaN input"));
        let mut ranks = vec![0.0; v.len()];
        let mut i = 0;
        while i < idx.len() {
            let mut j = i;
            while j + 1 < idx.len() && v[idx[j + 1]] == v[idx[i]] {
                j += 1;
            }
            let avg_rank = ((i + 1) + (j + 1)) as f64 / 2.0;
            for k in idx.iter().take(j + 1).skip(i) {
                ranks[*k] = avg_rank;
            }
            i = j + 1;
        }
        ranks
    };
    pearson(&rank(xs), &rank(ys))
}

/// Linear-interpolation percentile over an already-sorted non-empty slice.
///
/// # Panics
///
/// Panics if `sorted` is empty or if `p` is not in `0.0..=1.0`.
#[must_use]
pub fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    assert!(!sorted.is_empty(), "percentile of empty slice");
    assert!(
        (0.0..=1.0).contains(&p),
        "percentile p={p} must be in 0.0..=1.0"
    );
    let pos = p * (sorted.len() as f64 - 1.0);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    if lo == hi {
        sorted[lo]
    } else {
        let frac = pos - lo as f64;
        sorted[lo] * (1.0 - frac) + sorted[hi] * frac
    }
}

/// Stride-sample `items` down to at most `limit` unique items evenly across the
/// population without cloning; `None` returns every item.
#[must_use]
pub fn stride_sample<T>(mut items: Vec<T>, limit: Option<usize>) -> Vec<T> {
    let Some(n) = limit else {
        return items;
    };
    if n == 0 {
        return Vec::new();
    }
    if n >= items.len() {
        return items;
    }
    let stride = items.len() as f64 / n as f64;
    let mut keep: Vec<usize> = (0..n)
        .map(|i| (((i as f64) * stride) as usize).min(items.len() - 1))
        .collect();
    keep.dedup();
    let keep: HashSet<usize> = keep.into_iter().collect();
    let mut out = Vec::with_capacity(keep.len());
    for (i, item) in items.drain(..).enumerate() {
        if keep.contains(&i) {
            out.push(item);
        }
    }
    out
}

/// FNV-1a 64 hex digest over one or more `f32` slices, each element formatted
/// to 9 decimal places followed by a newline.
#[must_use]
pub(crate) fn fnv1a64_f32_slices(slices: &[&[f32]]) -> String {
    let mut buf = String::new();
    for slice in slices {
        for &w in *slice {
            writeln!(buf, "{w:.9}").expect("writing to String cannot fail");
        }
    }
    crate::pipeline::schema::fnv1a64_hex(buf.as_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sigmoid_extremes_and_midpoint() {
        assert!((sigmoid(0.0) - 0.5).abs() < 1e-6);
        assert!((sigmoid(100.0) - 1.0).abs() < 1e-6);
        assert!(sigmoid(-100.0) >= 0.0 && sigmoid(-100.0) < 1e-6);
    }

    #[test]
    fn weighted_bce_loss_and_grad() {
        let loss_pos = weighted_bce_loss(0.0, 1.0, 3.0);
        assert!((loss_pos - 3.0 * 2.0f32.ln()).abs() < 1e-5);
        let loss_neg = weighted_bce_loss(0.0, 0.0, 3.0);
        assert!((loss_neg - 2.0f32.ln()).abs() < 1e-5);
        assert!((weighted_bce_grad(0.25, 1.0, 4.0) - (-3.0)).abs() < 1e-6);
        assert!((weighted_bce_grad(0.25, 0.0, 4.0) - 0.25).abs() < 1e-6);
    }

    #[test]
    fn shuffled_indices_is_deterministic_permutation() {
        let a = shuffled_indices(16, 42);
        let b = shuffled_indices(16, 42);
        assert_eq!(a, b);
        let mut sorted = a.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..16).collect::<Vec<_>>());
    }

    #[test]
    fn pearson_and_spearman_handle_normal_ties_and_degenerate_inputs() {
        assert_eq!(pearson(&[], &[]), None);
        assert_eq!(pearson(&[1.0], &[2.0]), None);
        assert_eq!(pearson(&[1.0, 1.0], &[2.0, 3.0]), None);
        assert_eq!(pearson(&[2.0, 3.0], &[1.0, 1.0]), None);
        assert!((pearson(&[1.0, 2.0, 3.0], &[2.0, 4.0, 6.0]).unwrap() - 1.0).abs() < 1e-12);

        assert_eq!(spearman(&[], &[]), None);
        assert_eq!(spearman(&[1.0], &[2.0]), None);
        assert_eq!(spearman(&[5.0, 5.0, 5.0], &[1.0, 2.0, 3.0]), None);
        assert_eq!(spearman(&[1.0, 2.0, 3.0], &[5.0, 5.0, 5.0]), None);
        // Monotonic with identical tie pattern
        let r = spearman(&[1.0, 2.0, 2.0, 4.0], &[10.0, 20.0, 20.0, 40.0]).unwrap();
        assert!((r - 1.0).abs() < 1e-12);
        // Asymmetric tie: ranks [1, 2.5, 2.5, 4] vs [1, 2, 3, 4] => sqrt(4.5 / 5.0) = sqrt(0.9)
        let r_asym = spearman(&[1.0, 2.0, 2.0, 4.0], &[1.0, 2.0, 3.0, 4.0]).unwrap();
        assert!((r_asym - 0.9_f64.sqrt()).abs() < 1e-12);
    }

    #[test]
    #[should_panic(expected = "NaN input")]
    fn pearson_panics_on_nan() {
        std::hint::black_box(pearson(&[1.0, f64::NAN], &[1.0, 2.0]));
    }

    #[test]
    #[should_panic(expected = "NaN input")]
    fn spearman_panics_on_nan() {
        std::hint::black_box(spearman(&[1.0, f64::NAN], &[1.0, 2.0]));
    }

    #[test]
    fn percentile_sorted_interpolates_linearly() {
        let data = [10.0, 20.0, 30.0, 40.0];
        assert!((percentile_sorted(&data, 0.0) - 10.0).abs() < 1e-12);
        assert!((percentile_sorted(&data, 0.5) - 25.0).abs() < 1e-12);
        assert!((percentile_sorted(&data, 0.25) - 17.5).abs() < 1e-12);
        assert!((percentile_sorted(&data, 1.0) - 40.0).abs() < 1e-12);
    }

    #[test]
    #[should_panic(expected = "empty")]
    fn percentile_sorted_panics_on_empty() {
        std::hint::black_box(percentile_sorted(&[], 0.5));
    }

    #[test]
    #[should_panic(expected = "0.0..=1.0")]
    fn percentile_sorted_panics_on_negative_p() {
        std::hint::black_box(percentile_sorted(&[1.0, 2.0], -0.1));
    }

    #[test]
    #[should_panic(expected = "0.0..=1.0")]
    fn percentile_sorted_panics_on_p_above_one() {
        std::hint::black_box(percentile_sorted(&[1.0, 2.0], 1.1));
    }

    #[test]
    #[should_panic(expected = "0.0..=1.0")]
    fn percentile_sorted_panics_on_nan_p() {
        std::hint::black_box(percentile_sorted(&[1.0, 2.0], f64::NAN));
    }

    #[test]
    fn stride_sampling_contracts() {
        let items: Vec<usize> = (0..10).collect();
        assert_eq!(stride_sample(items.clone(), None), items);
        assert_eq!(stride_sample(items.clone(), Some(0)), Vec::<usize>::new());
        assert_eq!(stride_sample(items.clone(), Some(10)), items);
        assert_eq!(stride_sample(items, Some(4)), vec![0, 2, 5, 7]);
    }

    #[test]
    fn fnv1a64_f32_slices_matches_manual_nine_decimal_hash() {
        let a = [0.5f32, -0.125];
        let b = [1.0f32];
        let expected =
            crate::pipeline::schema::fnv1a64_hex(b"0.500000000\n-0.125000000\n1.000000000\n");
        assert_eq!(fnv1a64_f32_slices(&[&a, &b]), expected);
    }
}
