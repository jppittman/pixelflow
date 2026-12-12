//! Zero-dependency PICT-style pairwise (2-way combinatorial) covering-array
//! generator for workspace tests.
//!
//! # Why this exists
//!
//! Microsoft's [PICT](https://github.com/microsoft/pict) generates a compact
//! set of test cases that covers every *pair* of parameter values across a
//! high-dimensional input space. The insight (empirically well-supported) is
//! that the large majority of real defects are triggered by the interaction of
//! at most two parameters, so a pairwise ("2-way") covering array finds most
//! interaction bugs at a tiny fraction of the cost of exhaustive testing.
//!
//! This crate is a dev-only workspace helper with zero external dependencies,
//! shared by combinatorial test suites across `core-term`, `pixelflow-graphics`,
//! and `pixelflow-search`.

use std::collections::BTreeSet;

/// A pairwise (2-way) covering-array generator.
///
/// Given the number of levels (distinct values) of each factor, returns a set
/// of rows — each row assigns one level index to every factor — such that for
/// any two factors `i, j` and any pair of levels `(a, b)`, at least one row has
/// `row[i] == a && row[j] == b`.
///
/// The algorithm is the deterministic one-row-at-a-time greedy heuristic (the
/// core of AETG/PICT): seed each new row with a still-uncovered pair, then fill
/// the remaining factors by greedily choosing the level that covers the most
/// currently-uncovered pairs against the already-assigned factors. It is
/// deterministic (no RNG) so failures reproduce exactly.
///
/// # Panics
///
/// Panics if `level_counts.len() < 2` or if any factor has fewer than 1 level.
#[must_use]
pub fn pairwise(level_counts: &[usize]) -> Vec<Vec<usize>> {
    let n = level_counts.len();
    assert!(n >= 2, "pairwise testing needs at least two factors");
    assert!(
        level_counts.iter().all(|&c| c >= 1),
        "every factor needs at least one level"
    );

    // A pair is keyed (factor_i, level_a, factor_j, level_b) with i < j. Using a
    // BTreeSet keeps seed selection deterministic (always the smallest key).
    let mut uncovered: BTreeSet<(usize, usize, usize, usize)> = BTreeSet::new();
    for i in 0..n {
        for j in (i + 1)..n {
            for a in 0..level_counts[i] {
                for b in 0..level_counts[j] {
                    uncovered.insert((i, a, j, b));
                }
            }
        }
    }

    let pair_key = |i: usize, a: usize, j: usize, b: usize| {
        if i < j { (i, a, j, b) } else { (j, b, i, a) }
    };

    let mut rows: Vec<Vec<usize>> = Vec::new();

    while let Some(&(si, sa, sj, sb)) = uncovered.iter().next() {
        // Seed the row with the smallest still-uncovered pair.
        let mut row: Vec<Option<usize>> = vec![None; n];
        row[si] = Some(sa);
        row[sj] = Some(sb);

        // Fill remaining factors in index order, greedily.
        for f in 0..n {
            if row[f].is_some() {
                continue;
            }
            let mut best_level = 0;
            let mut best_gain = usize::MAX; // sentinel forcing first real compare
            for level in 0..level_counts[f] {
                let mut gain = 0;
                for (g, assigned) in row.iter().enumerate() {
                    let Some(av) = *assigned else { continue };
                    let (i, a, j, b) = pair_key(f, level, g, av);
                    if uncovered.contains(&(i, a, j, b)) {
                        gain += 1;
                    }
                }
                if best_gain == usize::MAX || gain > best_gain {
                    best_gain = gain;
                    best_level = level;
                }
            }
            row[f] = Some(best_level);
        }

        let row: Vec<usize> = row
            .into_iter()
            .map(|v| v.expect("row fully assigned"))
            .collect();

        // Mark every pair this row realizes as covered.
        for i in 0..n {
            for j in (i + 1)..n {
                uncovered.remove(&(i, row[i], j, row[j]));
            }
        }
        rows.push(row);
    }

    rows
}

#[cfg(test)]
mod generator_tests {
    use super::pairwise;
    use std::collections::HashSet;

    /// The generated array must actually cover every pair — the whole point.
    fn assert_covers_all_pairs(level_counts: &[usize]) {
        let rows = pairwise(level_counts);
        let n = level_counts.len();
        for i in 0..n {
            for j in (i + 1)..n {
                let mut seen: HashSet<(usize, usize)> = HashSet::new();
                for row in &rows {
                    seen.insert((row[i], row[j]));
                }
                for a in 0..level_counts[i] {
                    for b in 0..level_counts[j] {
                        assert!(
                            seen.contains(&(a, b)),
                            "pair (f{i}={a}, f{j}={b}) never covered for {level_counts:?}",
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn it_should_cover_every_pair_of_values_when_all_factors_have_the_same_arity() {
        assert_covers_all_pairs(&[3, 3, 3, 3]);
        assert_covers_all_pairs(&[4, 4, 4, 4, 4]);
        assert_covers_all_pairs(&[8, 8, 8, 8]);
    }

    #[test]
    fn it_should_cover_every_pair_of_values_when_factors_have_mixed_arity() {
        assert_covers_all_pairs(&[2, 3, 4, 5, 2, 1]);
        assert_covers_all_pairs(&[6, 4, 8, 2, 3]);
    }

    #[test]
    fn it_should_generate_far_fewer_rows_than_the_exhaustive_cross_product() {
        let counts = [4, 4, 4, 4, 4, 4];
        let rows = pairwise(&counts);
        let exhaustive: usize = counts.iter().product();
        // Pairwise should be a tiny fraction of the full 4^6 = 4096 cross product.
        assert!(
            rows.len() < exhaustive / 10,
            "expected a compact array, got {} rows vs {exhaustive} exhaustive",
            rows.len(),
        );
    }

    #[test]
    fn it_should_produce_the_same_rows_for_the_same_input_on_repeated_calls() {
        assert_eq!(pairwise(&[3, 4, 2, 5]), pairwise(&[3, 4, 2, 5]));
        assert_eq!(pairwise(&[6, 6, 6]), pairwise(&[6, 6, 6]));
    }
}
