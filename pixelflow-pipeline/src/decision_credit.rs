//! Matched, measured terminal costs for one discrete decision.
//!
//! With two legal continuations and scores s_i = w·x_i, let a training
//! policy sample with probability proportional to exp(-s_i). At a tie
//! 4 d E[T]/dw = (T_0 - T_1)(x_1 - x_0). The T's are measured after the
//! rest of compilation. No derivative of a timer, equality or union occurs.
//! This is conditional on the snapshot and continuation policy. A change
//! at another decision upstream needs a different fork.
use pixelflow_search::egraph::decision::binding::{self, Selection};

/// Integer timing ticks in a common unit. The caller controls normalization
/// and the independent measurement windows.
#[must_use]
pub fn gradient_times_four<const N: usize>(
    inputs: [[u128; N]; 2],
    terminal: [u64; 2],
) -> [i128; N] {
    let dt = i128::from(terminal[0]) - i128::from(terminal[1]);
    std::array::from_fn(|i| {
        let x =
            inputs.map(|row| i128::try_from(row[i]).expect("decision input exceeds signed range"));
        (x[1] - x[0])
            .checked_mul(dt)
            .expect("terminal gradient overflow")
    })
}

/// The alternatives must be independently forced from the same snapshot.
/// Replay each winner against the exact matrix used for that continuation.
/// Rows are returned in local binding order, independent of which run came first.
#[must_use]
pub fn binding_credit(runs: [(&Selection, u64); 2]) -> [i128; binding::COLUMNS.len()] {
    let first = runs[0].0;
    assert_eq!(first.alternatives.len(), 2, "expected a binary choice");
    assert_eq!(first.tag, runs[1].0.tag, "different root tags");
    assert_eq!(
        first.alternatives, runs[1].0.alternatives,
        "different candidate supports"
    );
    let mut costs = [None; 2];
    for (choice, ticks) in runs {
        let winner = choice
            .alternatives
            .iter()
            .enumerate()
            .min_by_key(|(_, input)| choice.weights.dot(**input))
            .expect("empty binding set")
            .0;
        assert_eq!(
            winner, choice.chosen,
            "recorded winner disagrees with its matrix"
        );
        assert!(
            costs[winner].replace(ticks).is_none(),
            "no counterfactual was committed"
        );
    }
    gradient_times_four(
        [first.alternatives[0].row(), first.alternatives[1].row()],
        costs.map(|c| c.expect("missing branch")),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn paired_gradient_is_a_derivative_of_expected_measured_time() {
        let x = [[0, 1, 7], [1, 0, 7]];
        let g = gradient_times_four(x, [41, 29]);
        assert_eq!(g, [12, -12, 0]);
        assert_eq!(gradient_times_four([x[1], x[0]], [29, 41]), g);
        assert_eq!(gradient_times_four(x, [29, 29]), [0; 3]);
        // A numerical check of the training relaxation, independent of the
        // integer pullback. Deployment keeps the deterministic argmin.
        for i in 0..3 {
            let objective = |w: f64| {
                let [a, b] = x.map(|row| (-w * row[i] as f64).exp());
                (41. * a + 29. * b) / (a + b)
            };
            let h = 1e-5;
            assert!(((objective(h) - objective(-h)) / (2. * h) - g[i] as f64 / 4.).abs() < 1e-7);
        }
    }
}

/// Two consecutive decisions priced by the same row. The four measured
/// paths are indexed by their first and second winner. Each prefix can have
/// a different set of legal continuations. The leading term uses the sum
/// over those continuations, including any delayed effects on execution.
///
/// Returns 8 times the derivative at tied scores. This is a small reference
/// calculation for checking sampled estimates, exponential in horizon if
/// naively extended. There is a single extraction at the end of each path.
#[must_use]
pub fn two_step_credit(
    paths: [[[&Selection; 2]; 2]; 2],
    ticks: [[u64; 2]; 2],
) -> [i128; binding::COLUMNS.len()] {
    for (i, branch) in paths.iter().enumerate() {
        assert_eq!(branch[0][0], branch[1][0], "different prefixes");
        for (j, path) in branch.iter().enumerate() {
            assert_eq!([path[0].chosen, path[1].chosen], [i, j], "mislabelled path");
        }
    }
    let first = binding_credit(std::array::from_fn(|i| {
        (
            paths[i][0][0],
            ticks[i][0]
                .checked_add(ticks[i][1])
                .expect("branch timing overflow"),
        )
    }));
    let tails =
        [0, 1].map(|i| binding_credit(std::array::from_fn(|j| (paths[i][j][1], ticks[i][j]))));
    std::array::from_fn(|k| {
        first[k]
            .checked_add(tails[0][k])
            .and_then(|g| g.checked_add(tails[1][k]))
            .expect("two-step gradient overflow")
    })
}

#[test]
fn a_shared_row_receives_delayed_and_local_credit() {
    let binary = |tag, chosen, delta| Selection {
        tag,
        chosen,
        weights: binding::Weights {
            from_end: chosen as u32,
            ..binding::Weights::ZERO
        },
        alternatives: vec![
            binding::Inputs {
                from_end: 1,
                ..Default::default()
            },
            binding::Inputs {
                minted: delta,
                ..Default::default()
            },
        ],
    };
    let a = binary(3, 0, 1);
    let b = binary(3, 1, 1);
    let paths = [
        [[&a, &binary(4, 0, 2)], [&a, &binary(4, 1, 2)]],
        [[&b, &binary(7, 0, 3)], [&b, &binary(7, 1, 3)]],
    ];
    // The first step can look worse on its own and unlock a cheaper suffix.
    let g = two_step_credit(paths, [[45, 41], [50, 10]]);
    let col = binding::COLUMNS
        .iter()
        .position(|&c| c == "minted")
        .expect("growth");
    let objective = |w: f64| {
        let p = |m: f64| 1.0 / (1.0 + (w * m).exp());
        (1. - p(1.)) * ((1. - p(2.)) * 45. + p(2.) * 41.)
            + p(1.) * ((1. - p(3.)) * 50. + p(3.) * 10.)
    };
    let h = 1e-5;
    assert_eq!(g[col], 26 + 8 + 120);
    assert!(((objective(h) - objective(-h)) / (2. * h) - g[col] as f64 / 8.).abs() < 1e-7);
}
