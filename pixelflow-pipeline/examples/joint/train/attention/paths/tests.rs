//! Controls for the learner. These are synthetic legal-frontier records,
//! independent of any particular rule roster, hardware, or timing run.
use super::*;

fn clock(times: [u64; 2]) -> Clocks {
    Clocks {
        same_image: false,
        windows: [times; 2],
    }
}

fn fork(budget: u64, times: [u64; 2]) -> Pair {
    let rule = (RULE.to_vec(), 11);
    // Only the first position has a proved exposure of the next rule.
    let enabled = Key::from_support(budget, vec![rule.clone(), (vec![3, 17], 17)]);
    let negative = Key::from_support(budget, vec![rule]);
    Pair {
        context: format!("fork with {budget} commits remaining"),
        keys: [enabled, negative],
        clocks: clock(times),
    }
}

#[test]
fn downstream_credit_reverses_a_future_test_with_allowance() {
    let cases = [fork(1, [12, 8]), fork(2, [3, 8])];
    let current = fit(&cases, Mode::Current);
    let future = fit(&cases, Mode::Future);
    for p in &cases {
        assert_eq!(current.priority(&p.keys[0]), current.priority(&p.keys[1]));
    }
    assert_eq!(current.evidence.initial_loss, current.evidence.final_loss);
    assert!(current.evidence.initial_loss > 0);
    assert_eq!(future.evidence.final_loss, 0);
    let scores = cases
        .each_ref()
        .map(|p| p.keys.each_ref().map(|k| future.priority(k)));
    assert_eq!(scores, [[1, 0], [0, 1]]);
    // Negative control. Removing the applicability test yields an exact tie.
    let negative = cases[1].keys[1].clone();
    assert_eq!(future.priority(&negative), 1);
    let mut reversed = cases.clone();
    reversed.reverse();
    for p in &mut reversed {
        p.keys.swap(0, 1);
        p.clocks.windows.iter_mut().for_each(|w| w.swap(0, 1));
    }
    assert_eq!(future, fit(&reversed, Mode::Future));
}

#[test]
fn ordered_operands_at_two_positions_of_the_same_rule_are_distinguishable() {
    let mut pair = fork(768, [15, 22]);
    pair.keys = [0, 1].map(|port| {
        Key::from_support(
            768,
            vec![
                (RULE.to_vec(), 5),
                (vec![2, 1, 0], port),
                (vec![2, 1, 1], 1 - port),
            ],
        )
    });
    let fit = fit(&[pair.clone()], Mode::Current);
    assert_eq!(pair.keys.each_ref().map(|k| fit.priority(k)), [0, 1]);
    let other = Key::from_support(
        768,
        vec![(RULE.to_vec(), 5), (vec![2, 1, 0], 1), (vec![2, 1, 1], 0)],
    );
    assert_eq!(fit.priority(&other), 1);
}

#[test]
fn matched_terminal_preferences_distinguish_ties_identity_and_noise() {
    let mut cases = [
        fork(1, [1, 2]),
        fork(2, [0, 0]),
        fork(3, [10, 10]),
        fork(4, [1000000, 1000001]),
        fork(5, [1, 3]),
    ];
    cases[1].clocks.same_image = true;
    cases[4].clocks.windows[1] = [3, 1];
    let learned = fit(&cases, Mode::Future);
    assert_eq!(
        learned.evidence,
        Evidence {
            identical: 1,
            tied: 1,
            inconclusive: 2,
            measured: 1,
            updates: 1,
            initial_loss: 65536,
            final_loss: 0,
        }
    );
    assert_eq!(fit(&cases[1..], Mode::Future).evidence.measured, 0);
}

#[test]
fn publication_requires_both_complete_corpus_windows_and_respects_q16_bound() {
    let mut corpus = vec![
        Clocks {
            same_image: true,
            windows: [[0; 2]; 2]
        };
        65
    ];
    assert!(!confirm(&corpus));
    corpus[0] = clock([10, 5]);
    corpus[64] = clock([1, 3]);
    assert!(!confirm(&corpus));
    corpus[64] = clock([1, 2]);
    assert!(!confirm(&corpus));
    corpus[64] = clock([1, 1]);
    assert!(confirm(&corpus));
    corpus[0].windows[1] = [5, 10];
    assert!(!confirm(&corpus));
    corpus[0].windows.swap(0, 1);
    assert!(!confirm(&corpus));
    corpus[0] = clock([1000001, 1000000]);
    assert!(!confirm(&corpus));
}

#[test]
fn checkpoint_round_trip_preserves_sparse_order_and_scores() {
    let p = [fork(1, [12, 8]), fork(2, [3, 8])];
    let trained = fit(&p, Mode::Future);
    let path = std::env::temp_dir().join(format!("pf-path-attention-{}.json", std::process::id()));
    trained.save(&path);
    let frozen = Head::load(&path);
    assert_eq!(trained, frozen);
    let bytes = std::fs::read(&path).expect("read saved checkpoint");
    assert_eq!(
        bytes,
        serde_json::to_vec_pretty(&frozen).expect("re-encode")
    );
    std::fs::remove_file(&path).expect("remove this test's new checkpoint");
}

#[test]
#[should_panic(expected = "missing matched path clock")]
fn never_fabricate_an_unavailable_continuation() {
    let _head = fit(&[fork(2, [55, 0])], Mode::Future);
}

#[test]
#[should_panic(expected = "empty or duplicate matched fork")]
fn do_not_count_the_same_pair_twice() {
    let _head = fit(&[fork(1, [2, 3]), fork(1, [2, 3])], Mode::Future);
}

#[test]
#[should_panic(expected = "unmatched path budgets")]
fn do_not_mix_horizons_in_one_fork() {
    let mut p = fork(2, [3, 8]);
    p.keys[1].remaining = 3;
    let _head = fit(&[p], Mode::Future);
}

#[test]
fn packed_joint_response_agrees_with_strict_order_on_both_paths() {
    let pairs = (1..=129_u64)
        .map(|i| {
            let mut p = fork(i, if i % 3 == 0 { [5, 7] } else { [10, 3] });
            p.keys = [0, 1].map(|arm| {
                let mut atoms = vec![(RULE.to_vec(), (arm + i) % 5), (vec![2, 1, 0], i)];
                if (i + arm) % 3 != 0 {
                    atoms.push((vec![3, 17], 17));
                }
                Key::from_support(i, atoms)
            });
            p
        })
        .collect::<Vec<_>>();
    let cases = labels(&pairs, &mut Evidence::default());
    let (edits, basis) = dictionary(&cases, Mode::Future);
    let bias = edits
        .iter()
        .position(|e| e.atom.is_none() && e.query == 0)
        .expect("missing intercept");
    let supports = Supports::with_intercept(&basis, Objective::Pullback, bias);
    assert!(supports.bits.len() > 128);
    let mut backward = Pullback::new(&supports, 1, &[], Prices::default());
    let mut forward = Parity::zero(1, &basis, Prices::default());
    for bit in [0, 31, 32, 63, 64, 128] {
        apply_direction(&mut forward, (0, None), bit);
    }
    let before = credit(&cases, forward.result(), &mut backward);
    let _best = backward.best_direction();
    for (j, &(bit, _)) in supports.bits.iter().enumerate() {
        let edit = edits[bit];
        let mut after = 0;
        for c in &cases {
            let pre = state(forward.result(), c.factor.case);
            let mut post = pre;
            for (side, key) in c.keys.iter().enumerate() {
                let query = edit.query == 0 || (edit.query & key.remaining) != 0;
                let active = edit.atom.is_none_or(|a| key.support.contains(a));
                if query && (active ^ edit.complement) {
                    post ^= 1 << side;
                }
            }
            let [a, b] = pairs[c.factor.case].clocks.windows[0];
            let winning_score = if a < b { 1 } else { 2 };
            if post != winning_score {
                after += c.factor.weight;
            }
        }
        assert_eq!(
            backward.product.row(0)[j],
            before - after,
            "wrong gain for {edit:?}"
        );
    }
}

#[test]
fn rule_identity_survives_matching_and_checkpoint_without_case_ids() {
    let mut p = fork(768, [1, 2]);
    p.keys = [5, 7].map(|rule| Key::from_support(768, vec![(RULE.to_vec(), rule)]));
    let learned = fit(&[p.clone()], Mode::Current);
    assert_eq!(p.keys.each_ref().map(|k| learned.priority(k)), [0, 1]);
    p.context = "different snapshot".to_string();
    assert_eq!(learned, fit(&[p], Mode::Current));
}

#[test]
fn paths_reject_conflicting_observations_instead_of_silently_tying() {
    let first = fork(2, [1, 2]);
    let [win, lose] = first.keys;
    let cases = [(win, true), (lose, false)];
    assert_eq!(interpolate(&cases, Mode::Current), Err(1));
    let future = interpolate(&cases, Mode::Future).expect("observable future");
    assert_eq!(future.priority(&cases[0].0), 0);
    assert_eq!(future.priority(&cases[1].0), 1);
}

#[test]
fn one_compiled_prefix_policy_for_both_steps_and_partial_words() {
    let mut observations = vec![];
    for budget in [1, 2] {
        let [a, b] = fork(budget, [1, 2]).keys;
        observations.extend([(a, budget == 2), (b, budget == 1)]);
    }
    let h =
        interpolate(&observations, Mode::Future).expect("budget must separate the two decisions");
    let live = packed::Packed::compile(&h);
    for (i, slice) in observations.chunks_exact(2).enumerate() {
        let sample = (0..65).map(|j| slice[j % 2].0.clone()).collect::<Vec<_>>();
        let scores = h.packed(&sample);
        for (j, k) in sample.iter().enumerate() {
            let y = u8::try_from((i + j + 1) % 2).unwrap();
            assert_eq!(scores[j], y);
            assert_eq!(live.priority(k), y);
        }
    }
}
