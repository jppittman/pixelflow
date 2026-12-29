use super::*;
use pixelflow_search::egraph::native::{Limits, Saturation, all_rules, fold_rules};

const FRAME_RULES: [&str; 5] = [
    "subtract-self",
    "subtract-zero",
    "add-difference",
    "difference-add",
    "equal-branches",
];

/// Rules appended to the runtime roster after the gates were fitted:
/// the proof-driven prunes and decomposition, then the absolute fusions.
const LATER_RULES: [&str; 10] = [
    "neg-fma-fusion",
    "prune-proven-compare",
    "prune-constant-if",
    "factor-decomposition",
    "abs-diff-fusion",
    "abs-bound-fusion",
    "abs-lt-fusion",
    "abs-le-fusion",
    "abs-gt-fusion",
    "abs-ge-fusion",
];

fn checkpoint() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/joint/checkpoints/adaptive")
}

#[test]
fn extending_the_roster_preserves_every_historical_gate_by_name() {
    let dir = checkpoint();
    let saved: Rank =
        serde_json::from_str(&read_to_string(dir.join("82fc1656e0c18cdc/rank.json")).unwrap())
            .unwrap();
    let current = Rank::load(&dir);
    let mut historical = all_rules();
    historical.extend(fold_rules());
    historical.retain(|r| !FRAME_RULES.contains(&r.name()) && !LATER_RULES.contains(&r.name()));
    let old = RuleSet::new(historical);
    assert_eq!(
        saved.format,
        format!("pixel64-v2/{}/member-port-v1", old.fingerprint())
    );
    assert!(current.vocabulary.starts_with(&saved.vocabulary));
    assert_eq!(
        &current.vocabulary[saved.vocabulary.len()..],
        [
            "323=NegMulAdd",
            "324=IDot",
            "325=UDot",
            "326=UIDot",
            "327=AbsDiff",
            "328=AbsLt",
            "329=AbsLe",
            "330=AbsGt",
            "331=AbsGe",
        ]
    );
    assert_eq!(saved.gates.len(), old.len());
    assert_eq!(saved.labels.len(), old.len());
    let unfitted = FRAME_RULES.into_iter().chain(LATER_RULES);
    assert_eq!(old.len() + unfitted.clone().count(), current.labels.len());
    for i in old.indices() {
        let label = &saved.labels[i.get()];
        assert_eq!(*label, old.label_of(i.get()).unwrap());
        let (name, gate) = current.row(old.id(i));
        assert_eq!(name, label);
        assert_eq!(
            serde_json::to_value(gate).unwrap(),
            serde_json::to_value(&saved.gates[i.get()]).unwrap(),
            "{name}"
        );
    }
    for label in unfitted.chain(["pair-folds"]) {
        let (name, gate) = current.row(RuleId::from_label(label));
        assert_eq!(name, label);
        assert!(gate.is_none(), "{name} was never fitted");
    }
}

#[test]
#[should_panic(expected = "unknown edit rule")]
fn unknown_edits_cannot_inherit_an_unfitted_slot() {
    Rank::load(&checkpoint()).row(RuleId::from_label("unknown-rule"));
}

#[test]
fn a_reordered_subset_gets_neutral_scores_and_its_own_trace_labels() {
    use pixelflow_ir::OpKind::{Add, If, Lt, Sub};
    for trace in [false, true] {
        let mut rank = Rank::load(&checkpoint());
        let mut subset = all_rules();
        subset.retain(|r| FRAME_RULES.contains(&r.name()));
        subset.reverse();
        assert_eq!(subset.len(), FRAME_RULES.len());
        let mut graph = Saturation::over(RuleSet::new(subset));
        let [x, y] = [0, 1].map(|i| graph.add(ENode::Var(i)));
        let zero = graph.add(ENode::constant(0.0));
        let mask = graph.add(ENode::apply(Lt, &[x, y]));
        let delta = graph.add(ENode::apply(Sub, &[y, x]));
        let diff = graph.add(ENode::apply(Sub, &[x, x]));
        let identity = graph.add(ENode::apply(Sub, &[x, zero]));
        let sum = graph.add(ENode::apply(Add, &[x, delta]));
        let reverse = graph.add(ENode::apply(Add, &[delta, x]));
        let branch = graph.add(ENode::apply(If, &[mask, x, x]));
        let counts = trace.then(|| Arc::get_mut(&mut rank).unwrap().trace());
        if trace {
            rank.bind(&mut graph);
        } else {
            graph.rank_bound_edits(move |edit| {
                let score = rank.order(edit);
                assert!(matches!(score, Disposition::Rank(1)));
                score
            });
        }
        graph.saturate_budgeted(Limits {
            iterations: 1,
            minted: 32,
            applications: Some(FRAME_RULES.len() as u64),
        });
        for (site, value) in [
            (diff, zero),
            (identity, x),
            (sum, y),
            (reverse, y),
            (branch, x),
        ] {
            assert_eq!(graph.find(site), graph.find(value));
        }
        if let Some(counts) = counts {
            let rows = counts.lock().unwrap();
            assert_eq!(rows.len(), FRAME_RULES.len());
            for name in FRAME_RULES {
                assert_eq!(rows[name], [1, 0, 0, 0], "{name}");
            }
        }
    }
}
