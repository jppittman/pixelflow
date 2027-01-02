use super::*;
use crate::ir::{ExprArena, ExprData, Kernel, LatticeShape};
use crate::search::egraph::{
    Budget, EGraph, ExtractionObjective, InputSize, Limits, Optimizer, Rewrite, RewriteAction,
    RootShapes, RuleSet, extract::extract_dag_scoped, extract_dag,
};
use crate::search::math::algebra::Commutative;
use std::sync::Mutex;

fn observed() -> (SearchModel, Arc<Mutex<Vec<Site>>>) {
    let sites = Arc::new(Mutex::new(Vec::new()));
    let log = Arc::clone(&sites);
    let model = SearchModel::default().observe(move |row| {
        assert_eq!(row.columns.len(), row.inputs.len());
        assert_eq!(row.columns.len(), row.weights.len());
        let replay: u128 = row
            .inputs
            .iter()
            .zip(row.weights)
            .map(|(&x, &w)| x * u128::from(w))
            .sum();
        assert_eq!(row.score, replay, "{:?}", row.site);
        log.lock().unwrap().push(row.site);
    });
    (model, sites)
}

#[test]
fn a_guard_pair_is_observable_even_when_equal_rows_cannot_change_the_schedule() {
    let (model, sites) = observed();
    let inputs = guards::Inputs {
        tests: 1,
        gap: 4,
        definitions: 3,
        pressure: 12,
    };
    assert!(!SearchModel::default().consider_guard_joins());
    assert!(model.consider_guard_joins());
    assert!(!model.join_guards(inputs));
    assert_eq!(
        sites.lock().unwrap().as_slice(),
        &[Site::JoinGuards, Site::SeparateGuards]
    );
    let model = model
        .reweighted([
            (("guards.separate", "tests"), 13),
            (("guards.together", "pressure"), 1),
        ])
        .unwrap();
    assert!(model.join_guards(inputs));
    assert!(!model.join_guards(guards::Inputs {
        gap: 5,
        pressure: 15,
        ..inputs
    }));
}

#[test]
fn coefficient_table_round_trips_and_rejects_unknown_or_duplicate_changes() {
    let (model, sites) = observed();
    let original = model.coefficients();
    let tuned: Coefficients = original
        .keys()
        .enumerate()
        .map(|(i, &key)| (key, u32::try_from(i + 1).expect("small configuration")))
        .collect();
    let changed = model
        .reweighted(tuned.clone())
        .expect("valid coefficient table");
    assert_eq!(changed.coefficients(), tuned);
    assert_ne!(model.coefficients(), tuned);
    let restored = changed.reweighted(original.clone()).unwrap();
    assert_eq!(restored.coefficients(), original);
    assert_eq!(restored.exploration, model.exploration);
    assert_eq!(restored.calls, model.calls);
    assert_eq!(restored.traversal, model.traversal);
    assert_eq!(restored.columns, model.columns);
    let limits = Optimizer::production()
        .model(&restored)
        .limits_for(InputSize { classes: 7 });
    assert_eq!(limits.minted, 500);
    assert!(sites.lock().unwrap().contains(&Site::Band("blitz")));

    let valid = (("calls.open", "body_work"), 20);
    assert!(matches!(
        model.reweighted([valid, valid]),
        Err(CoefficientError::Duplicate(..))
    ));
    for wrong in [("calls.missing", "body_work"), ("calls.open", "typo")] {
        let err = model.reweighted([valid, (wrong, 10)]).unwrap_err();
        assert_eq!(
            err,
            CoefficientError::Unknown(wrong.0.into(), wrong.1.into())
        );
    }
    assert_eq!(model.coefficients(), original);
}

#[test]
fn production_tiers_and_hard_caps_are_preserved() {
    let optimizer = Optimizer::production();
    for (classes, iterations, minted) in [
        (0, 20, 500),
        (10, 20, 500),
        (11, 50, 2000),
        (50, 50, 2000),
        (51, 100, 5000),
        (625, 100, 5000),
        (626, 100, 5008),
        (6250, 100, 50000),
        (usize::MAX, 100, 50000),
    ] {
        let limits = optimizer.limits_for(InputSize { classes });
        assert_eq!(
            limits,
            Limits {
                iterations,
                minted,
                applications: Some(40 * minted as u64)
            }
        );
    }
    let mut model = SearchModel::default();
    model.exploration.blitz.loss.fixed = 100;
    model.exploration.rapid.growth = size::Weights {
        fixed: 30,
        classes: 3,
    };
    model.exploration.applications = allowance::Weights {
        fixed: 2,
        classes: 1,
        minted: 7,
    };
    let optimizer = Optimizer::production().model(&model);
    let input = InputSize { classes: 4 };
    assert_eq!(
        optimizer.limits_for(input),
        Limits {
            iterations: 50,
            minted: 42,
            applications: Some(300)
        }
    );
    assert_eq!(
        optimizer
            .budget(Budget::Applications(5))
            .limits_for(input)
            .applications,
        Some(5)
    );
    model.exploration.rapid.growth.fixed = u32::MAX;
    assert_eq!(
        Optimizer::production()
            .model(&model)
            .limits_for(input)
            .minted,
        50_000
    );
    let explicit = Budget::Explicit {
        iterations: 1,
        minted: 3,
        applications: None,
    };
    assert_eq!(
        Optimizer::production()
            .model(&model)
            .budget(explicit)
            .limits_for(input),
        explicit.limits(input)
    );
}

#[test]
fn graph_keys_include_exploration_and_exclude_extraction_and_observers() {
    let key = |m: &SearchModel| Optimizer::production().model(m).saturation_key().unwrap();
    let default = key(SearchModel::production());
    let (mut model, _) = observed();
    model.costs.set_cost(OpKind::Sin, 99);
    model.costs = model.costs.with_unknown_trips(1);
    model.extraction_mut().member.local = 8;
    model.extraction_mut().member.critical_path = 1;
    model.extraction_mut().member_tie.critical_path = 0;
    model.extraction_mut().run_shared.fixed = 3;
    model.extraction_mut().product.work = 0;
    model.traversal.frame.invocations = 7;
    model.columns.search.ready = 6;
    assert_eq!(key(&model), default);
    for change in 0..10 {
        let mut m = model.clone();
        let e = &mut m.exploration;
        match change {
            0 => e.blitz.loss.fixed += 1,
            1 => e.classical.growth.fixed += 1,
            2 => e.applications.classes += 1,
            3 => e.class.without_literal += 1,
            4 => e.scan.distinct += 1,
            5 => e.expansion.calls += 1,
            6 => e.keep_chain.shared += 1,
            7 => e.factor_guard.arms += 1,
            8 => e.binding.swap_right += 1,
            _ => {
                e.priorities.insert(RuleSet::production().ids()[0], 1);
            }
        }
        assert_ne!(key(&m), default);
    }
}

#[test]
fn zero_priority_streams_a_bounded_prefix_until_a_callback_requests_the_batch() {
    let run = |model: &SearchModel, expected_reads| {
        let reads = std::cell::Cell::new(0);
        let inputs = (0..3).inspect(|_| reads.set(reads.get() + 1));
        let first = model
            .evaluator()
            .scan(
                inputs,
                crate::search::egraph::decision::Columns(
                    schedule::COLUMNS,
                    schedule::Weights::ZERO.row(),
                ),
                |&i| {
                    (
                        Site::Ready(Group(i)),
                        schedule::Inputs::default().row(),
                        Default::default(),
                    )
                },
            )
            .next();
        assert_eq!(reads.get(), expected_reads);
        first
    };
    assert_eq!(run(SearchModel::production(), 1), Some(0));
    let observed = SearchModel::default().observe(|row| assert_eq!(row.priority, Some(0)));
    assert_eq!(run(&observed, 3), Some(0));
    let reverse = SearchModel::default().with_scheduler(|batch| {
        assert_eq!(batch.len(), 3);
        vec![2, 1, 0]
    });
    assert_eq!(run(&reverse, 3), Some(2));
}

#[test]
fn replay_of_stock_rows_leaves_the_sweep_and_extraction_unchanged() {
    let run = |model: &SearchModel| {
        let mut opt = Optimizer::production()
            .model(model)
            .rules(RuleSet::new(vec![Commutative::new(OpKind::Add)]));
        let mut graph = opt.egraph();
        let x = graph.add(ENode::Var(0));
        let y = graph.add(ENode::Var(1));
        let sin = graph.add(ENode::apply(OpKind::Sin, &[x]));
        let sum = graph.add(ENode::apply(OpKind::Add, &[sin, y]));
        let result = opt.run(&mut graph, sum);
        (
            result.choices,
            result.cost,
            result.extraction,
            result.stats.applications,
        )
    };
    let (model, sites) = observed();
    let sweeps = Arc::new(Mutex::new(Vec::new()));
    let seen = sweeps.clone();
    let model = model.with_scheduler(move |rows| {
        if matches!(rows[0].site, Site::Rule(_)) {
            assert_eq!(rows.len(), 1);
            let inputs = rule::Inputs::from_row(rows[0].inputs.try_into().expect("rule vector"));
            seen.lock().unwrap().push(inputs);
        }
        rows.iter().map(|row| row.score).collect()
    });
    assert_eq!(run(SearchModel::production()), run(&model));
    let rounds = sweeps.lock().unwrap();
    assert_eq!(rounds[0].applications, 0);
    assert!(rounds[1].applications > 0);
    assert_eq!(
        rounds[0].classes + rounds[0].room,
        rounds[1].classes + rounds[1].room
    );
    let log = sites.lock().unwrap();
    for site in [
        Site::Band("blitz"),
        Site::Growth("blitz"),
        Site::Floor("blitz"),
        Site::Iterations("blitz"),
        Site::Applications("blitz"),
        Site::Own(Some(OpKind::Sin), Variance::X),
        Site::RunShared,
        Site::KeepTree,
        Site::Tree,
        Site::Shared,
    ] {
        assert!(log.contains(&site), "missing {site:?}");
    }
    assert!(log.iter().any(|s| matches!(s, Site::Rule(_))));
    assert!(log.iter().any(|s| matches!(s, Site::PartialRebuild(_))));
    assert!(log.iter().any(|s| matches!(s, Site::Class(..))));
    assert!(log.iter().any(|s| matches!(s, Site::Match(..))));
    assert!(log.iter().any(|s| matches!(s, Site::TreeMember(..))));
    assert!(log.iter().any(|s| matches!(s, Site::SharedMember(..))));
    assert!(log.iter().any(|s| matches!(s, Site::TreeMemberTie(..))));
    assert!(log.iter().any(|s| matches!(s, Site::SharedMemberTie(..))));
}

#[test]
fn template_and_runtime_passes_take_the_same_model() {
    use crate::ir::optimize::{Optimize, Rewritten};
    let mut arena = ExprArena::new();
    let x = arena.push_var(0);
    let root = arena.push_unary(OpKind::Sin, x);
    for tier in [
        crate::search::Saturate::macro_tier(),
        crate::search::Saturate::runtime(LatticeShape::POINT),
    ] {
        let (mut model, log) = observed();
        model.extraction_mut().run_shared.fixed = 2;
        let result = tier.with_search(&model).optimize(&arena, root);
        assert!(matches!(result, Rewritten::Changed(..)));
        let seen = log.lock().unwrap();
        assert!(seen.contains(&Site::Band("blitz")));
        assert!(seen.contains(&Site::KeepTree));
        assert!(!seen.iter().any(|s| matches!(s, Site::SharedMember(..))));
    }
}

#[test]
fn column_search_competes_with_reusing_rows_only_for_a_legal_fold() {
    use crate::search::runtime::RowSearch;
    use core::num::NonZeroU32;
    let shape = LatticeShape::new([64, 32]);
    let fold = Kernel::sum_over(64, |i| Kernel::x().sub(&i.sqrt()));
    let lanes = NonZeroU32::new(4);
    let (mut model, log) = observed();
    model.columns.search.ready = 1;
    let rows = |k: &Kernel, ready: bool| {
        let mut job = RowSearch::new(k.term(), shape).with_search(&model);
        let earlier = ready.then(|| job.extract(None).expect("ordinary rows").term);
        let chosen = job.extract(lanes).expect("legal request");
        if let Some(term) = earlier {
            assert!(Arc::ptr_eq(&term, &chosen.term));
        }
        chosen.product
    };
    assert!(rows(&fold, false).is_some());
    assert!(
        log.lock()
            .unwrap()
            .iter()
            .any(|s| matches!(s, Site::Product(_)))
    );
    log.lock().unwrap().clear();
    assert!(rows(&fold, true).is_none());
    {
        let mut seen = log.lock().unwrap();
        assert!(seen.contains(&Site::SearchColumns) && seen.contains(&Site::OrdinaryRows));
        assert!(!seen.iter().any(|s| matches!(s, Site::Product(_))));
        seen.clear();
    }
    assert!(rows(&Kernel::x().sin(), false).is_none());
    assert!(rows(&fold.by_ref(), false).is_none());
    assert!(!log.lock().unwrap().contains(&Site::SearchColumns));
}

#[test]
fn priorities_reorder_real_matches_without_relaxing_one_application() {
    let rules = RuleSet::new(vec![
        Commutative::new(OpKind::Add),
        Commutative::new(OpKind::Mul),
    ]);
    let run = |model: &SearchModel| {
        let mut opt = Optimizer::production()
            .rules(rules.clone())
            .model(model)
            .budget(Budget::Applications(1));
        let mut g = opt.egraph();
        let a = g.add(ENode::Var(0));
        let b = g.add(ENode::Var(1));
        let sum = g.add(ENode::apply(OpKind::Add, &[a, b]));
        let prod = g.add(ENode::apply(OpKind::Mul, &[a, b]));
        let stats = opt.saturate_term(&mut g);
        assert_eq!(stats.applications, 1);
        (g.nodes(sum).count(), g.nodes(prod).count())
    };
    let mut model = SearchModel::default();
    assert_eq!(run(&model), (2, 1));
    model.exploration.priorities.insert(rules.ids()[0], 8);
    assert_eq!(run(&model), (1, 2));
    model.exploration.priorities.insert(rules.ids()[1], 8);
    assert_eq!(run(&model), (2, 1), "equal scores retain rule order");

    // Supply just a numeric rule schedule. Other batches use their linear scores.
    let model = model.with_scheduler(|batch| {
        if matches!(batch[0].site, Site::Rule(_)) {
            assert_eq!(batch.len(), 2);
            assert_eq!(batch[0].columns, rule::COLUMNS);
            return vec![1, 0];
        }
        batch.iter().map(|row| row.score).collect()
    });
    assert_eq!(run(&model), (1, 2));
    assert!(
        Optimizer::production()
            .model(&model)
            .saturation_key()
            .is_none()
    );
}

/// a*b + a*b*c has legal factorizations b*(a+a*c) and a*(b+b*c).
/// The former uses a swapped port of the first product pair.
fn two_factors(opt: &Optimizer) -> (crate::search::egraph::Saturation, EClassId, [EClassId; 2]) {
    let mut g = opt.egraph();
    let [a, b, c] = [0, 1, 2].map(|i| g.add(ENode::Var(i)));
    let mul = |x, y| ENode::apply(OpKind::Mul, &[x, y]);
    let ab = g.add(mul(a, b));
    let ac = g.add(mul(a, c));
    let bc = g.add(mul(b, c));
    let first = g.add(mul(b, ac));
    let second = g.add(mul(a, bc));
    let rhs = g.union(first, second);
    g.rebuild();
    let root = g.add(ENode::apply(OpKind::Add, &[ab, rhs]));
    (g, root, [b, a])
}

#[test]
fn binding_matrix_changes_the_committed_factor_at_one_application() {
    use crate::search::egraph::policy::{Candidate, Decision, Policy, SearchContext};
    use crate::search::math::algebra::Factor;
    struct Inspect;
    impl Policy for Inspect {
        fn evaluate(&self, _: SearchContext, candidates: &[Candidate<'_>]) -> Vec<Decision> {
            assert_eq!(candidates.len(), 1);
            let app = candidates[0].applications().next().expect("factor preview");
            let crate::search::egraph::policy::Change::Delta { created, .. } = app.change else {
                panic!("expected a concrete factor preview");
            };
            assert_eq!(created.last().expect("product").op, Some(OpKind::Mul));
            vec![Decision::Explore(1.0)]
        }
    }
    let rules = RuleSet::new(vec![Factor::new(OpKind::Add, OpKind::Mul)]);
    let run = |model: &SearchModel, guide: Option<Box<dyn Policy>>, winner: usize| {
        let mut opt = Optimizer::production()
            .rules(rules.clone())
            .model(model)
            .guide(guide)
            .budget(Budget::Applications(1));
        let (mut g, root, common) = two_factors(&opt);
        let stats = opt.saturate_term(&mut g);
        assert_eq!(stats.applications, 1);
        let factors: Vec<_> = g
            .nodes(root)
            .filter(|n| n.op() == Some(OpKind::Mul))
            .map(|n| g.find(n.children_slice()[0]))
            .collect();
        assert_eq!(factors, [common[winner]]);
    };
    let rows = Arc::new(Mutex::new(Vec::new()));
    let log = rows.clone();
    let base = SearchModel::default().observe(move |row| {
        if let Site::RewriteBinding(_, _, tag, ordinal) = row.site {
            assert_eq!(row.site.row(), "exploration.binding");
            assert_eq!(row.columns, binding::COLUMNS);
            log.lock()
                .unwrap()
                .push((tag, ordinal, row.inputs.to_vec(), row.score));
        }
    });
    let ordered = base
        .reweighted([(("exploration.binding", "swap_left"), 3)])
        .expect("registered binding row");
    run(&ordered, None, 1);
    {
        let seen = rows.lock().unwrap();
        assert_eq!(seen.len(), 2);
        let tag = seen[0].0;
        assert_eq!(seen[0], (tag, 0, vec![0, 0, 0, 0, 1, 0, 0, 2, 1], 3));
        assert_eq!(seen[1], (tag, 1, vec![0, 1, 1, 0, 0, 0, 0, 2, 0], 0));
    }
    run(&base, None, 0);
    run(&ordered, Some(Box::new(Inspect)), 1);
    // The learned binding hook chooses from actual matches, before commit.
    // Replay the same two keys with a learned one-bit discriminator.
    let keys = Arc::new(Mutex::new(Vec::new()));
    let captured = keys.clone();
    let probe = SearchModel::default().with_binding_rank(move |row, key| {
        captured.lock().unwrap().push(key);
        row.score
    });
    run(&probe, None, 0);
    let [a, b]: [u64; 2] = keys.lock().unwrap().clone().try_into().unwrap();
    assert_ne!(a, b);
    let bit = (a ^ b).trailing_zeros();
    let head =
        SearchModel::default().with_binding_rank(move |_, key| u128::from(((key ^ b) >> bit) & 1));
    run(&head, None, 1);
    // No observer. Either coefficient can decide the trade-off. A tie
    // at nonzero cost must still keep the first binding.
    for (priority, winner) in [(1, 1), (3, 0), (4, 0)] {
        let tuned = SearchModel::default()
            .reweighted([
                (("exploration.binding", "swap_left"), 3),
                (("exploration.binding", "right_member"), priority),
            ])
            .expect("valid binding prices");
        run(&tuned, None, winner);
    }
}

#[cfg(feature = "native-api")]
#[test]
fn projected_factor_preview_and_manual_commit_use_the_same_schedule() {
    let (rules, audit) = RuleSet::checked_runtime_matrices();
    let mut model = SearchModel::default();
    model.exploration.binding.swap_left = 1;
    let opt = Optimizer::production().rules(rules).model(&model);
    let (mut g, root, [_, ordered]) = two_factors(&opt);
    let target = g
        .find_rewrite_matches()
        .into_iter()
        .find(|t| t.class_id == root && g.rules().rule(t.rule_idx).name() == "factor")
        .expect("factor target");
    let preview = g
        .preview_predicted_rewrite(&target)
        .expect("factor preview");
    assert_eq!(
        preview.minted.last().expect("product").children_slice()[0],
        ordered
    );
    assert!(g.apply_single_rule(target.rule_idx, target.class_id, target.tag));
    assert_eq!(g.application_count(), 1);
    assert!(
        g.nodes(root)
            .any(|n| n.op() == Some(OpKind::Mul) && n.children_slice()[0] == ordered)
    );
    let row = audit
        .counts()
        .find(|r| r.rule == "factor")
        .expect("audited factor");
    assert_eq!(
        row.ordered, 2,
        "both the preview and the commit must use the ordered binding"
    );
}

// A read-only matcher makes the visitation order visible without touching
// the class contents or inventing a new equality.
struct Record(Arc<Mutex<Vec<(EClassId, OpKind)>>>);
impl Rewrite for Record {
    fn name(&self) -> &str {
        "record-visits"
    }
    fn root_shapes(&self) -> RootShapes {
        RootShapes::kinds(&[OpKind::Add, OpKind::Mul])
    }
    fn apply(&self, _: &EGraph, id: EClassId, node: &ENode) -> Option<RewriteAction> {
        self.0.lock().unwrap().push((id, node.op().unwrap()));
        None
    }
}

#[test]
fn expression_features_order_classes_and_members_independently() {
    let run = |model: &SearchModel| {
        let visits = Arc::new(Mutex::new(Vec::new()));
        let mut opt = Optimizer::production()
            .rules(RuleSet::new(vec![Box::new(Record(Arc::clone(&visits)))]))
            .model(model);
        let mut g = opt.egraph();
        let x = g.add(ENode::Var(0));
        let two = g.add(ENode::constant(2.0));
        let mul = g.add(ENode::apply(OpKind::Mul, &[x, two]));
        let sum = g.add(ENode::apply(OpKind::Add, &[x, x]));
        let both = g.union(mul, sum);
        let other = g.add(ENode::apply(OpKind::Add, &[x, two]));
        g.rebuild();
        let stats = opt.saturate_term(&mut g);
        assert_eq!(stats.applications, 0);
        let order = visits.lock().unwrap().clone();
        (both, other, order)
    };
    let mut model = SearchModel::default();
    let (both, other, first) = run(&model);
    assert_eq!(
        first,
        [
            (both, OpKind::Mul),
            (both, OpKind::Add),
            (other, OpKind::Add)
        ]
    );
    model.exploration.class.members = 1;
    assert_eq!(run(&model).2, [first[2], first[0], first[1]]);
    model.exploration.class.members = 0;
    model.exploration.scan.distinct = 1;
    assert_eq!(run(&model).2, [first[1], first[0], first[2]]);
    model.exploration.class.members = 1;
    assert_eq!(
        run(&model).2,
        [
            (other, OpKind::Add),
            (both, OpKind::Add),
            (both, OpKind::Mul)
        ]
    );
}

#[test]
fn member_rank_changes_the_witness_without_becoming_its_price() {
    let mut g = EGraph::new();
    let x = g.add(ENode::Var(0));
    let two = g.add(ENode::constant(2.0));
    let mul = g.add(ENode::apply(OpKind::Mul, &[x, two]));
    let sum = g.add(ENode::apply(OpKind::Add, &[x, x]));
    let root = g.union(mul, sum);
    g.rebuild();
    let mut m = SearchModel::default();
    m.costs.set_cost(OpKind::Mul, 2);
    m.costs.set_cost(OpKind::Add, 3);
    let run = |m: &SearchModel| {
        let term = extract_dag(&g, root, &m.costs);
        let (a, r) = term.to_arena(g.as_frozen());
        let ExprData::Op(op) = *a.at(r) else {
            panic!("expected arithmetic")
        };
        (op, term.cost().dag)
    };
    assert_eq!(run(&m), (OpKind::Mul, 2));
    m.extraction_mut().member.dependencies = 2;
    assert_eq!(run(&m), (OpKind::Add, 3));
    m.extraction_mut().node.x = 5;
    assert_eq!(run(&m), (OpKind::Mul, 10));
    m.extraction_mut().run_shared.fixed = 2;
    let only = extract_dag(&g, root, &m.costs);
    assert_eq!(only.report.objective, ExtractionObjective::TreeOnly);
    assert!(only.report.shared_pass.is_none());
    m.extraction_mut().keep_tree.fixed = 2;
    assert!(extract_dag(&g, root, &m.costs).report.shared_pass.is_some());
}

#[test]
fn path_breaks_work_ties_only_when_the_matrix_requests_it() {
    let mut g = EGraph::new();
    let [a, b, c, d] = [0, 1, 2, 3].map(|i| g.add(ENode::Var(i)));
    let ab = g.add(ENode::apply(OpKind::Add, &[a, b]));
    let abc = g.add(ENode::apply(OpKind::Add, &[ab, c]));
    let serial = g.add(ENode::apply(OpKind::Add, &[abc, d]));
    let cd = g.add(ENode::apply(OpKind::Add, &[c, d]));
    let balanced = g.add(ENode::apply(OpKind::Add, &[ab, cd]));
    let root = g.union(serial, balanced);
    let parent = g.add(ENode::apply(OpKind::Abs, &[root]));
    g.rebuild();

    let (mut stock, _) = observed();
    stock.costs.set_cost(OpKind::Add, 4);
    stock.costs.set_cost(OpKind::Abs, 1);
    let check = |m: &SearchModel, expected_path, expected: [member::Key; 2]| {
        let dag = extract_dag(&g, parent, &m.costs);
        assert_eq!((dag.total_cost, dag.dag_cost), (13, 13));
        assert_eq!(dag.critical_path, expected_path);
        let expected_choice = usize::from(expected[1] < expected[0]);
        assert_eq!(dag.choices[root.index()], Some(expected_choice));
        #[cfg(feature = "provenance-journal")]
        {
            let report =
                crate::search::egraph::witness::trace(&g, parent, &m.costs, LatticeShape::POINT);
            for pass in [report.tree, report.shared.expect("shared pass")] {
                assert_eq!(pass.table.key_of(root, 0), Some(expected[0]));
                assert_eq!(pass.table.key_of(root, 1), Some(expected[1]));
                assert_eq!(pass.table.is_tie(root), expected[0] == expected[1]);
                assert_eq!(pass.choices[root.index()], Some(expected_choice));
                assert_eq!(pass.cost.critical_path, expected_path);
            }
        }
    };
    check(&stock, 9, [[12, 12], [12, 8]]);
    // With both scores tied the earlier, serial witness survives.
    let tie = stock
        .reweighted([(("costs.extraction.member_tie", "critical_path"), 0)])
        .unwrap();
    check(&tie, 13, [[12, 0], [12, 0]]);
    // Moving path into the primary score changes the witness. Its
    // weighted score never becomes the work or latency of its parent.
    let primary = tie
        .reweighted([(("costs.extraction.member", "critical_path"), 7)])
        .unwrap();
    check(&primary, 9, [[96, 0], [68, 0]]);
}

#[test]
fn both_member_bounds_use_the_configured_rows() {
    let mut m = SearchModel::default();
    let e = m.extraction_mut();
    assert_eq!(e.member_floor(13, 9), [13, 9]);
    e.member = member::Weights {
        critical_path: 3,
        local: 99,
        ..member::Weights::ZERO
    };
    e.member_tie = member::Weights {
        work: 5,
        dependencies: 91,
        ..member::Weights::ZERO
    };
    // A child's local work and dependencies are not lower bounds for its parent.
    assert_eq!(e.member_floor(13, 9), [27, 65]);
}

#[test]
fn guards_and_variance_are_repriced_in_both_passes_and_on_output() {
    let mut g = EGraph::new();
    let x = g.add(ENode::Var(0));
    let y = g.add(ENode::Var(1));
    let one = g.add(ENode::constant(1.0));
    let mask = g.add(ENode::apply(OpKind::Lt, &[x, one]));
    let yes = g.add(ENode::apply(OpKind::Sin, &[x]));
    let no = g.add(ENode::apply(OpKind::Cos, &[y]));
    let root = g.add(ENode::apply(OpKind::If, &[mask, yes, no]));
    g.rebuild();
    let mut m = SearchModel::default();
    let shape = LatticeShape::new([3, 5]);
    m.costs.set_cost(OpKind::Lt, 1);
    m.costs.set_cost(OpKind::If, 2);
    m.costs.set_cost(OpKind::Sin, 3);
    m.costs.set_cost(OpKind::Cos, 4);
    m.extraction_mut().node.x = 2;
    m.extraction_mut().node.y = 3;
    let measure = |m: &SearchModel| {
        let dag = extract_dag_scoped(&g, root, &m.costs, shape);
        let price = dag.cost();
        assert_eq!(price.tree, price.dag);
        assert_eq!(dag.report.audit.claimed, price.tree);
        price.dag
    };
    // This traversal walks X inside every row. X-only work runs 15
    // times while Y-only work runs 5 times. Factoring X into a table
    // would give a different schedule and different frequencies.
    assert_eq!(measure(&m), 30 + 30 + (90 + 60) / 2);
    m.extraction_mut().guard.extra = 1;
    assert_eq!(measure(&m), 30 + 30 + 90 + 60);
}

#[test]
fn named_calls_share_the_same_observer() {
    let (m, sites) = observed();
    let body = Kernel::x().add(&Kernel::y());
    let call = body.by_ref().sub(&body);
    let _result =
        crate::search::runtime::optimize_runtime_with_search(call.term(), LatticeShape::POINT, &m)
            .unwrap();
    let log = sites.lock().unwrap();
    for site in [
        Site::Call("open"),
        Site::Call("hold"),
        Site::Expansion(0),
        Site::Tree,
    ] {
        assert!(log.contains(&site), "missing {site:?}");
    }
}

#[test]
fn admission_priorities_keep_marginal_budget_checks_hard() {
    let mut a = ExprArena::new();
    let x = a.push_var(0);
    let s = a.push_unary(OpKind::Sin, x);
    let larger = a.push_unary(OpKind::Sin, s);
    let tiny = a.push_unary(OpKind::Abs, x);
    let choose = |m: &SearchModel| {
        let mut offered = vec![(a.at(x), a.at(larger)), (a.at(x), a.at(tiny))];
        crate::search::egraph::budget_expansions(a.term(x), &mut offered, m, |n| n + 2);
        assert_eq!(offered.len(), 1);
        a.id_of(offered[0].1)
    };
    let mut m = SearchModel::default();
    assert_eq!(choose(&m), tiny);
    m.exploration.expansion = expansion::Weights::ZERO;
    assert_eq!(choose(&m), larger);
}

#[test]
fn changing_the_final_objective_recompares_settled_terms() {
    // Tree sees the sine twice on addition. The shared pass pays it once.
    let mut graph = EGraph::new();
    let x = graph.add(ENode::Var(0));
    let sin = graph.add(ENode::apply(OpKind::Sin, &[x]));
    let two = graph.add(ENode::constant(2.));
    let add = graph.add(ENode::apply(OpKind::Add, &[sin, sin]));
    let mul = graph.add(ENode::apply(OpKind::Mul, &[sin, two]));
    let root = graph.union(add, mul);
    graph.rebuild();
    let mut costs = CostModel::default();
    costs.set_cost(OpKind::Sin, 10);
    costs.set_cost(OpKind::Add, 2);
    costs.set_cost(OpKind::Mul, 3);
    let shared = extract_dag(&graph, root, &costs);
    assert_eq!(shared.report.objective, ExtractionObjective::Shared);
    assert_eq!((shared.cost().tree, shared.cost().dag), (22, 12));
    costs.extraction.choice = choice::Weights {
        tree: 1,
        ..choice::Weights::ZERO
    };
    let tree = extract_dag(&graph, root, &costs);
    assert_eq!(tree.report.objective, ExtractionObjective::TreeCheaper);
    assert_eq!((tree.cost().tree, tree.cost().dag), (13, 13));
    costs.extraction.choice = choice::Weights::ZERO;
    let tie = extract_dag(&graph, root, &costs);
    assert_eq!(tie.choices, tree.choices, "ties keep the tree arm");
}

#[test]
fn runtime_reuses_a_graph_on_repricing_and_resaturates_for_a_new_policy() {
    use crate::search::runtime::optimize_runtime_with_search;
    let (mut model, log) = observed();
    // Own a distinct exploration key even when other tests warm the cache.
    model.exploration.applications.fixed = 831;
    let k = Kernel::x().sin().add(&Kernel::constant(718.125));
    let run = |model: &SearchModel| {
        log.lock().unwrap().clear();
        let _result = optimize_runtime_with_search(k.term(), LatticeShape::POINT, model).unwrap();
        let rows = log.lock().unwrap();
        assert!(rows.contains(&Site::Tree));
        rows.iter().any(|site| matches!(site, Site::Rule(_)))
    };
    assert!(run(&model), "cold graph");
    model.extraction_mut().member_tie.critical_path = 0;
    assert!(!run(&model), "a new tie policy must reuse the graph");
    model.costs.set_cost(OpKind::Sin, 123);
    model.extraction_mut().guard.extra = 1;
    model.extraction_mut().choice.tree = 2;
    assert!(!run(&model), "extraction-only changes must reuse the graph");
    model.exploration.applications.fixed += 1;
    assert!(run(&model), "a different allowance changes the graph key");
}

#[test]
fn cache_observations_include_setup_and_dominated_reuse() {
    use crate::search::runtime::tiles::cache_cost::Inputs;
    let (mut model, log) = observed();
    assert!(model.prefers_reuse(4, 0, || 6));
    assert_eq!(
        &*log.lock().unwrap(),
        &[Site::Call("materialize"), Site::Call("reuse")]
    );
    log.lock().unwrap().clear();
    model.calls.materialize.setup = 3;
    let inputs = Inputs {
        setup: 5,
        ..Inputs::plane(6, 4)
    };
    assert_eq!(model.materialization_cost(inputs), 2 + 4 + 16 + 3 * 5);
    assert!(model.prefers_reuse(4, 1, || 6));
    let rows = log.lock().unwrap();
    assert!(rows.contains(&Site::Call("materialize")));
    assert!(rows.contains(&Site::Call("reuse")));
}

#[test]
fn dynamic_trip_rows_preserve_full_width_and_never_price_an_exact_range() {
    use crate::ir::fold::{Binder, Bound, Fold, FoldHeader};
    use crate::search::egraph::CostFunction;
    let fold = Fold::new(Binder::from_slot(0).unwrap(), Binder::from_slot(1).unwrap());
    let range = |lo, hi| FoldHeader::new(fold, lo, hi);
    let exact = range(Bound::Lit(5), Bound::Lit(14));
    let from_zero = range(Bound::Lit(0), Bound::Value(()));
    let to_n = range(Bound::Value(()), Bound::Lit(24));
    let dynamic = range(Bound::Value(()), Bound::Value(()));
    let (mut model, log) = observed();
    model.costs = model.costs.with_unknown_trips(u64::MAX);
    assert_eq!(model.costs.trips(exact), 9);
    assert!(log.lock().unwrap().is_empty());
    assert_eq!(model.costs.trips(from_zero), u64::MAX);
    model.extraction_mut().trips = trips::Weights {
        known_start: 3,
        end: 1,
        both_dynamic: 11,
        ..trips::Weights::ZERO
    };
    assert_eq!(model.costs.trips(from_zero), 3);
    assert_eq!(model.costs.trips(to_n), 24);
    assert_eq!(model.costs.trips(dynamic), 11);
    assert_eq!(model.costs.trips(exact), 9);
    assert_eq!(*log.lock().unwrap(), [Site::Trips; 4]);
}

#[test]
fn exact_induction_uses_replayable_prices_with_sample_ties() {
    let (model, events) = observed();
    let mut work = induction::Inputs {
        setup: 1,
        trips: 64,
        samples: 64,
        addresses: 0,
    };
    assert!(!model.index_counter(work));
    let tuned = model
        .reweighted([
            (("induction.sample", "addresses"), 1),
            (("induction.index", "setup"), 2),
        ])
        .unwrap();
    assert!(!tuned.index_counter(work));
    work.addresses = 64;
    assert!(tuned.index_counter(work));
    assert_eq!(
        &*events.lock().unwrap(),
        &[Site::SampleCounter, Site::IndexCounter].repeat(3)
    );
}

#[test]
fn binding_row_can_prefer_a_reusable_fma_on_the_right() {
    use crate::search::math::fusion::FmaFusion;
    let run = |weights: binding::Weights, expected: usize| {
        let mut model = SearchModel::default();
        model.exploration.binding = weights;
        let mut opt = Optimizer::production()
            .rules(RuleSet::new(vec![FmaFusion::new()]))
            .model(&model)
            .budget(Budget::Applications(1));
        let mut graph = opt.egraph();
        let [a, b, c, d] = [0, 1, 2, 3].map(|i| graph.add(ENode::Var(i)));
        let ab = graph.add(ENode::apply(OpKind::Mul, &[a, b]));
        let cd = graph.add(ENode::apply(OpKind::Mul, &[c, d]));
        let add = graph.add(ENode::apply(OpKind::Add, &[ab, cd]));
        let fmas = [
            ENode::apply(OpKind::MulAdd, &[a, b, cd]),
            ENode::apply(OpKind::MulAdd, &[c, d, ab]),
        ];
        graph.add(fmas[1]);
        let before = graph.num_classes();
        let stats = opt.saturate_term(&mut graph);
        assert_eq!(stats.applications, 1);
        assert_eq!(graph.num_classes() - before, usize::from(expected == 0));
        assert!(graph.nodes(add).any(|n| n == &fmas[expected]));
        assert!(!graph.nodes(add).any(|n| n == &fmas[1 - expected]));
    };
    run(binding::Weights::ZERO, 0);
    run(
        binding::Weights {
            ordered: 1,
            ..binding::Weights::ZERO
        },
        1,
    );
    run(
        binding::Weights {
            minted: 1,
            ..binding::Weights::ZERO
        },
        1,
    );
    run(
        binding::Weights {
            minted: 1,
            swap_root: 2,
            ..binding::Weights::ZERO
        },
        0,
    );
}

#[test]
fn shared_visit_order_selects_which_sine_to_reuse_without_buying_a_cycle() {
    // a = sin(x), b = sin(-x). Each can use the other's negation,
    // including subtraction from -0. Taking both rewrites would recurse.
    let mut graph = EGraph::new();
    let x = graph.add(ENode::Var(0));
    let neg_x = graph.add(ENode::apply(OpKind::Neg, &[x]));
    let a = graph.add(ENode::apply(OpKind::Sin, &[x]));
    let b = graph.add(ENode::apply(OpKind::Sin, &[neg_x]));
    let minus_b = graph.add(ENode::apply(OpKind::Neg, &[b]));
    let minus_a = graph.add(ENode::apply(OpKind::Neg, &[a]));
    let zero = graph.add(ENode::constant(-0.0));
    let subtract_b = graph.add(ENode::apply(OpKind::Sub, &[zero, b]));
    graph.union(a, minus_b);
    graph.union(a, subtract_b);
    graph.union(b, minus_a);
    let root = graph.add(ENode::apply(OpKind::Mul, &[a, b]));
    graph.rebuild();

    let run = |mut model: SearchModel| {
        for (op, cost) in [
            (OpKind::Sin, 20),
            (OpKind::Neg, 1),
            (OpKind::Sub, 1),
            (OpKind::Mul, 1),
        ] {
            model.costs.set_cost(op, cost);
        }
        let chosen = extract_dag(&graph, root, &model.costs);
        assert_eq!(chosen.report.objective, ExtractionObjective::Shared);
        let pick = |id| {
            let class = graph.find(id);
            let index = chosen.choices[class.index()].expect("both factors are used");
            graph
                .nodes(class)
                .nth(index)
                .expect("chosen factor")
                .op()
                .expect("operation")
        };
        (pick(a), pick(b), chosen.dag_cost)
    };
    let (stock, log) = observed();
    let expected = (OpKind::Sin, OpKind::Neg, 22);
    assert_eq!(run(SearchModel::default()), expected);
    // The full priority batches must select the same member in each side
    // of this cyclic component as the incremental heap and stock retries.
    let replay =
        SearchModel::default().with_scheduler(|rows| rows.iter().map(|row| row.score).collect());
    assert_eq!(run(replay), expected);
    assert_eq!(run(stock.clone()), expected);
    let forward = stock
        .reweighted([(("costs.extraction.root_visit", "remaining"), 1)])
        .unwrap();
    assert_eq!(run(forward.clone()), (OpKind::Neg, OpKind::Sin, 23));
    let last = forward
        .reweighted([(("costs.extraction.root_alternative", "remaining"), 1)])
        .unwrap();
    assert_eq!(run(last), (OpKind::Sub, OpKind::Sin, 23));

    let log = log.lock().unwrap();
    for site in [
        Site::ComponentVisit(Group::of(a)),
        Site::ComponentAlternative(Group::of(a), 1),
        Site::RootVisit(Group::of(a)),
        Site::RootAlternative(Group::of(a), 2),
    ] {
        assert!(log.contains(&site), "missing {site:?}");
    }
}

#[test]
fn component_order_reverses_which_late_guard_wins() {
    // A = |x|, B = |-x|. Each guard can share the opposite magnitude,
    // but only after the two (slightly dearer) maxima have settled.
    let mut graph = EGraph::new();
    let x = graph.add(ENode::Var(0));
    let nx = graph.add(ENode::apply(OpKind::Neg, &[x]));
    let zero = graph.add(ENode::constant(0.0));
    let lt = graph.add(ENode::apply(OpKind::Lt, &[x, zero]));
    let gt = graph.add(ENode::apply(OpKind::Gt, &[x, zero]));
    let a = graph.add(ENode::apply(OpKind::Abs, &[x]));
    let b = graph.add(ENode::apply(OpKind::Abs, &[nx]));
    let c = graph.add(ENode::apply(OpKind::Max, &[b, zero]));
    let d = graph.add(ENode::apply(OpKind::Max, &[a, zero]));
    let via_b = graph.add(ENode::apply(OpKind::If, &[lt, c, x]));
    let via_a = graph.add(ENode::apply(OpKind::If, &[gt, d, nx]));
    let ge = graph.add(ENode::apply(OpKind::Ge, &[x, zero]));
    let swapped = graph.add(ENode::apply(OpKind::If, &[ge, x, c]));
    graph.union(a, via_b);
    graph.union(a, swapped);
    graph.union(b, via_a);
    let root = graph.add(ENode::apply(OpKind::Add, &[a, b]));
    graph.rebuild();

    let (mut stock, _) = observed();
    for (op, cost) in [
        (OpKind::Abs, 60),
        (OpKind::Max, 3),
        (OpKind::Neg, 1),
        (OpKind::Lt, 1),
        (OpKind::Gt, 1),
        (OpKind::Ge, 1),
        (OpKind::If, 1),
    ] {
        stock.costs.set_cost(op, cost);
    }
    // Isolate component refinement from the later root sweep.
    stock.extraction_mut().run_shared.fixed = 2;
    let run = |model: &SearchModel| {
        let chosen = extract_dag(&graph, root, &model.costs);
        assert_eq!(chosen.report.objective, ExtractionObjective::TreeOnly);
        [a, b].map(|class| chosen.choices[graph.find(class).index()].expect("chosen magnitude"))
    };
    assert_eq!(run(&stock), [1, 0]);
    let reverse = stock
        .reweighted([(("costs.extraction.component_visit", "remaining"), 1)])
        .unwrap();
    assert_eq!(run(&reverse), [0, 1]);
    let swapped = stock
        .reweighted([(("costs.extraction.component_alternative", "remaining"), 1)])
        .unwrap();
    assert_eq!(run(&swapped), [2, 0]);
}

#[test]
fn ordered_probe_changes_the_committed_expression_with_equal_op_counts() {
    let mut g = EGraph::new();
    let x = g.add(ENode::Var(0));
    let y = g.add(ENode::Var(1));
    let a = g.add(ENode::apply(OpKind::Add, &[x, y]));
    let b = g.add(ENode::apply(OpKind::Add, &[y, x]));
    let root = g.union(a, b);
    g.rebuild();
    let first = |preferred| {
        let mut m = SearchModel::default().with_focus(move |scope, at| {
            if scope != "extract"
                || at(&[]) != Some(0x100 + u64::from(OpKind::Add.marshal().to_bytes()[0]))
            {
                return vec![];
            }
            let cost = if at(&[0]) == Some(preferred) { 1 } else { 100 };
            vec![(("costs.extraction.node", "xy"), cost)]
        });
        m.costs.set_cost(OpKind::Add, 1);
        let dag = extract_dag(&g, root, &m.costs);
        let (arena, id) = dag.to_arena(g.as_frozen());
        focus::token(arena.term(id), &[0])
    };
    assert_eq!(first(0x300), Some(0x300));
    assert_eq!(first(0x301), Some(0x301));
}

#[test]
fn node_token_encodes_every_enode_variant_and_matches_ir_tokens() {
    use crate::ir::{
        Binder, Bound, Fold, KernelStore, Lit, ShiftCount,
        arena::{Axis, BufferDecl, BufferIdentity, UniformDecl, UniformIdentity},
    };
    use crate::search::egraph::{Operands, ShiftDirection};

    let c0 = EClassId::from_index(0);
    let c1 = EClassId::from_index(1);
    let binder = Binder::from_slot(0).expect("binder");
    let acc = Binder::from_slot(1).expect("acc");
    let fold = Fold::new(binder, acc);
    let count = ShiftCount::from_literal(3.0).expect("shift count");
    let uniform_decl = UniformDecl {
        id: UniformIdentity::mint(),
        default: Some(1.0),
    };
    let buffer_decl = BufferDecl {
        id: BufferIdentity::mint(),
        width: 4,
        height: 4,
    };
    let kernel_ref = KernelStore::intern(&Kernel::x());
    let kernel_key = kernel_ref.key();

    let op_byte = |op: OpKind| u64::from(op.marshal().to_bytes()[0]);

    // Exhaustive check of all ENode variants (including all 3 Lit arms and both shift directions).
    let cases: &[(ENode, u64)] = &[
        (
            ENode::apply(OpKind::Add, &[c0, c1]),
            0x100 + op_byte(OpKind::Add),
        ),
        (
            ENode::Shift {
                direction: ShiftDirection::Left,
                count,
                operand: c0,
            },
            0x100 + op_byte(OpKind::Shl),
        ),
        (
            ENode::Shift {
                direction: ShiftDirection::Right,
                count,
                operand: c0,
            },
            0x100 + op_byte(OpKind::Shr),
        ),
        (
            ENode::Derivative {
                axis: Axis::X,
                operand: c0,
            },
            0x100 + op_byte(OpKind::Dwrt),
        ),
        (
            ENode::fold(fold, [Bound::Lit(0), Bound::Lit(4)], [c0, c0]),
            0x200,
        ),
        (ENode::Var(0), 0x300),
        (ENode::Var(5), 0x305),
        (ENode::Const(Lit::Real(1.5)), 1),
        (ENode::Const(Lit::Int(7)), 2),
        (ENode::Const(Lit::Mask(true)), 3),
        (ENode::Uniform(uniform_decl), 4),
        (ENode::Buffer(buffer_decl), 5),
        (ENode::Ref { key: kernel_key }, 6),
        (ENode::Param(2), 8),
        (
            ENode::Partition {
                width: 8,
                demand: 4,
                radix: 2,
                inner: None,
            },
            9,
        ),
        (ENode::Extent(0), 10),
        (
            ENode::Collect {
                axis: 0,
                block: 4,
                children: [c0, c1],
            },
            11,
        ),
        (
            ENode::At {
                offset: 1,
                body: c0,
            },
            12,
        ),
        (ENode::Pair([c0, c1]), 13),
        (
            ENode::Lift {
                op: OpKind::Mul,
                children: Operands::new(OpKind::Mul, &[c0, c1]),
            },
            0x400 + op_byte(OpKind::Mul),
        ),
    ];
    for (node, expected) in cases {
        assert_eq!(focus::node_token(node), *expected, "{node:?}");
    }

    // Parity between focus::node_token and focus::token on all shared ExprData variants.
    let mut arena = ExprArena::new();
    let ax = arena.push_var(0);
    let ay = arena.push_var(1);
    let a_add = arena.push_binary(OpKind::Add, ax, ay);
    let a_three = arena.push_lit(Lit::Real(3.0));
    let a_bits = arena.push_unary(OpKind::Bits, ax);
    let a_shl = arena.push_binary(OpKind::Shl, a_bits, a_three);
    let a_shr = arena.push_binary(OpKind::Shr, a_bits, a_three);
    let a_axis = arena.push_lit(Lit::Real(0.0));
    let a_dwrt = arena.push_binary(OpKind::Dwrt, ax, a_axis);
    let a_reduce = arena.push_fold(fold, [Bound::Lit(0), Bound::Lit(4)], [ax, ax]);
    let a_var = arena.push_var(5);
    let a_real = arena.push_lit(Lit::Real(1.5));
    let a_int = arena.push_lit(Lit::Int(7));
    let a_mask = arena.push_lit(Lit::Mask(true));
    let u_id = arena.declare_uniform(uniform_decl);
    let a_uniform = arena.push_uniform(u_id);
    let b_id = arena.declare_buffer(buffer_decl);
    let a_buffer = arena.push_buffer(b_id);
    let a_ref = arena.push_ref(kernel_ref);
    let a_param = arena.push_param(2);

    let shared_pairs: &[(ENode, crate::ir::ExprId)] = &[
        (ENode::apply(OpKind::Add, &[c0, c1]), a_add),
        (
            ENode::Shift {
                direction: ShiftDirection::Left,
                count,
                operand: c0,
            },
            a_shl,
        ),
        (
            ENode::Shift {
                direction: ShiftDirection::Right,
                count,
                operand: c0,
            },
            a_shr,
        ),
        (
            ENode::Derivative {
                axis: Axis::X,
                operand: c0,
            },
            a_dwrt,
        ),
        (
            ENode::fold(fold, [Bound::Lit(0), Bound::Lit(4)], [c0, c0]),
            a_reduce,
        ),
        (ENode::Var(5), a_var),
        (ENode::Const(Lit::Real(1.5)), a_real),
        (ENode::Const(Lit::Int(7)), a_int),
        (ENode::Const(Lit::Mask(true)), a_mask),
        (ENode::Uniform(uniform_decl), a_uniform),
        (ENode::Buffer(buffer_decl), a_buffer),
        (ENode::Ref { key: kernel_key }, a_ref),
        (ENode::Param(2), a_param),
    ];
    for (node, expr_id) in shared_pairs {
        assert_eq!(
            Some(focus::node_token(node)),
            focus::token(arena.term(*expr_id), &[]),
            "parity mismatch for {node:?}"
        );
    }
}

#[test]
#[should_panic(expected = "cannot alter fixed budget row")]
fn direct_attention_may_observe_but_never_change_the_application_budget() {
    let model =
        SearchModel::default().with_focus(|_, _| vec![(("exploration.applications", "fixed"), 0)]);
    drop(model.focused("budget", Kernel::x().term()));
}

#[test]
fn local_peel_prices_choose_between_ordered_bodies_with_one_application() {
    use crate::ir::{Binder, Bound, Fold};
    use crate::search::egraph::PeelFold;

    // Both folds have identical operation counts, bounds, and static prices.
    // Only the position of x in the body distinguishes the two candidates.
    let run = |port: u16| {
        let model = SearchModel::default().with_focus(move |scope, at| {
            if scope != "peel" {
                return vec![];
            }
            assert_eq!(at(&[]), Some(0x200));
            assert_eq!(
                at(&[1]),
                Some(0x100 + u64::from(OpKind::Add.marshal().to_bytes()[0]))
            );
            assert_eq!(
                at(&[1, 1]),
                Some(0x100 + u64::from(OpKind::Sub.marshal().to_bytes()[0]))
            );
            assert_eq!(at(&[2]), None, "literal bounds have no operand ports");
            let selected = at(&[1, 1, port]) == Some(0x300);
            vec![(("exploration.peel.skip", "fixed"), u32::from(selected))]
        });
        let mut opt = Optimizer::production()
            .rules(RuleSet::new(vec![Box::new(PeelFold)]))
            .model(&model)
            .budget(Budget::Applications(1));
        assert!(opt.saturation_key().is_none());
        let mut graph = opt.egraph();
        let binder = Binder::from_slot(0).expect("binder");
        let i = graph.add(ENode::Var(binder.var()));
        let x = graph.add(ENode::Var(0));
        let acc = Binder::from_slot(1).expect("acc");
        let acc_v = graph.add(ENode::Var(acc.var()));
        let zero = graph.add(ENode::constant(0.0));
        let roots = [[x, i], [i, x]].map(|args| {
            let diff = graph.add(ENode::apply(OpKind::Sub, &args));
            let step = graph.add(ENode::apply(OpKind::Add, &[acc_v, diff]));
            let fold = Fold::new(binder, acc);
            graph.add(ENode::fold(
                fold,
                [Bound::Lit(0), Bound::Lit(8)],
                [zero, step],
            ))
        });
        assert_eq!(opt.saturate_term(&mut graph).applications, 1);
        roots.map(|root| {
            graph
                .nodes(graph.find(root))
                .any(|node| node.shape() == Some(OpKind::Add))
        })
    };
    assert_eq!(run(0), [true, false]);
    assert_eq!(run(1), [false, true]);
}

#[test]
fn even_peel_admission_changes_the_committed_fold_in_both_searches() {
    use crate::ir::{Binder, Bound, Fold};
    use crate::search::egraph::policy::{Candidate, Change, Decision, Policy, SearchContext};
    use crate::search::egraph::{HalveFold, PeelFold};

    struct Inspect(OpKind);
    impl Policy for Inspect {
        fn evaluate(&self, _: SearchContext, candidates: &[Candidate<'_>]) -> Vec<Decision> {
            let first = candidates.first().expect("a fold decomposition");
            let app = first.applications().next().expect("a fold preview");
            let Change::Delta { created, .. } = app.change else {
                panic!("expected a concrete fold plan");
            };
            assert_eq!(created.last().expect("plan root").op, Some(self.0));
            vec![Decision::Explore(1.0); candidates.len()]
        }
    }

    // Fix both searches at one application, in peel-before-halve order.
    let rules = RuleSet::new(vec![Box::new(PeelFold), Box::new(HalveFold)]);
    let run = |model: &SearchModel, guide: Option<Box<dyn Policy>>, expected: OpKind| {
        let mut opt = Optimizer::production()
            .rules(rules.clone())
            .model(model)
            .guide(guide)
            .budget(Budget::Applications(1));
        let mut graph = opt.egraph();
        let binder = Binder::from_slot(0).expect("binder");
        let acc = Binder::from_slot(1).expect("acc");
        let zero = graph.add(ENode::constant(0.0));
        let acc_v = graph.add(ENode::Var(acc.var()));
        let i = graph.add(ENode::Var(binder.var()));
        let step = graph.add(ENode::apply(OpKind::Add, &[acc_v, i]));
        let fold = Fold::new(binder, acc);
        let original = ENode::fold(fold, [Bound::Lit(0), Bound::Lit(8)], [zero, step]);
        let root = graph.add(original);
        let stats = opt.saturate_term(&mut graph);
        assert_eq!(stats.applications, 1);
        let node = graph
            .nodes(graph.find(root))
            .find(|n| **n != original)
            .expect("committed decomposition");
        assert_eq!(node.shape(), Some(expected));
        if expected == OpKind::Reduce {
            let range = node.known_range().expect("halved literal range");
            assert_eq!((range.len(), range.stride()), (4, 2));
        } else {
            let [tail, last] = node.children_slice() else {
                panic!("expected final combine")
            };
            assert_eq!(
                graph
                    .nodes(graph.find(*tail))
                    .find_map(ENode::known_range)
                    .expect("tail")
                    .range(),
                0..7
            );
            assert!(
                graph
                    .nodes(graph.find(*last))
                    .any(|n| n == &ENode::constant(7.0))
            );
        }
    };
    let (stock, sites) = observed();
    let tuned = stock
        .reweighted([(("exploration.peel.skip", "fixed"), 1)])
        .unwrap();
    let tie = tuned
        .reweighted([
            (("exploration.peel.offer", "trips"), 1),
            (("exploration.peel.skip", "fixed"), 8),
        ])
        .unwrap();
    let key = |model: &SearchModel| {
        Optimizer::production()
            .model(model)
            .saturation_key()
            .unwrap()
    };
    assert_ne!(key(&stock), key(&tuned));

    for (model, expected) in [
        (&stock, OpKind::Reduce),
        (&tuned, OpKind::Add),
        (&tie, OpKind::Reduce),
    ] {
        run(model, None, expected);
        run(model, Some(Box::new(Inspect(expected))), expected);
    }
    let sites = sites.lock().unwrap();
    for row in ["exploration.peel.offer", "exploration.peel.skip"] {
        assert!(sites.iter().any(|site| site.row() == row), "missing {row}");
    }
}

#[cfg(feature = "provenance-journal")]
#[test]
fn only_a_committed_binding_receives_credit() {
    use crate::search::egraph::native::{ApplicationMask, KeepJournal};
    use crate::search::math::algebra::Factor;

    let opt = Optimizer::production()
        .rules(RuleSet::new(vec![Factor::new(OpKind::Add, OpKind::Mul)]))
        .observe(Some(Box::new(KeepJournal)));
    let (mut graph, root, _) = two_factors(&opt);
    graph.record_binding_choices();
    let target = graph
        .find_rewrite_matches()
        .into_iter()
        .find(|t| t.class_id == root)
        .expect("factor site");
    graph.preview_predicted_rewrite(&target).expect("preview");
    assert_eq!(graph.journal().recorded_count(), 0);
    graph.set_replay_mask(Some(ApplicationMask::leave_one_out(0)));
    let late = binding::Weights {
        from_end: 1,
        ..binding::Weights::ZERO
    };
    assert!(!graph.apply_with_binding_prices(&target, late));
    assert_eq!(graph.journal().recorded_count(), 0);
    assert_eq!(graph.application_count(), 0);
    assert!(graph.apply_single_rule(target.rule_idx, target.class_id, target.tag));
    assert_eq!(graph.journal().recorded_count(), 1);
    let (_, record) = graph
        .journal()
        .applications()
        .next()
        .expect("committed factor");
    let choice = record.binding.as_ref().expect("factor alternatives");
    assert_eq!(choice.tag, target.tag.as_u64());
    assert_eq!(choice.alternatives.len(), 2);
    assert_eq!(choice.chosen, 0, "intervention leaked to continuation");
    assert_eq!(choice.weights, binding::Weights::ZERO);
}

#[test]
fn registered_schemas_are_strict_extensions_with_exact_labels() {
    let all = SearchModel::default().coefficients();
    assert_eq!(
        DecisionSchema::identify(&all),
        Some(DecisionSchema::current())
    );
    let mut previous = 0;
    for &schema in DecisionSchema::ALL {
        assert!(schema.version() > previous);
        previous = schema.version();
        assert_eq!(DecisionSchema::from_version(previous), Some(schema));
        let mut table = schema.project(all.clone());
        assert_eq!(DecisionSchema::identify(&table), Some(schema));
        assert!(table.keys().all(|k| schema.includes(k.0)));
        let (&(row, _), _) = table.first_key_value().unwrap();
        table.pop_first();
        table.insert((row, "unregistered_column"), 0);
        assert_eq!(DecisionSchema::identify(&table), None);
    }
    assert_eq!(DecisionSchema::from_version(0), None);
    assert!(budget(Site::Applications("blitz").row()));
    assert!(!budget(Site::Call("band").row()));
}

#[test]
fn routing_extends_the_band_schema_by_named_prices_only() {
    let row = Site::Routing(0).row();
    assert_eq!(row, "costs.extraction.routing");
    assert!(!budget(row));
    assert_eq!(
        Site::Precision { trial: 0, lanes: 4 }.row(),
        Site::Tree.row()
    );
    let old = DecisionSchema::from_version(2).unwrap();
    let current = DecisionSchema::from_version(3).unwrap();
    let prices = current.project(SearchModel::default().coefficients());
    let mut prior = old.project(prices.clone());
    assert!(!old.includes(row));
    assert!(current.includes(row));
    for col in [
        "gather",
        "transpose",
        "extend",
        "split",
        "interleave",
        "broadcast",
    ] {
        assert!(prior.insert((row, col), 1).is_none());
    }
    assert_eq!(prior, prices);
    prior.remove(&(row, "split"));
    assert_eq!(DecisionSchema::identify(&prior), None);
}

#[test]
fn mixed_width_trials_probe_the_ordered_consumer_once() {
    let (model, sites) = observed();
    let routing = Site::Routing(1);
    let precision = Site::Precision { trial: 1, lanes: 8 };
    let probes = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let calls = Arc::clone(&probes);
    let model = model
        .reweighted([((routing.row(), "split"), 3)])
        .unwrap()
        .with_focus(move |scope, probe| {
            assert_eq!(scope, "extract");
            calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if probe(&[0]) == Some(0x300) {
                return vec![
                    ((routing.row(), "gather"), 7),
                    ((precision.row(), "dag"), 2),
                    (("costs.extraction.node", "xy"), 5),
                ];
            }
            vec![]
        });
    let quote = |consumer: Kernel| {
        let policy = model.costs.extraction.at_term(consumer.term());
        let arithmetic = policy.node().dot(node::Inputs {
            xy: 2,
            ..Default::default()
        });
        let moves = policy.routing(
            1,
            routing::Inputs {
                gather: 2,
                split: 1,
                ..Default::default()
            },
        );
        policy.settled(
            precision,
            choice::Inputs {
                dag: arithmetic + moves,
                ..Default::default()
            },
            |_| None,
        )
    };
    let x = Kernel::x();
    let y = Kernel::y();
    assert_eq!(quote(x.sub(&y)), (5 * 2 + 7 * 2 + 3) * 2);
    assert_eq!(quote(y.sub(&x)), 2 + 2 + 3);
    assert_eq!(
        sites.lock().unwrap().as_slice(),
        &[routing, precision, routing, precision]
    );
    assert_eq!(probes.load(std::sync::atomic::Ordering::Relaxed), 2);
}

#[test]
fn dense_parameters_round_trip_and_control_the_real_schedule() {
    let model = SearchModel::default();
    let mut params = model.parameters();
    let names = model.coefficients();
    assert_eq!(
        model.with_parameters(&params).unwrap().coefficients(),
        names
    );
    let width = names.len();
    assert_eq!(
        model.with_parameters(&params[1..]).unwrap_err(),
        CoefficientError::Width {
            expected: width,
            actual: width - 1
        }
    );
    for (name, value) in [
        (("exploration.blitz.iterations", "fixed"), 7),
        (("exploration.blitz.iterations", "classes"), 2),
        (("exploration.blitz.floor", "fixed"), 600),
        (("exploration.rebuild", "fixed"), 0),
    ] {
        let index = names
            .keys()
            .position(|&key| key == name)
            .expect("registered parameter");
        params[index] = value;
    }
    let tuned = model.with_parameters(&params).unwrap();
    let limits = Optimizer::production()
        .model(&tuned)
        .limits_for(InputSize { classes: 4 });
    assert_eq!((limits.iterations, limits.minted), (15, 600));
    assert_eq!(tuned.exploration.rebuild.fixed, 0);
    assert_eq!(model.parameters(), names.into_values().collect::<Vec<_>>());
    params.push(0);
    assert!(matches!(
        model.with_parameters(&params),
        Err(CoefficientError::Width { .. })
    ));
    let inputs = size::Inputs::from_row([1, 4]);
    assert_eq!(inputs.row(), [1, 4]);
    let matrix = [[0, 2], [10, 1]].map(size::Weights::from_row);
    assert_eq!(inputs.project(matrix), [8, 14]);
}

#[test]
#[should_panic(expected = "scheduler must return one priority per row at exploration.blitz.loss")]
fn missing_priorities_fail_at_the_producing_site() {
    let model = SearchModel::default().with_scheduler(|_| Vec::new());
    let _limits = Optimizer::production()
        .model(&model)
        .limits_for(InputSize { classes: 4 });
}

#[test]
fn scheduler_and_observer_share_the_batch_and_recompute_on_every_run() {
    use crate::search::runtime::optimize_runtime_with_search;
    let seen = Arc::new(Mutex::new(Vec::new()));
    let log = seen.clone();
    let model = SearchModel::default()
        .with_scheduler(|batch| {
            assert!(batch.iter().all(|row| row.columns == batch[0].columns));
            assert!(batch.iter().all(|row| row.priority.is_none()));
            if matches!(batch[0].site, Site::Band(_)) {
                assert_eq!(batch.len(), 3);
                return vec![9, 0, 8];
            }
            batch.iter().map(|row| row.score).collect()
        })
        .observe(move |row| {
            log.lock()
                .unwrap()
                .push((row.site, row.score, row.priority))
        });
    let k = Kernel::x().sin().add(&Kernel::constant(17.25));
    for _ in 0..2 {
        seen.lock().unwrap().clear();
        let _term = optimize_runtime_with_search(k.term(), LatticeShape::POINT, &model).unwrap();
        let rows = seen.lock().unwrap();
        assert!(
            rows.iter()
                .any(|&(s, _, p)| s == Site::Band("rapid") && p == Some(0))
        );
        assert!(rows.iter().any(|&(s, _, _)| s == Site::Iterations("rapid")));
        assert!(
            rows.iter()
                .any(|&(s, _, p)| matches!(s, Site::Rule(_)) && p.is_some())
        );
        assert!(
            rows.iter()
                .any(|&(s, _, p)| matches!(s, Site::Ready(_)) && p.is_some())
        );
        assert!(
            rows.iter()
                .any(|&(s, _, p)| matches!(s, Site::Own(..)) && p.is_none())
        );
    }
}

#[test]
fn retry_order_is_a_vector_independent_of_the_witness_price() {
    use crate::search::egraph::{Alternatives, Member};
    let alternatives = Alternatives::from_classes(0, |i| match i {
        0 => vec![Member::Apply(OpKind::Add, vec![1, 2])],
        1 => vec![
            Member::Apply(OpKind::Add, vec![3, 4]),
            Member::Apply(OpKind::Add, vec![4, 3]),
        ],
        2 => vec![
            Member::Apply(OpKind::Mul, vec![3, 4]),
            Member::Apply(OpKind::Mul, vec![4, 3]),
        ],
        3 => vec![Member::Var(0)],
        4 => vec![Member::Var(1)],
        _ => panic!("unknown class"),
    });
    let run = |weights| {
        let observed = Arc::new(Mutex::new(Vec::new()));
        let log = observed.clone();
        let mut model = SearchModel::default().observe(move |row| {
            if matches!(row.site, Site::Revisit(_)) {
                assert_eq!(row.columns, schedule::COLUMNS);
                log.lock()
                    .unwrap()
                    .push((row.inputs[0], row.priority.expect("scheduled")));
            }
        });
        model.extraction_mut().revisit = weights;
        let result = alternatives.extract(&model.costs, LatticeShape::POINT);
        let visits = observed.lock().unwrap().clone();
        (result.cost, visits)
    };
    let (cost, backwards) = run(Extraction::DEFAULT.revisit);
    let (other, forwards) = run(schedule::Weights {
        position: 1,
        ..schedule::Weights::ZERO
    });
    assert_eq!(cost, other);
    assert_eq!(backwards, [(0, 1), (1, 0)]);
    assert_eq!(forwards, [(0, 0), (1, 1)]);
}

#[test]
fn scheduler_compares_current_ready_classes_together() {
    use crate::search::egraph::{Alternatives, Member};
    let alternatives = Alternatives::from_classes(0, |i| match i {
        0 => vec![Member::Apply(OpKind::Add, vec![1, 2])],
        1 => vec![Member::Var(0), Member::Apply(OpKind::Neg, vec![2])],
        2 => vec![Member::Var(1), Member::Apply(OpKind::Neg, vec![1])],
        _ => panic!("unknown class"),
    });
    let batches = Arc::new(Mutex::new(Vec::new()));
    let log = batches.clone();
    let model = SearchModel::default().with_scheduler(move |batch| {
        if matches!(batch[0].site, Site::Ready(_)) {
            log.lock()
                .unwrap()
                .push(batch.iter().map(|row| row.site).collect::<Vec<_>>());
            return (0..batch.len() as u128).rev().collect();
        }
        batch.iter().map(|row| row.score).collect()
    });
    let result = alternatives.extract(&model.costs, LatticeShape::POINT);
    let batches = batches.lock().unwrap();
    assert_eq!(batches[0].len(), 2);
    assert_ne!(batches[0][0], batches[0][1]);
    assert_eq!(
        batches[1],
        [batches[0][0]],
        "the second entry should have settled first"
    );
    assert_eq!(
        result.cost,
        alternatives
            .extract(&SearchModel::production().costs, LatticeShape::POINT)
            .cost
    );
}
