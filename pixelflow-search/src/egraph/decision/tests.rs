use super::*;
use crate::egraph::{
    Budget, EGraph, ExtractionObjective, InputSize, Limits, Optimizer, Rewrite, RewriteAction,
    RootShapes, RuleSet, extract::extract_dag_scoped, extract_dag,
};
use crate::math::algebra::Commutative;
use pixelflow_ir::{ExprArena, ExprData, Kernel, LatticeShape};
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
    for change in 0..9 {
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
            _ => {
                e.priorities.insert(RuleSet::production().ids()[0], 1);
            }
        }
        assert_ne!(key(&m), default);
    }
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
    assert_eq!(run(SearchModel::production()), run(&model));
    let log = sites.lock().unwrap();
    for site in [
        Site::Band("blitz"),
        Site::Growth("blitz"),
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
    assert!(log.iter().any(|s| matches!(s, Site::Class(..))));
    assert!(log.iter().any(|s| matches!(s, Site::Match(..))));
    assert!(log.iter().any(|s| matches!(s, Site::TreeMember(..))));
    assert!(log.iter().any(|s| matches!(s, Site::SharedMember(..))));
    assert!(log.iter().any(|s| matches!(s, Site::TreeMemberTie(..))));
    assert!(log.iter().any(|s| matches!(s, Site::SharedMemberTie(..))));
}

#[test]
fn template_and_runtime_passes_take_the_same_model() {
    use pixelflow_ir::optimize::{Optimize, Rewritten};
    let mut arena = ExprArena::new();
    let x = arena.push_var(0);
    let root = arena.push_unary(OpKind::Sin, x);
    for tier in [
        crate::Saturate::macro_tier(),
        crate::Saturate::runtime(LatticeShape::POINT),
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
    use crate::runtime::RowSearch;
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
            let report = crate::egraph::witness::trace(&g, parent, &m.costs, LatticeShape::POINT);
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
    assert_eq!(e.member_order().floor(13, 9), [13, 9]);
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
    assert_eq!(e.member_order().floor(13, 9), [27, 65]);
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
        assert_eq!(dag.report.audit.unwrap().claimed, price.tree);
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
        crate::runtime::optimize_runtime_with_search(call.term(), LatticeShape::POINT, &m).unwrap();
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
        crate::egraph::budget_expansions(a.term(x), &mut offered, m, |n| n + 2);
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
    use crate::runtime::optimize_runtime_with_search;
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
fn cache_observations_include_setup_and_only_price_nontrivial_reuse() {
    use crate::runtime::tiles::cache_cost::Inputs;
    let (mut model, log) = observed();
    assert!(model.prefers_reuse(4, 0, || panic!("strict dominance proves reuse")));
    assert!(log.lock().unwrap().is_empty());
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
    use crate::egraph::CostFunction;
    use pixelflow_ir::fold::{Binder, Bound, Fold, FoldHeader, Monoid};
    let fold = Fold::new(Monoid::SUM, Binder::from_slot(0).unwrap());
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
