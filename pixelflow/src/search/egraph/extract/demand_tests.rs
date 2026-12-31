use super::*;
use crate::search::egraph::CostModel;

fn costs() -> CostModel {
    let mut costs = CostModel::latency_prior();
    for (op, cost) in [
        (OpKind::Lt, 1),
        (OpKind::If, 1),
        (OpKind::Abs, 60),
        (OpKind::Neg, 100),
        (OpKind::Add, 1),
    ] {
        costs.set_cost(op, cost);
    }
    costs
}

#[test]
fn repeated_guard_is_not_an_independent_coin_flip() {
    for active in [true, false] {
        let mut g = EGraph::new();
        let x = g.add(ENode::Var(0));
        let y = g.add(ENode::Var(1));
        let m = g.add(ENode::apply(OpKind::Lt, &[x, y]));
        let work = g.add(ENode::apply(OpKind::Neg, &[x]));
        let inner = g.add(ENode::apply(OpKind::If, &[m, work, y]));
        let args = if active { [m, inner, y] } else { [m, y, inner] };
        let outer = g.add(ENode::apply(OpKind::If, &args));
        let (tree, shared) = extract_dag_objectives(&g, outer, &costs(), LatticeShape::POINT);
        // Shared pays the mask once. Tree pays its second use inside the outer arm.
        assert_eq!(tree.total_cost, if active { 53 } else { 3 });
        assert_eq!(shared.dag_cost, if active { 53 } else { 3 });
    }
}

#[test]
fn unconditional_reader_forgets_the_guard() {
    let mut g = EGraph::new();
    let x = g.add(ENode::Var(0));
    let y = g.add(ENode::Var(1));
    let m = g.add(ENode::apply(OpKind::Lt, &[x, y]));
    let work = g.add(ENode::apply(OpKind::Neg, &[x]));
    let inner = g.add(ENode::apply(OpKind::If, &[m, work, y]));
    let outer = g.add(ENode::apply(OpKind::If, &[m, inner, y]));
    let root = g.add(ENode::apply(OpKind::Add, &[outer, inner]));
    let (tree, _) = extract_dag_objectives(&g, root, &costs(), LatticeShape::POINT);
    assert_eq!(tree.total_cost, 1 + 52 + 2 + 26);
}

#[test]
fn late_finite_guard_beats_the_first_exit_from_a_cycle() {
    // A = abs(x) = if x<0 { B } else { x }
    // B = -x = if x<0 { A } else { -A }
    // A settles at 60 before B at 100, but A via B costs only 52.
    let mut g = EGraph::new();
    let x = g.add(ENode::Var(0));
    let zero = g.add(ENode::constant(0.0));
    let m = g.add(ENode::apply(OpKind::Lt, &[x, zero]));
    let a = g.add(ENode::apply(OpKind::Abs, &[x]));
    let b = g.add(ENode::apply(OpKind::Neg, &[x]));
    let neg_a = g.add(ENode::apply(OpKind::Neg, &[a]));
    let other_a = g.add(ENode::apply(OpKind::If, &[m, b, x]));
    let other_b = g.add(ENode::apply(OpKind::If, &[m, a, neg_a]));
    g.union(a, other_a);
    g.union(b, other_b);
    g.rebuild();
    let check = |costs: &CostModel| {
        let (tree, shared) = extract_dag_objectives(&g, g.find(a), costs, LatticeShape::POINT);
        for answer in [tree, shared] {
            assert_eq!(answer.dag_cost, 52);
            assert_eq!(answer.total_cost, 52);
            assert_eq!(answer.to_arena(g.as_frozen()).0.len(), 5);
        }
    };
    let mut model = costs();
    check(&model);
    // Force a tie on the primary row. The late improvement is entirely
    // in the secondary score, despite its longer critical path.
    model.extraction.member = decision::member::Weights::ZERO;
    model.extraction.member_tie = decision::member::Weights {
        work: 1,
        ..decision::member::Weights::ZERO
    };
    check(&model);
}

#[test]
fn demand_changes_which_representation_wins() {
    // abs(x) = m ? (m ? -x : 0) : x. Independent discounts
    // would give the two guards a price of 28 instead of 53.
    let mut g = EGraph::new();
    let x = g.add(ENode::Var(0));
    let zero = g.add(ENode::constant(0.0));
    let mask = g.add(ENode::apply(OpKind::Lt, &[x, zero]));
    let neg = g.add(ENode::apply(OpKind::Neg, &[x]));
    let inner = g.add(ENode::apply(OpKind::If, &[mask, neg, zero]));
    let outer = g.add(ENode::apply(OpKind::If, &[mask, inner, x]));
    let abs = g.add(ENode::apply(OpKind::Abs, &[x]));
    let root = g.union(outer, abs);
    g.rebuild();
    let mut prices = costs();
    prices.set_cost(OpKind::Abs, 40);
    let picked = extract_dag(&g, g.find(root), &prices);
    assert_eq!(picked.dag_cost, 40);
    let (arena, id) = picked.to_arena(g.as_frozen());
    assert_eq!(arena.at(id).kind(), OpKind::Abs);
}

#[test]
fn a_discounted_back_edge_cannot_purchase_recursion() {
    // A = abs(x), B = -(-A), A = x < 0 ? B : x.
    // Taking B looks cheap at 33, but B's only witness already needs A.
    let mut g = EGraph::new();
    let x = g.add(ENode::Var(0));
    let zero = g.add(ENode::constant(0.0));
    let mask = g.add(ENode::apply(OpKind::Lt, &[x, zero]));
    let a = g.add(ENode::apply(OpKind::Abs, &[x]));
    let neg = g.add(ENode::apply(OpKind::Neg, &[a]));
    let b = g.add(ENode::apply(OpKind::Neg, &[neg]));
    let indirect = g.add(ENode::apply(OpKind::If, &[mask, b, x]));
    let root = g.union(a, indirect);
    g.rebuild();
    let mut prices = costs();
    prices.set_cost(OpKind::Neg, 1);
    let (tree, shared) = extract_dag_objectives(&g, g.find(root), &prices, LatticeShape::POINT);
    for answer in [tree, shared] {
        assert_eq!(answer.dag_cost, 60);
        let (arena, id) = answer.to_arena(g.as_frozen());
        assert_eq!(arena.at(id).kind(), OpKind::Abs);
    }
}

#[test]
fn a_second_improvement_reprices_the_first_winner() {
    // All three classes denote |x|. Initially A, B, C cost 40, 60, 100.
    // A via B costs 32. Then B via C costs 52, bringing A down to 28.
    // The back edge from C keeps the entire example in one component.
    let mut g = EGraph::new();
    let x = g.add(ENode::Var(0));
    let zero = g.add(ENode::constant(0.0));
    // x < 1 leaves x <= 0 undecided. The old x < 0 implied it,
    // so demand correctly stopped discounting the second branch.
    let one = g.add(ENode::constant(1.0));
    let lt = g.add(ENode::apply(OpKind::Lt, &[x, one]));
    let le = g.add(ENode::apply(OpKind::Le, &[x, zero]));
    let neg = g.add(ENode::apply(OpKind::Neg, &[x]));
    let a = g.add(ENode::apply(OpKind::Abs, &[x]));
    let b = g.add(ENode::apply(OpKind::Abs, &[neg]));
    let c = g.add(ENode::apply(OpKind::Max, &[x, neg]));
    let via_b = g.add(ENode::apply(OpKind::If, &[lt, b, x]));
    let via_c = g.add(ENode::apply(OpKind::If, &[le, c, x]));
    let redundant = g.add(ENode::apply(OpKind::Abs, &[a]));
    let via_a = g.add(ENode::apply(OpKind::Abs, &[redundant]));
    g.union(a, via_b);
    g.union(b, via_c);
    g.union(c, via_a);
    g.rebuild();
    let mut prices = costs();
    prices.set_cost(OpKind::Abs, 40);
    prices.set_cost(OpKind::Neg, 20);
    prices.set_cost(OpKind::Max, 80);
    prices.set_cost(OpKind::Le, 1);
    let (tree, shared) = extract_dag_objectives(&g, g.find(a), &prices, LatticeShape::POINT);
    for answer in [tree, shared] {
        assert_eq!(answer.dag_cost, 28);
        assert_eq!(answer.total_cost, 28);
    }
}

#[test]
fn interval_proof_changes_the_winner_without_deleting_either_arm() {
    // abs(x) = x < 0 ? (x < 10 ? -x : 0) : x.
    // A second independent discount would make the guarded form cost 28.
    let mut g = EGraph::new();
    let x = g.add(ENode::Var(0));
    let zero = g.add(ENode::constant(0.));
    let ten = g.add(ENode::constant(10.));
    let negative = g.add(ENode::apply(OpKind::Lt, &[x, zero]));
    let small = g.add(ENode::apply(OpKind::Gt, &[ten, x]));
    let neg = g.add(ENode::apply(OpKind::Neg, &[x]));
    let inner = g.add(ENode::apply(OpKind::If, &[small, neg, zero]));
    let outer = g.add(ENode::apply(OpKind::If, &[negative, inner, x]));
    let priced = extract_dag(&g, outer, &costs());
    assert!(priced.dag_cost >= 52);
    let abs = g.add(ENode::apply(OpKind::Abs, &[x]));
    let root = g.union(outer, abs);
    g.rebuild();
    let mut prices = costs();
    prices.set_cost(OpKind::Gt, 1);
    prices.set_cost(OpKind::Abs, 40);
    let answer = extract_dag(&g, g.find(root), &prices);
    assert_eq!(answer.dag_cost, 40);
    let (arena, id) = answer.to_arena(g.as_frozen());
    assert_eq!(arena.at(id).kind(), OpKind::Abs);
}

/// Recording each rollback forces a full settlement, independently of the
/// per-trial oracle that rebuilds and reprices the complete selected DAG.
struct RecordReaders;
impl StageRecorder for RecordReaders {
    fn candidate(&mut self, _: EClassId, _: usize, _: &Priced) {}
}

#[derive(Default)]
struct CheckEach(usize, usize);
impl StageRecorder for CheckEach {
    const READERS: bool = false;
    fn candidate(&mut self, _: EClassId, _: usize, _: &Priced) {}
    fn verify_increment(&mut self) -> bool {
        self.0 += 1;
        true
    }

    fn verify_rejection(&mut self) -> bool {
        self.1 += 1;
        true
    }
}

#[derive(Default)]
struct CountEarlyExits(usize);
impl StageRecorder for CountEarlyExits {
    const READERS: bool = false;
    fn candidate(&mut self, _: EClassId, _: usize, _: &Priced) {}
    fn record_early_exit(&mut self) {
        self.0 += 1;
    }
}

fn compare_refinements(g: &EGraph, root: EClassId, prices: &CostModel) -> usize {
    let frozen = Frozen::new(g.as_frozen(), g.find(root));
    let problem = frozen.problem();
    let shape = LatticeShape::new([127, 31]);
    let full = shared_dag_dp_pass(
        problem,
        &mut Dp::new(prices, shape, Insertion, RecordReaders),
        usize::MAX,
    )
    .outcome
    .unwrap();
    let mut reused_per_schedule = None;
    // Reprice the same unmodified graph. Verify both every trial and
    // the final selection against rollback through full settlement,
    // including the shipped early-exit path (verify_increment == false).
    for schedule in crate::search::contraction::rows::demand::controls() {
        let mut prices = prices.clone();
        prices.extraction.demand = schedule;
        let mut dp = Dp::new(&prices, shape, Insertion, CheckEach::default());
        let packed = shared_dag_dp_pass(problem, &mut dp, usize::MAX)
            .outcome
            .unwrap();
        let CheckEach(trials, reused) = dp.into_recorder();
        assert_eq!(reused, *reused_per_schedule.get_or_insert(reused));
        assert!(trials > 0, "must exercise packed repricing");
        assert_eq!(packed.choices, full.choices);
        assert_eq!(packed.selection, full.selection);
        assert_eq!(packed.root_cost, full.root_cost);
        assert_eq!(packed.root_adjustment, full.root_adjustment);
        assert_eq!(packed.root_critical_path, full.root_critical_path);

        let mut shipped_dp = Dp::new(&prices, shape, Insertion, ());
        let shipped = shared_dag_dp_pass(problem, &mut shipped_dp, usize::MAX)
            .outcome
            .unwrap();
        assert_eq!(shipped.choices, full.choices);
        assert_eq!(shipped.selection, full.selection);
        assert_eq!(shipped.root_cost, full.root_cost);
        assert_eq!(shipped.root_adjustment, full.root_adjustment);
        assert_eq!(shipped.root_critical_path, full.root_critical_path);
    }
    reused_per_schedule.expect("tested a demand schedule")
}

#[test]
fn a_shared_edit_reprices_the_longest_path_once() {
    // The same producer appears in both arms of a diamond. One old
    // input is still live on a third path even if its parent changes.
    let mut graph = EGraph::new();
    let x = graph.add(ENode::Var(0));
    let y = graph.add(ENode::Var(1));
    let neg = graph.add(ENode::apply(OpKind::Neg, &[x]));
    let abs = graph.add(ENode::apply(OpKind::Abs, &[x]));
    let max = graph.add(ENode::apply(OpKind::Max, &[x, neg]));
    let site = graph.union(abs, max);
    let left = graph.add(ENode::apply(OpKind::Add, &[site, neg]));
    let right = graph.add(ENode::apply(OpKind::Add, &[site, y]));
    let root = graph.add(ENode::apply(OpKind::Add, &[left, right]));
    graph.rebuild();
    let mut prices = costs();
    for price in [1, 60, 100, usize::MAX] {
        prices.set_cost(OpKind::Max, price);
        compare_refinements(&graph, root, &prices);
    }
}

#[test]
fn packed_repricing_matches_full_across_panels_and_conditional_diamonds() {
    use crate::search::runtime::interactions::encode;
    let mut g = EGraph::new();
    let x = g.add(ENode::Var(0));
    let y = g.add(ENode::Var(1));
    let mask = g.add(ENode::apply(OpKind::Lt, &[x, y]));
    let mut root = x;
    for i in 1..=132 {
        let bias = g.add(ENode::constant(i as f32));
        let v = g.add(ENode::apply(OpKind::Add, &[x, bias]));
        let minus = g.add(ENode::apply(OpKind::Neg, &[v]));
        let abs = g.add(ENode::apply(OpKind::Abs, &[v]));
        let max = g.add(ENode::apply(OpKind::Max, &[minus, v]));
        let site = g.union(abs, max);
        let twice = g.add(ENode::apply(OpKind::Add, &[site, site]));
        let branch = match i % 8 {
            0 => g.add(ENode::apply(OpKind::If, &[mask, twice, minus])),
            1 => g.add(ENode::apply(OpKind::Add, &[twice, minus])),
            _ => twice,
        };
        root = g.add(ENode::apply(OpKind::Add, &[root, branch]));
    }
    g.rebuild();
    let mut base = costs();
    base.set_cost(OpKind::Max, 1);
    compare_refinements(&g, root, &base);
    let model = decision::SearchModel::from_cost_model(base).with_interactions(
        [
            (encode((OpKind::Max, OpKind::Add, 0)), -7),
            (encode((OpKind::Max, OpKind::Add, 1)), 4),
            (encode((OpKind::Neg, OpKind::Max, 0)), 5),
        ]
        .into_iter()
        .collect(),
    );
    compare_refinements(&g, root, &model.costs);
}

#[test]
fn packed_fold_repricing_preserves_invariant_and_guarded_work() {
    use crate::ir::fold::{Binder, Bound, Fold, Monoid};
    let binder = Binder::from_slot(0).unwrap();
    let mut g = EGraph::new();
    let x = g.add(ENode::Var(0));
    let j = g.add(ENode::Var(binder.var()));
    let outside = g.add(ENode::apply(OpKind::Sin, &[x]));
    let diff = g.add(ENode::apply(OpKind::Sub, &[outside, j]));
    let neg = g.add(ENode::apply(OpKind::Neg, &[diff]));
    let abs = g.add(ENode::apply(OpKind::Abs, &[diff]));
    let max = g.add(ENode::apply(OpKind::Max, &[diff, neg]));
    let choice = g.union(abs, max);
    let cond = g.add(ENode::apply(OpKind::Lt, &[x, j]));
    let arm = g.add(ENode::apply(OpKind::If, &[cond, choice, neg]));
    let body = g.add(ENode::apply(OpKind::Add, &[choice, arm]));
    let acc = Binder::from_slot(1).expect("acc binder");
    let acc_c = g.add(ENode::Var(acc.var()));
    let init = g.add(ENode::constant(0.0));
    let step = g.add(ENode::apply(OpKind::Add, &[acc_c, body]));
    let sum = g.add(ENode::fold(
        Fold::new(binder, acc),
        [Bound::Lit(0), Bound::Lit(40)],
        [init, step],
    ));
    let root = g.add(ENode::apply(OpKind::Add, &[sum, outside]));
    g.rebuild();
    let mut prices = costs();
    prices.set_cost(OpKind::Max, 1);
    compare_refinements(&g, root, &prices);
}

#[test]
fn unsigned_focus_can_reverse_operand_order_during_shared_refinement() {
    // Locally Abs costs 60 and even the cheap Max costs 101. Only the
    // shared root sees that its other operand already pays for Neg.
    let mut graph = EGraph::new();
    let x = graph.add(ENode::Var(0));
    let neg = graph.add(ENode::apply(OpKind::Neg, &[x]));
    let abs = graph.add(ENode::apply(OpKind::Abs, &[x]));
    let left = graph.add(ENode::apply(OpKind::Max, &[x, neg]));
    let right = graph.add(ENode::apply(OpKind::Max, &[neg, x]));
    let site = graph.union(abs, left);
    let site = graph.union(site, right);
    let root = graph.add(ENode::apply(OpKind::Add, &[site, neg]));
    graph.rebuild();

    let mut prices = costs();
    prices.set_cost(OpKind::Max, 1);
    let token = |op: OpKind| 0x100 + u64::from(op.marshal().to_bytes()[0]);
    let max = token(OpKind::Max);
    for preferred in [0x300, token(OpKind::Neg)] {
        let model = decision::SearchModel::from_cost_model(prices.clone()).with_fixed_focus(
            move |scope, at| {
                if scope == "extract" && at(&[]) == Some(max) && at(&[0]) != Some(preferred) {
                    vec![(("costs.extraction.node", "x"), 100)]
                } else {
                    vec![]
                }
            },
        );
        assert!(!model.costs.signed_work());
        let tree = extract_dag_tree_arm(&graph, root, &model.costs, LatticeShape::POINT);
        assert_eq!(tree.dag_cost, 161);
        let winner = extract_dag(&graph, root, &model.costs);
        assert_eq!(winner.report.objective, ExtractionObjective::Shared);
        assert_eq!(winner.dag_cost, 102);
        let (arena, id) = winner.to_arena(graph.as_frozen());
        assert_eq!(decision::focus::token(arena.term(id), &[0]), Some(max));
        assert_eq!(
            decision::focus::token(arena.term(id), &[0, 0]),
            Some(preferred)
        );
    }
}

/// Every other guard already needs the negative operand. Those edits
/// improve the whole root and force fresh sweeps over the others.
fn guarded_sites() -> (EGraph, EClassId, EClassId, CostModel) {
    let mut graph = EGraph::new();
    let x = graph.add(ENode::Var(0));
    let y = graph.add(ENode::Var(1));
    let mask = graph.add(ENode::apply(OpKind::Lt, &[x, y]));
    let zero = graph.add(ENode::constant(0.0));
    let mut branches = Vec::new();
    let mut sites = Vec::new();
    for i in 1..=12 {
        let c = graph.add(ENode::constant(i as f32));
        let v = graph.add(ENode::apply(OpKind::Add, &[x, c]));
        let neg = graph.add(ENode::apply(OpKind::Neg, &[v]));
        let abs = graph.add(ENode::apply(OpKind::Abs, &[v]));
        let max = graph.add(ENode::apply(OpKind::Max, &[v, neg]));
        let site = graph.union(abs, max);
        sites.push(site);
        let terms = if i % 2 == 0 {
            graph.add(ENode::apply(OpKind::Add, &[site, neg]))
        } else {
            site
        };
        branches.push(graph.add(ENode::apply(OpKind::If, &[mask, terms, zero])));
    }
    let mut sum = |values: &[EClassId]| {
        values
            .iter()
            .copied()
            .reduce(|l, r| graph.add(ENode::apply(OpKind::Add, &[l, r])))
            .unwrap()
    };
    let guarded = sum(&branches);
    let outside = sum(&sites);
    let shared = graph.add(ENode::apply(OpKind::Add, &[guarded, outside]));
    graph.rebuild();
    let mut prices = costs();
    prices.set_cost(OpKind::Max, 1);
    (graph, guarded, shared, prices)
}

/// A second reader outside the guard must prevent reuse for its site.
#[test]
fn guarded_rejections_survive_only_independent_edits() {
    let (graph, guarded, shared, prices) = guarded_sites();
    assert!(compare_refinements(&graph, guarded, &prices) > 0);
    assert_eq!(compare_refinements(&graph, shared, &prices), 0);
}

#[test]
fn dominated_guard_early_exit_matches_full_walk() {
    let (graph, guarded, _, prices) = guarded_sites();
    let frozen = Frozen::new(graph.as_frozen(), graph.find(guarded));
    let problem = frozen.problem();
    let shape = LatticeShape::new([127, 31]);
    let full = shared_dag_dp_pass(
        problem,
        &mut Dp::new(&prices, shape, Insertion, RecordReaders),
        usize::MAX,
    )
    .outcome
    .unwrap();
    let mut dp = Dp::new(&prices, shape, Insertion, CountEarlyExits::default());
    let early = shared_dag_dp_pass(problem, &mut dp, usize::MAX)
        .outcome
        .unwrap();
    let CountEarlyExits(exits) = dp.into_recorder();
    assert!(
        exits > 0,
        "shipped early-exit path must trigger on dominated guarded trials"
    );
    assert_eq!(early.choices, full.choices);
    assert_eq!(early.selection, full.selection);
    assert_eq!(early.root_cost, full.root_cost);
    assert_eq!(early.root_adjustment, full.root_adjustment);
    assert_eq!(early.root_critical_path, full.root_critical_path);
}

#[test]
fn recording_rejections_preserves_the_last_extraction_credit() {
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    let (graph, root, _, mut prices) = guarded_sites();
    let shape = LatticeShape::new([127, 31]);
    let frozen = Frozen::new(graph.as_frozen(), graph.find(root));
    let problem = frozen.problem();
    let run = |costs: &CostModel| extract_dag_over(problem, &Pricing { costs, shape });
    prices.extraction.allowance = decision::extraction_limit::Weights {
        fixed: u32::MAX,
        ..Default::default()
    };
    let complete = run(&prices);
    assert!(!complete.report.exhausted);
    assert!(complete.report.shared_pass.is_some());
    let exact = u32::try_from(complete.report.spent).unwrap();
    for cap in [exact - 1, exact] {
        prices.extraction.allowance.fixed = cap;
        let unobserved = run(&prices);
        assert_eq!(unobserved.report.exhausted, cap < exact);
        let comparisons = Arc::new(AtomicUsize::new(0));
        let sink = Arc::clone(&comparisons);
        let traced = decision::SearchModel::from_cost_model(prices.clone()).observe(move |row| {
            if matches!(row.site, Site::SharedMember(..)) {
                sink.fetch_add(1, Ordering::Relaxed);
            }
        });
        let observed = run(&traced.costs);
        assert!(comparisons.load(Ordering::Relaxed) > 0);
        let witness = extract_recorded(
            problem,
            &Pricing {
                costs: &prices,
                shape,
            },
            Insertion,
            || RecordReaders,
            |_, _, _| {},
        );
        for replay in [observed, witness] {
            assert_eq!(unobserved.report, replay.report);
            assert_eq!(unobserved.choices, replay.choices);
            assert_eq!(unobserved.dag_cost, replay.dag_cost);
        }
    }
}

#[test]
fn rejected_swap_restores_facts_before_following_quote() {
    use crate::search::runtime::interactions::encode;

    // `site` settles on `Abs(x)` (Variance::X). Its first alternative changes
    // both variance (to X|Y) and critical path before being rejected; the
    // second alternative (`Max(x, neg)`) is quoted immediately afterward and
    // wins only when the root's shared `neg` is priced against restored facts.
    let mut graph = EGraph::new();
    let x = graph.add(ENode::Var(0));
    let y = graph.add(ENode::Var(1));
    let sub_yy = graph.add(ENode::apply(OpKind::Sub, &[y, y]));
    let neg = graph.add(ENode::apply(OpKind::Neg, &[x]));
    let abs = graph.add(ENode::apply(OpKind::Abs, &[x]));
    let rejected = graph.add(ENode::apply(OpKind::Add, &[neg, sub_yy]));
    let second = graph.add(ENode::apply(OpKind::Max, &[x, neg]));
    let site = graph.union(abs, rejected);
    let site = graph.union(site, second);
    let parent = graph.add(ENode::apply(OpKind::Add, &[site, x]));
    let root = graph.add(ENode::apply(OpKind::Add, &[parent, neg]));
    graph.rebuild();

    let mut base = costs();
    base.set_cost(OpKind::Max, 1);
    base.set_cost(OpKind::Sub, 1);

    let signed = decision::SearchModel::from_cost_model(base.clone()).with_interactions(
        [
            (encode((OpKind::Abs, OpKind::Add, 0)), 3),
            (encode((OpKind::Max, OpKind::Add, 0)), -2),
            (encode((OpKind::Add, OpKind::Add, 0)), 5),
        ]
        .into_iter()
        .collect(),
    );

    let shape = LatticeShape::new([127, 31]);
    let frozen = Frozen::new(graph.as_frozen(), graph.find(root));
    let problem = frozen.problem();

    for prices in [&base, &signed.costs] {
        compare_refinements(&graph, root, prices);
        let mut dp = Dp::new(prices, shape, Insertion, CheckEach::default());
        let outcome = shared_dag_dp_pass(problem, &mut dp, usize::MAX)
            .outcome
            .unwrap();
        let CheckEach(verified_quotes, _) = dp.into_recorder();
        assert!(
            verified_quotes >= 2,
            "expected both the rejected swap and the following quote to be verified, got {verified_quotes}"
        );
        let (arena, id) = outcome.selection.to_arena(graph.as_frozen());
        let saw_max = outcome
            .selection
            .picks()
            .any(|(_, node_id)| graph.as_frozen().node(node_id).op() == Some(OpKind::Max));
        assert!(
            saw_max,
            "following quote should win after rejected swap rollback"
        );
        assert_eq!(arena.at(id).kind(), OpKind::Add);
    }
}
