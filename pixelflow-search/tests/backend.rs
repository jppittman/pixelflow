//! Two backends expose the same choice to the same extraction algorithm.
use pixelflow_ir::optimize::{Optimize, Rewritten};
use pixelflow_ir::{ExprArena, ExprId, LatticeShape, OpKind, Term};
use pixelflow_search::Saturate;
use pixelflow_search::egraph::{
    Alternatives, Backend, CostFunction, CostNode, Declined, Member, Vocabulary,
    native::{Optimizer, RuleSet, TemplateRewrite},
    policy::{Candidate, Decision, Policy, SearchContext},
};

fn subtraction() -> (ExprArena, ExprId) {
    let mut arena = ExprArena::new();
    let x = arena.push_var(0);
    let y = arena.push_var(1);
    let root = arena.push_binary(OpKind::Sub, x, y);
    (arena, root)
}

fn native() -> Optimizer {
    let (mut arena, lhs) = subtraction();
    let y = arena.push_var(1);
    let x = arena.push_var(0);
    let neg = arena.push_unary(OpKind::Neg, y);
    let rhs = arena.push_binary(OpKind::Add, x, neg);
    let rule = TemplateRewrite::new("subtract", arena, lhs, rhs);
    Optimizer::production()
        .rules(RuleSet::new(vec![Box::new(rule)]))
        .no_ceiling()
}

/// A backend whose own class keys are strings. The cycle through double
/// negation must never be materialized as a self-referential term.
struct Foreign;

impl Backend for Foreign {
    fn explore(
        &mut self,
        term: Term<'_>,
        vocabulary: Vocabulary,
    ) -> Result<Alternatives, Declined> {
        assert_eq!(vocabulary, Vocabulary::Runtime);
        assert_eq!(term.node().kind(), OpKind::Sub);
        assert!(
            term.node()
                .children()
                .map(|n| n.var())
                .eq([Some(0), Some(1)])
        );
        let mut visited = std::collections::HashSet::new();
        let alternatives = Alternatives::from_classes("root", |key| {
            assert!(visited.insert(key), "revisited {key}");
            match key {
                "root" => vec![
                    Member::Apply(OpKind::Sub, vec!["x", "y"]),
                    Member::Apply(OpKind::Add, vec!["x", "-y"]),
                ],
                "x" => vec![Member::Var(0)],
                "y" => vec![Member::Var(1), Member::Apply(OpKind::Neg, vec!["-y"])],
                "-y" => vec![Member::Apply(OpKind::Neg, vec!["y"])],
                _ => panic!("unknown class {key}"),
            }
        });
        assert_eq!(visited.len(), 4);
        Ok(alternatives)
    }
}

struct Prefer(OpKind);

impl CostFunction for Prefer {
    fn node_cost(&self, node: CostNode<'_>) -> usize {
        match node.kind().expect("scalar term") {
            OpKind::Var => 0,
            OpKind::Neg => 1,
            op @ (OpKind::Add | OpKind::Sub) => {
                if op == self.0 {
                    1
                } else {
                    99
                }
            }
            op => panic!("unexpected operation {op:?}"),
        }
    }
}

fn check_prices(backend: &mut dyn Backend) {
    let (arena, root) = subtraction();
    let alternatives = backend
        .explore(arena.term(root), Vocabulary::Runtime)
        .unwrap();
    for (op, price) in [(OpKind::Sub, 1), (OpKind::Add, 2), (OpKind::Sub, 1)] {
        let result = alternatives.extract(&Prefer(op), LatticeShape::POINT);
        let node = result.arena.term(result.root).node();
        assert_eq!(node.kind(), op);
        let mut args = node.children();
        assert_eq!(args.next().unwrap().var(), Some(0));
        let rhs = args.next().unwrap();
        if op == OpKind::Add {
            assert_eq!(rhs.kind(), OpKind::Neg);
            assert_eq!(rhs.children().next().unwrap().var(), Some(1));
        } else {
            assert_eq!(rhs.var(), Some(1));
        }
        assert_eq!(result.cost.dag, price);
    }
}

#[test]
fn one_allowance_drives_saturation_and_extraction_without_rewriting_the_graph() {
    use pixelflow_search::egraph::{
        decision::{DecisionSchema, SearchModel, Site, budget},
        native::optimizer::Budget,
    };
    let (arena, root) = subtraction();
    let row = Site::ExtractionAllowance.row();
    let effort = Site::ExtractionWork.row();
    assert!(budget(row) && budget(effort));
    let old = DecisionSchema::from_version(3).unwrap();
    assert!(!old.includes(row) && !old.includes(effort));
    let prior = SearchModel::default()
        .reweighted([
            ((row, "classes"), 0),
            ((row, "alternatives"), 0),
            ((row, "fixed"), 0),
            ((row, "applications"), 1),
        ])
        .unwrap();
    let mut records = Vec::new();
    for n in [1, 768] {
        let choices = native()
            .budget(Budget::Applications(n))
            .explore(arena.term(root), Vocabulary::Runtime)
            .unwrap();
        let extracted = choices.extract(&prior.costs, LatticeShape::POINT);
        assert_eq!(extracted.report.allowance, u128::from(n));
        assert_eq!(extracted.report.exhausted, n == 1);
        assert_eq!(extracted.report.shared_pass.is_some(), n == 768);
        let costlier = prior.reweighted([((effort, "sweeps"), 1000)]).unwrap();
        let limited = choices.extract(&costlier.costs, LatticeShape::POINT);
        assert!(limited.report.exhausted);
        assert_eq!(limited.report.spent, 0);
        records.push(limited.cost.dag);
    }
    assert_eq!(records[0], records[1]);
}

#[test]
fn changing_only_prices_changes_the_emitted_program() {
    check_prices(&mut native());
    check_prices(&mut Foreign);
}

#[test]
fn compiler_pass_uses_the_injected_cost_function() {
    let (arena, root) = subtraction();
    let mut pass = Saturate::using(
        Foreign,
        pixelflow_search::saturate_pass::Domain {
            vocab: Vocabulary::Runtime,
            shape: LatticeShape::POINT,
        },
        Prefer(OpKind::Sub),
    )
    .with_cost(Prefer(OpKind::Add));
    let Rewritten::Changed(program, output) = pass.optimize(&arena, root) else {
        panic!("subtraction was declined");
    };
    assert_eq!(program.term(output).node().kind(), OpKind::Add);
}

#[test]
fn a_new_input_starts_a_fresh_policy_episode() {
    struct Admit;
    impl Policy for Admit {
        fn evaluate(&self, _: SearchContext, batch: &[Candidate<'_>]) -> Vec<Decision> {
            vec![Decision::Explore(1.0); batch.len()]
        }
    }
    let (arena, root) = subtraction();
    let mut pass = Saturate::using(
        native(),
        pixelflow_search::saturate_pass::Domain {
            vocab: Vocabulary::Runtime,
            shape: LatticeShape::POINT,
        },
        Prefer(OpKind::Add),
    )
    .with_policy(Admit);
    for _ in 0..2 {
        let Rewritten::Changed(program, output) = pass.optimize(&arena, root) else {
            panic!("subtraction was declined");
        };
        assert_eq!(program.term(output).node().kind(), OpKind::Add);
    }
}

#[test]
#[should_panic(expected = "empty equivalence class")]
fn missing_class_is_an_error() {
    Alternatives::from_classes(0, |_| Vec::new());
}

#[test]
#[should_panic(expected = "Add takes 2 operands")]
fn malformed_member_is_an_error() {
    Alternatives::from_classes(0, |_| [Member::Apply(OpKind::Add, vec![0])]);
}

#[test]
#[should_panic(expected = "conflicting constants")]
fn a_foreign_class_cannot_identify_different_literals() {
    use pixelflow_ir::Lit;
    Alternatives::from_classes(0, |_| {
        [Member::Const(Lit::Int(0)), Member::Const(Lit::Int(1))]
    });
}

#[test]
fn obsolete_score_rows_are_rejected() {
    use pixelflow_search::egraph::decision::{CoefficientError, SearchModel};
    let model = SearchModel::production();
    for row in [
        "costs.extraction.refine",
        "costs.extraction.refine_limit",
        "costs.extraction.refine_round",
        "costs.extraction.keep_witness",
    ] {
        assert!(
            matches!(model.reweighted([((row, "fixed"), 1)]), Err(CoefficientError::Unknown(name, _)) if name == row)
        );
    }
}

#[test]
fn production_pass_and_cached_runtime_follow_the_same_prices() {
    use pixelflow_search::egraph::decision::SearchModel;
    use pixelflow_search::runtime::optimize_runtime_with_search;

    let (arena, root) = subtraction();
    let shape = LatticeShape::POINT;
    for preferred in [OpKind::Sub, OpKind::Add, OpKind::Sub] {
        let mut model = SearchModel::default();
        for op in [OpKind::Sub, OpKind::Add] {
            model
                .costs
                .set_cost(op, if op == preferred { 1 } else { 99 });
        }
        model.costs.set_cost(OpKind::Neg, 1);

        let mut pass = Saturate::runtime(shape).with_search(&model);
        let Rewritten::Changed(program, output) = pass.optimize(&arena, root) else {
            panic!("subtraction was declined");
        };
        assert_eq!(
            program.term(output).node().kind(),
            preferred,
            "compiler pass"
        );

        let cached = optimize_runtime_with_search(arena.term(root), shape, &model).unwrap();
        assert_eq!(
            cached.0.term(cached.1).node().kind(),
            preferred,
            "cached runtime"
        );
    }
}

/// A difference of squares costs five nodes directly, six through the
/// factored field. The field can already be required by a different user.
#[test]
fn shared_selection_counts_a_producer_until_its_last_use() {
    use pixelflow_ir::OpKind::{Add, Max, Mul, Neg, Sub};
    use pixelflow_search::egraph::ExtractionObjective;

    struct One;
    impl CostFunction for One {
        fn node_cost(&self, _: CostNode<'_>) -> usize {
            1
        }
    }
    for (other, expected, count) in [
        ("x2", Sub, 6),      // Adding the field would cost three new nodes.
        ("field", Neg, 7),   // Both squares can disappear.
        ("keep_x2", Neg, 9), // One square still has a reader.
    ] {
        let alternatives = Alternatives::from_classes("root", |key| match key {
            "root" => vec![Member::Apply(Max, vec![other, "difference"])],
            "keep_x2" => vec![Member::Apply(Max, vec!["field", "x2"])],
            "difference" => vec![
                Member::Apply(Sub, vec!["y2", "x2"]),
                Member::Apply(Neg, vec!["field"]),
            ],
            "x2" => vec![Member::Apply(Mul, vec!["x", "x"])],
            "y2" => vec![Member::Apply(Mul, vec!["y", "y"])],
            "field" => vec![Member::Apply(Mul, vec!["sum", "delta"])],
            "sum" => vec![Member::Apply(Add, vec!["x", "y"])],
            "delta" => vec![Member::Apply(Sub, vec!["x", "y"])],
            "x" => vec![Member::Var(0)],
            "y" => vec![Member::Var(1)],
            _ => panic!("unexpected key {key}"),
        });
        let result = alternatives.extract(&One, LatticeShape::POINT);
        let root = result.arena.term(result.root);
        assert_eq!(
            root.node().children().nth(1).unwrap().kind(),
            expected,
            "{other}"
        );
        assert_eq!(root.node_count(), count, "{other}");
        assert_eq!(result.cost.dag, count as u64, "{other}");
        if expected == Neg {
            assert_eq!(result.report.objective, ExtractionObjective::Shared);
        }
    }
}
