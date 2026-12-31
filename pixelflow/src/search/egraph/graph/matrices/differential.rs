//! Production vs the handwritten vocabulary on the same, unmodified graph.
//! Only the test inputs come from templates. Neither legality, binding rows
//! nor the expected edit is inferred from a generated matrix.
use super::super::PredictedRewrite;
use super::*;
use crate::search::egraph::decision::{Group, SearchModel, Site, binding};
use crate::search::egraph::native::RuleIdx;
use std::sync::{Arc, Mutex};

/// The actual root member of a fixture at a particular point in closure.
/// In particular its operand IDs may still name recently merged classes.
struct Snapshot<'a> {
    graph: &'a EGraph,
    member: binding::Member<'a>,
}

impl<'a> Snapshot<'a> {
    fn at(graph: &'a EGraph, class: EClassId) -> Self {
        let mut roots = graph.nodes(class);
        let node = roots.next().expect("fixture root");
        assert!(
            roots.next().is_none(),
            "expected one root, alternatives below"
        );
        Self {
            graph,
            member: binding::Member { class, node },
        }
    }
}

struct Implementations {
    generated: RuleSet,
    reference: RuleSet,
}

impl Implementations {
    fn runtime() -> Self {
        let generated = RuleSet::runtime();
        let reference = RuleSet::reference_runtime();
        assert_eq!(reference.len(), 78 + crate::search::math::laws::LAWS.len());
        assert_eq!(generated.ids(), reference.ids());
        for at in reference.indices() {
            assert_eq!(
                generated.rule(at).root_shapes(),
                reference.rule(at).root_shapes()
            );
        }
        Self {
            generated,
            reference,
        }
    }

    fn named(&self, name: &str) -> RuleIdx {
        self.reference
            .indices()
            .find(|&at| self.reference.rule(at).name() == name)
            .unwrap_or_else(|| panic!("missing runtime rule {name}"))
    }

    /// Compare legality and the entire ordered edit, including existing
    /// producers, sharing and the selected root. Only fresh IDs may differ.
    fn compare(&self, at: RuleIdx, target: &Snapshot<'_>, case: &str) -> bool {
        let Snapshot { graph, member } = target;
        let run = |rules: &RuleSet| {
            rules
                .rule(at)
                .apply(graph, member.class, member.node)
                .map(|action| graph.predict_rewrite(&action, &mut Default::default()))
        };
        let expected = run(&self.reference);
        let actual = run(&self.generated);
        let label = self.reference.label_of(at.get()).expect("runtime rule");
        match (&actual, &expected) {
            (None, None) => return false,
            (Some(a), Some(b)) if b.root.is_some() && controls::same_wiring(a, b) => {}
            _ => panic!(
                "{label} {case} {:?}: generated {actual:?}, reference {expected:?}",
                member.node
            ),
        }
        true
    }
}

#[derive(Clone, Copy, Debug)]
enum Leaves {
    Declared,
    Coincident,
    SeparateOccurrences,
    WrongLiteral,
}

/// Walk the handwritten LHS directly, independent of column lowering and
/// producer routing. Bits exchange commutative ports in postorder.
struct Spelling<'a> {
    leaves: Leaves,
    swaps: usize,
    next_bit: usize,
    occurrence: u8,
    rule: &'a str,
}

impl<'a> Spelling<'a> {
    fn new(leaves: Leaves, swaps: usize, rule: &'a str) -> Self {
        Self {
            leaves,
            swaps,
            next_bit: 1,
            occurrence: 0,
            rule,
        }
    }

    fn fixture(&mut self, graph: &mut EGraph, term: Node<'_, ExprData>) -> ENode {
        match *term {
            ExprData::Var(i) => {
                let ordinal = self.occurrence;
                self.occurrence += 1;
                if matches!(self.leaves, Leaves::Declared) {
                    match (self.rule, i) {
                        ("square-sqrt" | "power-of-sqrt" | "power-nested", 0)
                        | ("constant-divisor", 1) => return ENode::constant(2.),
                        ("power-even-root" | "sqrt-power", 1) => return ENode::constant(4.),
                        _ => {}
                    }
                }
                ENode::Var(match self.leaves {
                    Leaves::Declared | Leaves::WrongLiteral => i,
                    Leaves::Coincident => 0,
                    Leaves::SeparateOccurrences => ordinal,
                })
            }
            ExprData::Const(lit) => match self.leaves {
                Leaves::WrongLiteral => ENode::constant(13.0),
                _ => ENode::Const(lit),
            },
            ExprData::Op(op) => {
                let mut args: Vec<_> = term
                    .children()
                    .map(|child| {
                        let node = self.fixture(graph, child);
                        graph.add(node)
                    })
                    .collect();
                if op.is_commutative() && args.len() == 2 {
                    if self.swaps & self.next_bit != 0 {
                        args.swap(0, 1);
                    }
                    self.next_bit *= 2;
                }
                ENode::apply(op, &args)
            }
            ref other => panic!("unexpected runtime LHS {other:?}"),
        }
    }
}

#[test]
fn all_paired_matchers_preserve_admission_and_ordered_edits() {
    let rules = Implementations::runtime();
    let mut pairs = 0;
    let mut cases = 0;
    let mut rejected = 0;
    for at in rules.reference.indices() {
        let rule = rules.reference.rule(at);
        let mut arena = ExprArena::new();
        let (Some(lhs), Some(_)) = (rule.lhs_template(&mut arena), rule.rhs_template(&mut arena))
        else {
            continue;
        };
        pairs += 1;
        let mut permutations = 1;
        let mut swaps = 0;
        while swaps < permutations {
            for leaves in [
                Leaves::Declared,
                Leaves::Coincident,
                Leaves::SeparateOccurrences,
                Leaves::WrongLiteral,
            ] {
                let mut graph = EGraph::new();
                let mut spelling = Spelling::new(leaves, swaps, rule.name());
                let node = spelling.fixture(&mut graph, arena.at(lhs));
                permutations = spelling.next_bit;
                let root = graph.add(node);
                let matched = rules.compare(
                    at,
                    &Snapshot::at(&graph, root),
                    &format!("{leaves:?} swaps={swaps}"),
                );
                if swaps == 0 && matches!(leaves, Leaves::Declared) {
                    assert!(matched, "{} must admit its own LHS", rule.name());
                }
                cases += 1;
                rejected += usize::from(!matched);
            }
            swaps += 1;
        }
    }
    assert_eq!(pairs, 65 + crate::search::math::laws::LAWS.len());
    assert!(rejected > 0, "no negative controls reached the matchers");
    std::println!("{pairs} paired rules, {cases} inputs, {rejected} rejections");
}

#[test]
fn power_guards_require_exact_exponents_and_preserve_recurrence_limits() {
    let rules = Implementations::runtime();
    let mut graph = EGraph::new();
    let args = [0, 1].map(|i| graph.add(ENode::Var(i)));
    let sum = graph.add(ENode::apply(OpKind::Add, &args));
    // Same producer and opcode throughout. Two neighboring representable
    // exponents separate true integer identities from nearby powers.
    for (exponent, special, recurrence) in [
        (2.0, true, false),
        (f32::from_bits(2.0f32.to_bits() + 1), false, false),
        (f32::from_bits(2.0f32.to_bits() + 5), false, false),
        (2.5, false, false),
        (3.0, false, true),
        (f32::from_bits(3.0f32.to_bits() + 1), false, false),
        (8.0, false, true),
        (9.0, false, false),
    ] {
        let n = graph.add(ENode::constant(exponent));
        let node = ENode::apply(OpKind::Pow, &[sum, n]);
        let root = graph.add(node);
        let target = Snapshot::at(&graph, root);
        for (name, expected) in [
            ("power-expand-2", special),
            ("expand-square", special),
            ("power-recurrence", recurrence),
        ] {
            assert_eq!(
                rules.compare(rules.named(name), &target, &format!("exponent {exponent}")),
                expected,
                "{name} {exponent}"
            );
        }
    }
}

// Training sees every candidate, including alternatives whose edits agree.
// A change of producer alphabet can change the learned key even when the
// default winner happens to be unchanged.
#[derive(Debug, PartialEq, Eq)]
struct Evidence {
    rows: Vec<(Site, Vec<u128>, u64)>,
    #[cfg(feature = "provenance-journal")]
    choice: Option<Box<binding::Selection>>,
}

impl Snapshot<'_> {
    fn ranked(
        &self,
        rules: &RuleSet,
        at: RuleIdx,
        weights: binding::Weights,
    ) -> (PredictedRewrite, Evidence) {
        let graph = self.graph;
        let member = self.member;
        let trace = Arc::new(Mutex::new(Vec::new()));
        let log = trace.clone();
        let model = SearchModel::default().with_binding_rank(move |row, key| {
            log.lock()
                .expect("binding log")
                .push((row.site, row.inputs.to_vec(), key));
            row.score
        });
        #[cfg(feature = "provenance-journal")]
        let capture = std::cell::Cell::new(None);
        let order = binding::Order {
            weights,
            trace: model.evaluator(),
            site: Some((rules.id(at), Group::of(member.class), 17)),
            #[cfg(feature = "provenance-journal")]
            capture: Some(&capture),
            ..binding::Order::FIRST
        };
        let action = rules
            .rule(at)
            .scheduled(graph, member, order)
            .expect("legal ranked edit");
        let plan = graph.predict_rewrite(&action, &mut Default::default());
        let evidence = Evidence {
            rows: trace.lock().expect("binding log").clone(),
            #[cfg(feature = "provenance-journal")]
            choice: capture.into_inner(),
        };
        (plan, evidence)
    }

    /// Capture the complete ranked stream under stable-first and stable-last
    /// pricing. Equal edits may correspond to distinct training examples.
    fn winners(&self, rules: &Implementations, name: &str, count: usize) -> [PredictedRewrite; 2] {
        let at = rules.named(name);
        assert!(rules.compare(at, self, "ranked bindings"));
        [0, 1].map(|from_end| {
            let weights = binding::Weights {
                from_end,
                ..Default::default()
            };
            let (reference, expected) = self.ranked(&rules.reference, at, weights);
            let (generated, actual) = self.ranked(&rules.generated, at, weights);
            assert_eq!(expected.rows.len(), count, "{name}, from_end={from_end}");
            assert_eq!(actual, expected, "{name}, from_end={from_end}");
            #[cfg(feature = "provenance-journal")]
            assert_eq!(
                actual.choice.expect("recorded binding").chosen,
                if from_end == 0 { 0 } else { count - 1 }
            );
            assert!(
                controls::same_wiring(&generated, &reference),
                "{name}, from_end={from_end}"
            );
            generated
        })
    }
}

#[test]
fn multiple_members_keep_both_binding_orders_and_their_training_keys() {
    let rules = Implementations::runtime();
    let mut graph = EGraph::new();
    let [a, b, c] = [0, 1, 2].map(|i| graph.add(ENode::Var(i)));
    let product = |a, b| ENode::apply(OpKind::Mul, &[a, b]);
    let ab = graph.add(product(a, b));
    let ac = graph.add(product(a, c));
    let bc = graph.add(product(b, c));
    // The first match uses the second left port. The later member is
    // ordered and has a different common factor.
    let first = graph.add(product(b, ac));
    let second = graph.add(product(a, bc));
    let rhs = graph.union(first, second);
    graph.rebuild();
    let node = ENode::apply(OpKind::Add, &[ab, rhs]);
    let root = graph.add(node);
    let target = Snapshot::at(&graph, root);
    let plans = target.winners(&rules, "factor", 2);
    for (plan, common) in plans.into_iter().zip([b, a]) {
        let root = plan.root.expect("factored root").index() - plan.base_classes;
        assert_eq!(plan.minted[root].children_slice()[0], common);
    }
    target.winners(&rules, "fma-fusion", 3);
}

#[test]
fn reciprocal_square_root_keeps_the_alternate_division_guard() {
    let rules = Implementations::runtime();
    let at = rules.named("recip-sqrt");
    let mut graph = EGraph::new();
    let x = graph.add(ENode::Var(0));
    let sqrt = graph.add(ENode::apply(OpKind::Sqrt, &[x]));
    let one = graph.add(ENode::constant(1.0));
    let two = graph.add(ENode::constant(2.0));
    let rsqrt = graph.add(ENode::apply(OpKind::Rsqrt, &[x]));
    // The declared LHS is Recip(Sqrt(x)). This spelling is admitted by a
    // second root guard and must reuse the existing result without growth.
    for (args, legal) in [
        ([one, sqrt], true),
        ([two, sqrt], false),
        ([sqrt, one], false),
        ([one, x], false),
    ] {
        let node = ENode::apply(OpKind::Div, &args);
        let root = graph.add(node);
        let target = Snapshot::at(&graph, root);
        assert_eq!(rules.compare(at, &target, "division"), legal);
        if legal {
            let weights = binding::Weights::default();
            let (_, expected) = target.ranked(&rules.reference, at, weights);
            let (plan, actual) = target.ranked(&rules.generated, at, weights);
            assert_eq!(actual, expected);
            assert_eq!(plan.root, Some(rsqrt));
            assert!(plan.minted.is_empty());
        }
    }
}

#[test]
fn reverse_angle_counts_all_witnesses_across_stale_product_ports() {
    use OpKind::{Add, Cos, Mul, Sin};
    let rules = Implementations::runtime();
    let mut g = EGraph::new();
    let [a, b] = [0, 1].map(|i| g.add(ENode::Var(i)));
    let zero = g.add(ENode::constant(0.0));
    let [a0, b0] = [a, b].map(|x| g.add(ENode::apply(Add, &[x, zero])));
    let sa = g.add(ENode::apply(Sin, &[a]));
    let cb = g.add(ENode::apply(Cos, &[b]));
    let [ca, ca0] = [a, a0].map(|x| g.add(ENode::apply(Cos, &[x])));
    let [sb, sb0] = [b, b0].map(|x| g.add(ENode::apply(Sin, &[x])));
    let [left, left_rev, right, right_rev] =
        [[sa, cb], [cb, sa], [ca0, sb0], [sb0, ca0]].map(|args| g.add(ENode::apply(Mul, &args)));
    let root = g.add(ENode::apply(Add, &[left_rev, right_rev]));
    let name = "reverse-angle-addition";
    assert!(!rules.compare(
        rules.named(name),
        &Snapshot::at(&g, root),
        "different angle classes"
    ));

    // Both products have two spellings. The root and its right product
    // still refer to the absorbed classes. Keep them stale during matching.
    g.union(left, left_rev);
    g.union(right, right_rev);
    g.union(ca, ca0);
    g.union(sb, sb0);
    let target = Snapshot::at(&g, root);
    assert_ne!(*target.member.node, g.canonical_node(*target.member.node));
    target.winners(&rules, name, 4);
    // Each equality adds another witness at the corresponding right port.
    // All 2 × 2 × 2 × 2 occurrences produce one and the same DAG.
    g.union(a, a0);
    Snapshot::at(&g, root).winners(&rules, name, 8);
    g.union(b, b0);
    let plans = Snapshot::at(&g, root).winners(&rules, name, 16);
    for plan in plans {
        assert_eq!(plan.minted[0], ENode::apply(Add, &[a, b]));
    }
}

#[test]
fn half_angle_tries_reverse_head_before_later_ordered_matches() {
    use OpKind::{Add, Cos, Mul, Sin, Sub};
    let rules = Implementations::runtime();
    let mut g = EGraph::new();
    let a = g.add(ENode::Var(0));
    let zero = g.add(ENode::constant(0.0));
    let a0 = g.add(ENode::apply(Add, &[a, zero]));
    let quarter = g.add(ENode::constant(std::f32::consts::FRAC_PI_2));
    let q = g.add(ENode::apply(Sub, &[quarter, a]));
    let [sa, sa0, cq, ca0, sq, ca] = [(Sin, a), (Sin, a0), (Cos, q), (Cos, a0), (Sin, q), (Cos, a)]
        .map(|(op, x)| g.add(ENode::apply(op, &[x])));
    let root = g.add(ENode::apply(Mul, &[sa0, ca0]));
    g.union(sa, sa0);
    g.union(sa, cq);
    g.union(ca0, sq);

    // The first ordered pair reads a and a+0, still distinct classes.
    // The reverse head matches q immediately. Only then does a+0 match.
    let name = "half-angle-product";
    let plans = Snapshot::at(&g, root).winners(&rules, name, 2);
    for (plan, x) in plans.into_iter().zip([q, a0]) {
        assert_eq!(plan.minted[0], ENode::apply(Add, &[x, x]));
    }
    // Both sine members now match both cosine members, plus the reverse
    // head. The raw children still mention a+0 but the edit must use a.
    g.union(ca0, ca);
    g.union(a, a0);
    assert_eq!(g.find(a0), a);
    for plan in Snapshot::at(&g, root).winners(&rules, name, 5) {
        assert_eq!(plan.minted[0], ENode::apply(Add, &[a, a]));
    }
}
