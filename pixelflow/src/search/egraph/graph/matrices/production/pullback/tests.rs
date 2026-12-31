use super::*;
use crate::ir::OpKind::{Add, Max, Neg, Sin, Sub};
use crate::search::egraph::{RewriteTarget, Saturation};

fn key(s: &Saturation, t: RewriteTarget) -> Atoms {
    let member = s.node_for_tag(t.class_id, t.tag).unwrap();
    let action = s.resolve(t, member).unwrap();
    let edit = BoundEdit {
        graph: s.graph(),
        target: t,
        rules: s.rules(),
        member,
        action: &action,
        remaining: 2,
    };
    let k = edit.transformation_key();
    assert!(k.windows(2).all(|w| w[0].0 < w[1].0));
    assert_eq!(k[0], (vec![2, 0], s.rules().id(t.rule_idx).get()));
    k
}

fn target(s: &Saturation, at: EClassId, rule: &str) -> Option<RewriteTarget> {
    s.find_rewrite_matches()
        .into_iter()
        .find(|t| t.class_id == s.find(at) && s.rules().id(t.rule_idx) == RuleId::from_label(rule))
}

fn exposed(k: &Atoms, rule: &str) -> bool {
    k.iter()
        .any(|(path, id)| path[0] == 3 && *id == RuleId::from_label(rule).get())
}

const FIRST: &str = "canonicalize(Sub)";
const SECOND: &str = "inverse-annihilation(Sub)";

#[test]
fn two_real_commits_make_zero_reachable_in_the_shared_class() {
    let mut s = Saturation::over(RuleSet::runtime());
    let x = s.add(ENode::Var(0));
    let y = s.add(ENode::Var(1));
    let z = s.add(ENode::apply(Sin, &[x]));
    let decoy = s.add(ENode::apply(Sub, &[x, y]));
    let good = s.add(ENode::apply(Sub, &[z, z]));
    let parent = s.add(ENode::apply(Max, &[decoy, good]));
    let other = s.add(ENode::apply(Add, &[x, good]));
    let zero = s.add(ENode::constant(0.0));
    let collapsed = s.add(ENode::apply(Max, &[decoy, zero]));
    let bad = target(&s, decoy, FIRST).unwrap();
    let one = target(&s, good, FIRST).unwrap();
    assert_ne!(bad.tag, one.tag);
    assert!(!exposed(&key(&s, bad), SECOND));
    assert!(exposed(&key(&s, one), SECOND));
    assert!(target(&s, good, SECOND).is_none());
    assert!(s.apply_single_rule(one.rule_idx, one.class_id, one.tag));
    assert!(!s.contains_const(good, 0.0));
    assert_ne!(s.find(parent), s.find(collapsed));
    let two = target(&s, good, SECOND).unwrap();
    let repeated = target(&s, good, FIRST).unwrap();
    assert!(!exposed(&key(&s, repeated), SECOND));
    assert!(s.apply_single_rule(two.rule_idx, two.class_id, two.tag));
    assert_eq!(s.application_count(), 2);
    assert!(s.contains_const(good, 0.0));
    // Rebuilding queues only the merged class (#1106). Read the
    // shared producers via find, even in existing parents with stale IDs.
    let wire = |c| s.canonical_node(*s.nodes(c).next().unwrap());
    assert_eq!(wire(parent), wire(collapsed));
    assert!(target(&s, other, "identity(Add)").is_some());
    assert!(!s.contains_const(decoy, 0.0));
}

#[test]
fn swap_pullback_checks_all_ordered_assignments() {
    let test = Equality(0, 2);
    let pulled = test.pull(&[1, 0, 2, 3]);
    assert_eq!(pulled, Equality(1, 2));
    let mut rows = 0;
    let mut states = std::collections::BTreeSet::new();
    for word in 0..256 {
        let original: [u8; 4] = std::array::from_fn(|i| ((word >> (i * 2)) & 3) as u8);
        if original[0] == original[1] {
            continue;
        }
        let mut swapped = original;
        swapped.swap(0, 1);
        assert_eq!(test.holds(&swapped), pulled.holds(&original));
        states.insert((test.holds(&original), pulled.holds(&original)));
        rows += 1;
    }
    assert_eq!((rows, states.len()), (192, 3));
}

#[test]
fn no_credit_for_unknown_operands_and_replaying_a_member() {
    let mut s = Saturation::over(RuleSet::runtime());
    let x = s.add(ENode::Var(0));
    let y = s.add(ENode::Var(1));
    let a = s.add(ENode::apply(Sub, &[x, y]));
    let t = target(&s, a, FIRST).unwrap();
    assert!(!exposed(&key(&s, t), SECOND));
    assert!(s.apply_single_rule(t.rule_idx, t.class_id, t.tag));
    assert!(target(&s, a, SECOND).is_none());
    let t = target(&s, a, FIRST).unwrap();
    assert!(!exposed(&key(&s, t), SECOND));
    assert!(!s.apply_single_rule(t.rule_idx, t.class_id, t.tag));
}

#[test]
fn aliases_survive_renumbering_and_use_live_congruence() {
    fn check(pad: u8) -> Atoms {
        let mut s = Saturation::over(RuleSet::runtime());
        for i in 2..pad {
            s.add(ENode::Var(i));
        }
        let x = s.add(ENode::Var(0));
        let y = s.add(ENode::Var(1));
        let a = s.add(ENode::apply(Sub, &[x, y]));
        let from = target(&s, a, FIRST).unwrap();
        let before = key(&s, from);
        assert!(!exposed(&before, SECOND));
        s.union(x, y);
        s.rebuild();
        let t = target(&s, a, FIRST).unwrap();
        let after = key(&s, t);
        assert!(exposed(&after, SECOND));
        assert_ne!(before, after);
        after
    }
    assert_eq!(check(2), check(5));
}

#[test]
fn an_already_available_head_is_not_a_new_opportunity() {
    let mut s = Saturation::over(RuleSet::runtime());
    let x = s.add(ENode::Var(0));
    let a = s.add(ENode::apply(Sub, &[x, x]));
    let nx = s.add(ENode::apply(Neg, &[x]));
    let b = s.add(ENode::apply(Add, &[nx, x]));
    s.union(a, b);
    s.rebuild();
    assert!(target(&s, a, SECOND).is_some());
    let t = target(&s, a, FIRST).unwrap();
    assert!(!exposed(&key(&s, t), SECOND));
}

#[test]
fn bindings_preserve_typed_producer_order() {
    let mut s = Saturation::over(RuleSet::runtime());
    let [x, y] = [0, 1].map(|i| s.add(ENode::Var(i)));
    let xy = s.add(ENode::apply(Sub, &[x, y]));
    let yx = s.add(ENode::apply(Sub, &[y, x]));
    assert_ne!(
        key(&s, target(&s, xy, FIRST).unwrap()),
        key(&s, target(&s, yx, FIRST).unwrap())
    );
}

#[test]
fn guarded_templates_remain_with_the_real_matcher() {
    fn check(kind: OpKind) -> bool {
        let mut s = Saturation::over(RuleSet::runtime());
        let x = s.add(ENode::Var(0));
        let y = s.add(ENode::apply(kind, &[x]));
        let root = s.add(ENode::apply(OpKind::Sqrt, &[y]));
        let square = s.add(ENode::apply(OpKind::Mul, &[root, root]));
        target(&s, square, "square-sqrt").is_some()
    }
    assert!(check(OpKind::Abs));
    assert!(!check(Neg));
    assert!(FAMILIES.values().all(|f| {
        f.products
            .iter()
            .all(|p| p.later != RuleId::from_label("square-sqrt"))
    }));
}

/// Compare every certificate produced on distinct and coincident bindings
/// with one real commit, rebuild, and a fresh scan of that exact class.
#[test]
fn every_exposure_replays_through_the_runtime_vocabulary() {
    let mut verified = std::collections::BTreeSet::new();
    let mut count = 0;
    for first in &PROGRAMS.rules {
        let Some((schema, _)) = &first.program else {
            continue;
        };
        let id = RuleId::of(first.declaration.as_ref());
        for alias in [0, 1, 2, 3, 4] {
            let mut s = Saturation::over(RuleSet::runtime());
            let mut nodes = Vec::new();
            for col in &schema.lhs.cols {
                let n = match col {
                    Column::Gate(op, ports) => {
                        ENode::apply(*op, &ports.iter().map(|&i| nodes[i]).collect::<Vec<_>>())
                    }
                    Column::Literal(l) => ENode::Const(*l),
                    Column::Input(i) => {
                        let v = schema.lhs.variables[*i];
                        ENode::Var(if alias == 0 || alias == v { 0 } else { v })
                    }
                };
                nodes.push(s.add(n));
            }
            let root = nodes[schema.lhs.root()];
            let Some(t) = s
                .find_rewrite_matches()
                .into_iter()
                .find(|t| t.class_id == root && s.rules().id(t.rule_idx) == id)
            else {
                continue;
            };
            let atoms = key(&s, t);
            let mut offered = atoms.iter().filter(|(path, _)| path[0] == 3).peekable();
            if offered.peek().is_none() {
                continue;
            }
            let p = s
                .preview_predicted_rewrite(&t)
                .expect("missing legal edit preview");
            let wiring = FAMILIES[&id]
                .columns(&p)
                .expect("claimed an unbound exposure");
            assert!(s.apply_single_rule(t.rule_idx, t.class_id, t.tag));
            let matches = s.find_rewrite_matches();
            for (path, later) in offered {
                let at = s.find(wiring[usize::from(path[1])]);
                assert!(
                    matches
                        .iter()
                        .any(|m| m.class_id == at && s.rules().id(m.rule_idx).get() == *later),
                    "missing projected match after {} at {path:?}",
                    first.declaration.name()
                );
                verified.insert((id, *later));
                count += 1;
            }
        }
    }
    assert!(verified.contains(&(RuleId::from_label(FIRST), RuleId::from_label(SECOND).get())));
    assert!(verified.contains(&(
        RuleId::from_label("canonicalize(Div)"),
        RuleId::from_label("inverse-annihilation(Div)").get()
    )));
    std::println!(
        "verified {count} exposure(s) from {} ordered pair(s)",
        verified.len()
    );
}
