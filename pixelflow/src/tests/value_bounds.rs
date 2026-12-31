//! A fold's bound may be a term, and every public walker takes it.
//!
//! A bound that is a value is a child of its `Reduce`, after the body
//! (docs/language/2026-10-20-a-bound-is-a-value.md §3.1), so each reader of
//! the arena that follows children must follow it, and each copier must carry
//! it. This file builds one fold with a value bound that is deeper than its
//! body, so a walker that read the body alone would answer differently, and
//! asks the public API about it. The rooted variance walk is pinned in the
//! crate's own unit tests.

use crate::ir::ExprData;
use crate::ir::arena::{Axis, ExprArena, ExprId};
use crate::ir::fold::{Binder, Bound, Fold, Monoid};
use crate::ir::passes::{legalize_back, legalize_front};
use crate::ir::variance::Variance;
use crate::ir::{Kernel, Lit, OpKind, Uniform};

/// The `slot`-th binder.
fn binder(slot: u8) -> Binder {
    Binder::from_slot(slot).expect("a binder slot")
}

/// The fixture: an outer `Σ_{j<3}` (slot 1) around an inner `Σ_{i<t}` (slot 0)
/// whose upper bound is the term `t = (j + u) + 2`, deeper than the body
/// `i·Y`. The inner bound reads the enclosing index and a uniform, which L3
/// admits.
struct Fixture {
    arena: ExprArena,
    outer: ExprId,
    inner: ExprId,
    body: ExprId,
    bound: ExprId,
}

fn fixture() -> Fixture {
    fixture_counting(2.0)
}

/// The fixture with its uniform `u` declared holding `default`.
fn fixture_counting(default: f32) -> Fixture {
    let mut arena = ExprArena::new();
    let decl = arena.declare_uniform(Uniform::new(default).decl());
    let u = arena.push_uniform(decl);
    let y = arena.push_var(Axis::Y.var());
    let i = arena.push_var(binder(0).var());
    let j = arena.push_var(binder(1).var());
    let body = arena.push_binary(OpKind::Mul, i, y);
    let reads = arena.push_binary(OpKind::Add, j, u);
    let two = arena.push_const(2.0);
    let bound = arena.push_binary(OpKind::Add, reads, two);
    let inner = arena.push_monoid_fold(
        (Monoid::SUM, binder(0)),
        [Bound::Lit(0), Bound::Value(bound)],
        body,
    );
    let outer = arena.push_monoid_fold(
        (Monoid::SUM, binder(1)),
        [Bound::Lit(0), Bound::Lit(3)],
        inner,
    );
    Fixture {
        arena,
        outer,
        inner,
        body,
        bound,
    }
}

/// Whether `copy`'s `root` is the fixture's term and its inner fold's upper
/// bound is still a value.
fn is_the_fixture(copy: &ExprArena, root: ExprId, fixture: &Fixture) -> bool {
    let outer = copy.at(root);
    let (ExprData::Fold(_), &[_, outer_step, ..]) = (outer.get(), &*outer.kids()) else {
        return false;
    };
    let (_, &[inner_node, _]) = (outer_step.get(), &*outer_step.kids()) else {
        return false;
    };
    let (ExprData::Fold(header), &[_, _, ref values @ ..]) =
        (inner_node.get(), &*inner_node.kids())
    else {
        return false;
    };
    let (_, hi) = header.attach(values.iter().copied());
    matches!(hi, Bound::Value(_)) && copy.subtree_eq(root, &fixture.arena, fixture.outer)
}

/// Every reader that follows children follows a value bound: it counts the
/// bound's depth and nodes, finds a `Var` or a degenerate term only the bound
/// holds, and every copier carries it as a value.
#[test]
fn every_walker_takes_a_value_bound() {
    let f = fixture();
    let a = &f.arena;
    assert_eq!(a.depth(f.bound), 3);
    assert_eq!(a.depth(f.body), 2);
    assert_eq!(a.depth(f.inner), a.depth(f.bound) + 1);
    assert!(
        a.node_count_subtree(f.inner)
            > a.node_count_subtree(f.body) + a.node_count_subtree(f.bound),
        "the bound's nodes are the fold's"
    );

    let mut only_in_the_bound = ExprArena::new();
    let one = only_in_the_bound.push_const(1.0);
    let index = only_in_the_bound.push_var(binder(1).var());
    let var_fold = only_in_the_bound.push_monoid_fold(
        (Monoid::SUM, binder(0)),
        [Bound::Lit(0), Bound::Value(index)],
        one,
    );
    assert!(only_in_the_bound.has_var(var_fold));

    let mut degenerate = ExprArena::new();
    let u = degenerate.declare_uniform(Uniform::new(2.0).decl());
    let count = degenerate.push_uniform(u);
    let zero = degenerate.push_const(0.0);
    let div = degenerate.push_binary(OpKind::Div, count, zero);
    let one = degenerate.push_const(1.0);
    let bad = degenerate.push_monoid_fold(
        (Monoid::SUM, binder(0)),
        [Bound::Lit(0), Bound::Value(div)],
        one,
    );
    assert!(degenerate.has_degenerate(bad));

    let mut spliced = ExprArena::new();
    let root = spliced.splice(a, f.outer);
    assert!(is_the_fixture(&spliced, root, &f), "splice");

    let (compact, root) = a.compact(f.outer);
    assert!(is_the_fixture(&compact, root, &f), "compact");

    let mut rebuilt = ExprArena::new();
    let root = rebuilt.splice_term(a.term(f.outer));
    assert!(is_the_fixture(&rebuilt, root, &f), "splice_term of a term");

    let kernel = Kernel::from_parts(a.clone(), f.outer);
    let mut reopened = ExprArena::new();
    let root = reopened.splice_term(kernel.term());
    assert!(
        is_the_fixture(&reopened, root, &f),
        "from_parts and splice_term"
    );

    // `fmt_expr`'s own spelling: the header with `_` for the child it stands
    // for, then the body, then the bound.
    assert_eq!(
        format!("{}", a.display(f.inner)),
        "reduce[fold_4,6[0.._)](Const(0), add(mul(Var(4), Var(1)), Var(6)), add(add(Var(5), Uniform(0)), Const(2)))",
        "the bound is printed after init and step"
    );
}

/// Substituting a coordinate rewrites the body that reads it and leaves a bound
/// that reads none alone: the same node. (The caller's shape: coordinates, not
/// a slot a nested fold binds.)
#[test]
fn substituting_a_coordinate_leaves_a_bound_alone() {
    let mut f = fixture();
    let c = f.arena.push_const(5.0);
    let root = f.arena.substitute_vars_with(f.outer, &[(Axis::Y.var(), c)]);
    let outer = f.arena.at(root);
    let (ExprData::Fold(_), &[_, outer_step, ..]) = (outer.get(), &*outer.kids()) else {
        panic!("a fold, got {}", f.arena.display(root));
    };
    let (_, &[inner, _]) = (outer_step.get(), &*outer_step.kids()) else {
        panic!("expected Add(inner, acc)");
    };
    let (ExprData::Fold(header), &[_, step, ref values @ ..]) = (inner.get(), &*inner.kids())
    else {
        panic!("a fold, got {}", f.arena.display(f.arena.id_of(inner)));
    };
    let (_, hi) = header.attach(values.iter().copied());
    assert_eq!(
        hi,
        Bound::Value(f.arena.at(f.bound)),
        "the bound is the same node"
    );
    assert_ne!(step, f.arena.at(f.body), "the body read Y");
    assert!(!f.arena.has_var(c));
}

/// A key is a fold's header and its children's keys, and a bound that is a
/// value is the header's marker and a child. The shape is one canonical form
/// however the uniform it reads is set (one compiled program for every count),
/// and two instances of that uniform are two kernels: the instance is in the
/// kernel's identity, the default only in the block.
#[test]
fn a_value_bounded_kernel_has_a_key() {
    let (one, other) = (fixture_counting(2.0), fixture_counting(9.0));
    let (shape_one, shape_other) = (
        one.arena.term(one.outer).canonical(),
        other.arena.term(other.outer).canonical(),
    );
    assert_eq!(shape_one.key, shape_other.key);
    assert_ne!(shape_one.uniforms, shape_other.uniforms);
    assert_ne!(
        one.arena.term(one.outer).key(),
        other.arena.term(other.outer).key()
    );
    assert_eq!(
        one.arena.term(one.outer).key(),
        one.arena.term(one.outer).key(),
        "and a key is a function of its kernel"
    );
}

/// A bound that reads a binder no fold around it binds makes the term open: the
/// inner fold alone is open in the enclosing index, and the fixture, which
/// binds it, is closed.
#[test]
fn a_bound_reading_a_free_binder_makes_the_term_open() {
    let f = fixture();
    assert_eq!(f.arena.free_index(f.inner), Some(binder(1).var()));
    assert_eq!(f.arena.free_index(f.outer), None);
}

/// L4 at the public function: the inner fold varies with its body less its
/// index and with its bound, unmasked, so it reads Y and the enclosing index;
/// the outer binds that, and reads Y.
#[test]
fn variance_follows_l4_at_the_public_api() {
    let f = fixture();
    let v = crate::ir::variance::table(f.arena.dag());
    assert_eq!(
        v[f.arena.at(f.inner)],
        Variance::Y.union(Variance::from_var(binder(1).var()))
    );
    assert_eq!(v[f.arena.at(f.outer)], Variance::Y);
}

/// A constant that names a count is the fold's data however the caller spelled
/// it, and one that names none is a value the fold keeps.
#[test]
fn a_constant_bound_is_read_where_it_is_pushed() {
    let mut a = ExprArena::new();
    let body = a.push_var(binder(0).var());
    let four = a.push_lit(Lit::Real(4.0));
    let by_term = a.push_monoid_fold(
        (Monoid::SUM, binder(0)),
        [Bound::Lit(0), Bound::Value(four)],
        body,
    );
    let by_literal = a.push_monoid_fold(
        (Monoid::SUM, binder(0)),
        [Bound::Lit(0), Bound::Lit(4)],
        body,
    );
    assert_eq!(by_term, by_literal);
    let half = a.push_lit(Lit::Real(0.5));
    let kept = a.push_monoid_fold(
        (Monoid::SUM, binder(0)),
        [Bound::Lit(0), Bound::Value(half)],
        body,
    );
    assert_ne!(kept, by_literal);
    assert_eq!(a.at(kept).known_range(), None);
}

/// `over_values` is the user's door to a value bound: a uniform count is one
/// `Reduce` whose `hi` is a child, not a literal.
#[test]
fn over_values_is_public() {
    let count = Uniform::new(8.0);
    let sum = Kernel::over_values(Monoid::SUM, &Kernel::constant(0.0), &count.kernel(), |i| {
        i.clone()
    });
    let header = sum.root().fold_header();
    assert_eq!(header.lo(), Bound::Lit(0));
    assert!(matches!(header.hi(), Bound::Value(_)));
    assert_eq!(sum.uniforms(), [count.decl()]);
}

/// Until bounds are `Int`, a bound is a leaf: arithmetic is refused by name at
/// the public surface, where a bound could round into the domain.
#[test]
#[should_panic(expected = "BoundArithmetic")]
fn over_values_refuses_arithmetic_at_the_public_surface() {
    let count = Uniform::new(8.0).kernel();
    let hi = count.add(&Kernel::constant(1.0));
    let _refused = Kernel::over_values(Monoid::SUM, &Kernel::constant(0.0), &hi, |i| i.clone());
}

/// A fold a user built with a value bound leaves `legalize` inside its guard,
/// and nothing else reads it: `If(dom, If(lo < hi, fold, identity), NaN)`.
#[test]
fn legalize_guards_what_over_values_built() {
    let count = Uniform::new(8.0);
    let sum = Kernel::over_values(Monoid::SUM, &Kernel::constant(0.0), &count.kernel(), |i| {
        Kernel::x().mul(i)
    });
    let mut arena = ExprArena::new();
    let root = arena.splice_term(sum.term());
    let (legalized, root) = legalize_front(&arena, root).expect("a kernel with no Dwrt");
    let (legalized, root) = legalize_back(&legalized, root, &|_| false);

    let reachable = reachable(&legalized, root);
    let valued: Vec<ExprId> = reachable
        .iter()
        .copied()
        .filter(|id| {
            let n = legalized.at(*id);
            let ExprData::Fold(header) = *n else {
                return false;
            };
            matches!(header.hi(), Bound::Value(_))
        })
        .collect();
    let [fold] = valued[..] else {
        panic!("one fold with a value bound, got {valued:?}");
    };
    let readers: Vec<ExprId> = reachable
        .iter()
        .copied()
        .filter(|id| {
            legalized
                .at(*id)
                .children()
                .any(|child| legalized.id_of(child) == fold)
        })
        .collect();
    let [reader] = readers[..] else {
        panic!("the fold has one reader, got {readers:?}");
    };
    let guard = legalized.at(reader);
    let (ExprData::Op(OpKind::If), &[_, arm, _]) = (guard.get(), &*guard.kids()) else {
        panic!("read by {}", legalized.display(reader));
    };
    assert_eq!(
        arm,
        legalized.at(fold),
        "as the true arm of the guard around the range test"
    );
}

/// The nodes reachable from `root`.
fn reachable(arena: &ExprArena, root: ExprId) -> Vec<ExprId> {
    let mut seen = arena.dag().side_table(false);
    let mut stack = vec![arena.at(root)];
    let mut order = Vec::new();
    while let Some(n) = stack.pop() {
        if !std::mem::replace(&mut seen[n], true) {
            order.push(arena.id_of(n));
            stack.extend(n.children());
        }
    }
    order
}
