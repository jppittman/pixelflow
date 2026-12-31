//! `Node` as the read API: a node's payload and its children read together,
//! `match (n.get(), &*n.kids())`, and the arena's declarations keyed by identity.

use crate::ir::arena::{BufferDecl, BufferIdentity, UniformDecl, UniformIdentity};
use crate::ir::fold::{Binder, Bound, Fold, Monoid};
use crate::ir::{ExprArena, ExprData, ExprId, OpKind};

fn uniform(arena: &mut ExprArena, default: f32) -> ExprId {
    let slot = arena.declare_uniform(UniformDecl {
        id: UniformIdentity::mint(),
        default: Some(default),
    });
    arena.push_uniform(slot)
}

/// A `Tuple` over `arity` distinct leaves, and those leaves.
fn tuple(arena: &mut ExprArena, arity: usize) -> (ExprId, Vec<ExprId>) {
    let leaves: Vec<ExprId> = (0..arity)
        .map(|i| arena.push_const(i as f32 + 0.5))
        .collect();
    (arena.push_nary(OpKind::Tuple, &leaves), leaves)
}

#[test]
fn kids_equals_children_collected() {
    for arity in [0, 1, 2, 3, 4, 7] {
        let mut a = ExprArena::new();
        let (root, leaves) = tuple(&mut a, arity);
        let n = a.at(root);
        let kids: Vec<ExprId> = n.kids().iter().map(|k| a.id_of(*k)).collect();
        assert_eq!(kids, leaves, "arity {arity}");
        let children: Vec<_> = n.children().collect();
        assert_eq!(&*n.kids(), children.as_slice(), "arity {arity}");
    }
}

#[test]
fn kids_binds_a_binary_op_by_slice_pattern() {
    let mut a = ExprArena::new();
    let x = a.push_var(0);
    let y = a.push_var(1);
    let add = a.push_binary(OpKind::Add, x, y);
    let n = a.at(add);
    match (n.get(), &*n.kids()) {
        (ExprData::Op(OpKind::Add), &[l, r]) => {
            assert_eq!(*l, ExprData::Var(0));
            assert_eq!(*r, ExprData::Var(1));
        }
        other => panic!("a binary Add, got {other:?}"),
    }
}

#[test]
fn kids_binds_a_fold_body_then_its_value_bounds() {
    let mut a = ExprArena::new();
    let i = Binder::from_slot(0).expect("a binder slot");
    let acc = Binder::from_slot(1).expect("acc binder slot");
    let init = a.push_const(0.0);
    let step = a.push_var(i.var());
    let lo = uniform(&mut a, 1.0);
    let hi = uniform(&mut a, 4.0);
    let fold = a.push_fold(
        Fold::new(i, acc),
        [Bound::Value(lo), Bound::Value(hi)],
        [init, step],
    );
    let n = a.at(fold);
    match (n.get(), &*n.kids()) {
        (ExprData::Fold(h), &[i0, s0, ref values @ ..]) => {
            assert_eq!(h.arity(), 4);
            assert_eq!(a.id_of(i0), init);
            assert_eq!(a.id_of(s0), step);
            let values: Vec<ExprId> = values.iter().map(|v| a.id_of(*v)).collect();
            assert_eq!(values, [lo, hi]);
        }
        other => panic!("a fold, got {other:?}"),
    }
}

#[test]
fn kids_binds_a_variadic_tuple_of_zero_and_of_five() {
    for arity in [0, 5] {
        let mut a = ExprArena::new();
        let (root, _) = tuple(&mut a, arity);
        let n = a.at(root);
        match (n.get(), &*n.kids()) {
            (ExprData::Op(OpKind::Tuple), kids @ ([] | [_, _, _, _, ..])) => {
                assert_eq!(kids.len(), arity);
            }
            other => panic!("a {arity}-ary Tuple, got {other:?}"),
        }
    }
}

#[test]
fn kind_reads_the_payload() {
    let mut a = ExprArena::new();
    let x = a.push_var(0);
    let c = a.push_const(2.0);
    let u = uniform(&mut a, 3.0);
    let buffer = a.declare_buffer(BufferDecl {
        id: BufferIdentity::mint(),
        width: 4,
        height: 4,
    });
    let b = a.push_buffer(buffer);
    let xc = a.push_binary(OpKind::Mul, x, c);
    let sqrt = a.push_unary(OpKind::Sqrt, xc);
    let body = a.push_var(Binder::from_slot(0).expect("a binder slot").var());
    let fold = a.push_monoid_fold(
        (Monoid::SUM, Binder::from_slot(0).expect("a binder slot")),
        [Bound::Lit(0), Bound::Value(u)],
        body,
    );
    let (tuple, _) = tuple(&mut a, 5);
    let expected = [
        (x, OpKind::Var),
        (c, OpKind::Const),
        (u, OpKind::Uniform),
        (b, OpKind::Buffer),
        (xc, OpKind::Mul),
        (sqrt, OpKind::Sqrt),
        (body, OpKind::Var),
        (fold, OpKind::Reduce),
        (tuple, OpKind::Tuple),
    ];
    for (id, kind) in expected {
        assert_eq!(a.at(id).kind(), kind, "{}", a.display(id));
    }
}

#[test]
fn declaring_one_uniform_twice_is_one_slot() {
    let mut a = ExprArena::new();
    let decl = UniformDecl {
        id: UniformIdentity::mint(),
        default: Some(0.25),
    };
    let first = a.declare_uniform(decl);
    let len = a.uniforms().len();
    assert_eq!(a.declare_uniform(decl), first);
    assert_eq!(a.uniforms().len(), len);
}

#[test]
fn declaring_one_buffer_twice_is_one_slot() {
    let mut a = ExprArena::new();
    let decl = BufferDecl {
        id: BufferIdentity::mint(),
        width: 8,
        height: 2,
    };
    let first = a.declare_buffer(decl);
    let len = a.buffers().len();
    assert_eq!(a.declare_buffer(decl), first);
    assert_eq!(a.buffers().len(), len);
}

#[test]
#[should_panic(expected = "disagree on default")]
fn one_uniform_identity_with_two_defaults_is_refused() {
    let mut a = ExprArena::new();
    let id = UniformIdentity::mint();
    let _ = a.declare_uniform(UniformDecl {
        id,
        default: Some(1.0),
    });
    let _ = a.declare_uniform(UniformDecl {
        id,
        default: Some(2.0),
    });
}

#[test]
#[should_panic(expected = "disagree on extents")]
fn one_buffer_identity_with_two_extents_is_refused() {
    let mut a = ExprArena::new();
    let id = BufferIdentity::mint();
    let _ = a.declare_buffer(BufferDecl {
        id,
        width: 4,
        height: 4,
    });
    let _ = a.declare_buffer(BufferDecl {
        id,
        width: 4,
        height: 8,
    });
}
