//! What inserting a term into an e-graph is entitled to, pinned.
//!
//! These are the tests that had nowhere to live before: insertion was two
//! private functions with different failure modes, so "which ops may a
//! macro-tier graph hold?" and "does inserting spend budget on unreachable
//! nodes?" were properties of whichever helper a call site happened to call.
//! Naming the boundary is what makes them assertable.

use crate::ir::arena::{BufferDecl, BufferIdentity, UniformDecl, UniformIdentity};
use crate::ir::{ExprArena, ExprData, Kernel, KernelStore, OpKind};
use crate::search::egraph::native::{Declined, EGraph, Vocabulary, insert, inserted_class_count};
use crate::search::runtime::optimize_runtime;

/// A fresh uniform declaration with the given default.
fn uniform(default: f32) -> UniformDecl {
    UniformDecl {
        id: UniformIdentity::mint(),
        default: Some(default),
    }
}

/// A uniform inserts as a leaf of its own, and one identity is one e-class
/// however many leaves name it — the same hash-consing a `Buffer` gets — while
/// two instances with equal defaults stay two classes.
#[test]
fn uniform_inserts_and_hash_conses_by_identity() {
    let same = uniform(1.0);
    let other = uniform(1.0);
    let mut arena = ExprArena::new();
    let a = {
        let slot = arena.declare_uniform(same);
        arena.push_uniform(slot)
    };
    let b = {
        let slot = arena.declare_uniform(same);
        arena.push_uniform(slot)
    };
    let c = {
        let slot = arena.declare_uniform(other);
        arena.push_uniform(slot)
    };
    assert_eq!(arena.uniforms().len(), 2, "one slot per identity");
    let ab = arena.push_binary(OpKind::Add, a, b);
    let root = arena.push_binary(OpKind::Add, ab, c);

    let mut eg = EGraph::new();
    let class = insert(arena.term(root), &mut eg, Vocabulary::Runtime).expect("uniforms insert");
    let ca = insert(arena.term(a), &mut eg, Vocabulary::Runtime).expect("insert");
    let cb = insert(arena.term(b), &mut eg, Vocabulary::Runtime).expect("insert");
    let cc = insert(arena.term(c), &mut eg, Vocabulary::Runtime).expect("insert");
    assert_eq!(eg.find(ca), eg.find(cb), "one instance is one e-class");
    assert_ne!(eg.find(ca), eg.find(cc), "two instances are two e-classes");
    let _ = class;
    // The macro tier holds it too: a uniform is not a runtime-only op.
    let mut eg = EGraph::new();
    assert!(insert(arena.term(root), &mut eg, Vocabulary::Templates).is_ok());
}

/// The macro tier must not hold mask or integer-domain ops.
///
/// This is a soundness rule, not a preference: that e-graph runs at
/// macro-expansion time, BEFORE composition, where resolving the `Dwrt` nodes
/// these ops travel with is wrong (a leaf's `DX` is 1 only until an enclosing
/// `.at()` warp scales it — the fonts' density-dependent AA ramp broke exactly
/// this way when these ops were briefly global). It lived only in a comment
/// until [`Vocabulary`] gave it a name.
#[test]
fn templates_vocabulary_refuses_the_runtime_only_ops() {
    for kind in [
        OpKind::BitAnd,
        OpKind::BitOr,
        OpKind::TruncToInt,
        OpKind::IntToFloat,
        OpKind::IAdd,
        OpKind::Shl,
        OpKind::Shr,
        OpKind::Bits,
        OpKind::Float,
        OpKind::BitXor,
        OpKind::ISub,
        OpKind::IMul,
        OpKind::IMin,
        OpKind::IMax,
        OpKind::Sar,
        OpKind::UAddSat,
        OpKind::UMin,
        OpKind::BitMatXor,
        OpKind::BitMatOr,
    ] {
        assert!(
            !Vocabulary::Templates.admits(kind),
            "{kind:?} must not be holdable by a macro-tier e-graph — it is \
             unsound before composition"
        );
        assert!(
            Vocabulary::Runtime.admits(kind),
            "{kind:?} must be holdable by a runtime-tier e-graph, or the \
             production frame kernel loses CSE across its channels"
        );
    }
}

/// `Gather` is holdable in both tiers but nameable by no rewrite template —
/// its whole participation is hash-consing CSE.
#[test]
fn gather_is_holdable_everywhere_and_nameable_nowhere() {
    assert!(Vocabulary::Templates.admits(OpKind::Gather));
    assert!(Vocabulary::Runtime.admits(OpKind::Gather));
    assert!(
        !crate::search::egraph::native::ops::template_may_name(OpKind::Gather),
        "a rewrite template must not be able to name Gather"
    );
}

/// Insertion walks what is reachable from the root, not what the arena
/// happens to hold.
///
/// An append-only arena rewritten in place carries abandoned nodes. Inserting
/// those spends `max_minted` — a budget dimension — on an expression nobody
/// asked about, making saturation a function of allocation history. Callers
/// used to compact first to avoid it; now they do not have to.
#[test]
fn insertion_ignores_unreachable_nodes() {
    let mut arena = ExprArena::new();
    let x = arena.push_var(0);
    let y = arena.push_var(1);
    let root = arena.push_binary(OpKind::Add, x, y);

    // Abandoned: built, then never referenced from `root`.
    let g = arena.push_var(2);
    let _garbage = arena.push_binary(OpKind::Mul, g, g);

    assert_eq!(arena.len(), 5, "arena holds the garbage");
    assert_eq!(
        inserted_class_count(arena.term(root)),
        3,
        "but only 3 are reachable"
    );

    let mut eg = EGraph::new();
    let _ = insert(arena.term(root), &mut eg, Vocabulary::Templates).expect("insert");
    assert_eq!(
        eg.num_classes(),
        3,
        "the e-graph must hold only the reachable expression"
    );
}

/// A term the vocabulary cannot express is declined, never a panic: the caller
/// compiles it unoptimized, which is always available because optimization is
/// never required for correctness.
#[test]
fn unrepresentable_input_declines_rather_than_panicking() {
    let mut arena = ExprArena::new();
    let x = arena.push_var(0);
    let w = arena.push_unary(OpKind::Bits, x);
    let masked = arena.push_binary(OpKind::BitAnd, w, w);
    let mut eg = EGraph::new();
    assert_eq!(
        insert(arena.term(masked), &mut eg, Vocabulary::Templates),
        Err(Declined::Op(OpKind::BitAnd))
    );
}

/// A `Param` is holdable or not *according to the vocabulary*, which is the
/// question `Vocabulary` exists to answer.
///
/// `Templates` holds the slot, so it inserts as the opaque leaf `ENode::Param`,
/// alongside `Buffer` and `Uniform`. `Runtime` declines it: the term then
/// compiles as written, and the JIT emitter panics on the slot.
///
/// Both halves are asserted here because the interesting property is the
/// *difference*: a test that only checked the `Runtime` half would pass just
/// as well against a blanket refusal of `Param` under every vocabulary.
#[test]
fn a_param_is_held_by_the_macro_vocabulary_and_declined_by_the_runtime_one() {
    let mut arena = ExprArena::new();
    let p = arena.push_param(3);

    let mut templates = EGraph::new();
    assert!(
        insert(arena.term(p), &mut templates, Vocabulary::Templates).is_ok(),
        "`Templates` must hold an unbound slot"
    );

    let mut runtime = EGraph::new();
    assert_eq!(
        insert(arena.term(p), &mut runtime, Vocabulary::Runtime),
        Err(Declined::Param(3)),
        "`Runtime` must decline a `Param`: it has no value"
    );
}

/// A reference the graph was not told is a unit is declined, not mishandled.
/// The runtime tier's unit walk admits each unit it holds the body of
/// (`EGraph::admit_unit`, crate-private — its own test is in `insert.rs`), and
/// only then does a `Ref` insert, as a leaf varying as its referent does.
/// A graph nobody told — any vocabulary, any caller outside that walk — has no
/// variance to give the leaf, and must say so rather than insert one it
/// cannot reason about.
#[test]
fn a_reference_is_declined_by_every_vocabulary() {
    let named = Kernel::x().mul(&Kernel::constant(3.0)).by_ref();
    let key = KernelStore::intern(&Kernel::x().mul(&Kernel::constant(3.0))).key();

    for vocab in [Vocabulary::Runtime, Vocabulary::Templates] {
        let mut eg = EGraph::new();
        assert_eq!(
            insert(named.term(), &mut eg, vocab),
            Err(Declined::Ref(key)),
            "{vocab:?} must decline a reference"
        );
    }
}

/// And the runtime tier as a whole does not decline it: the referent is a
/// unit, saturated and extracted by itself and linked back in, so its body is
/// optimized exactly as the spliced composition's would be and no `Ref`
/// survives into what the emitter gets.
#[test]
fn the_runtime_pipeline_optimizes_a_named_body() {
    let body = Kernel::x().mul(&Kernel::constant(0.0)).add(&Kernel::y());
    let named = body.by_ref();
    let optimized = optimize_runtime(named.term(), crate::ir::LatticeShape::POINT)
        .expect("a named kernel must optimize, not bail");
    let (opt, opt_root) = &*optimized;
    // X·0 + Y folds to Y, which it could not do without seeing the body.
    assert!(
        matches!(*opt.at(*opt_root), ExprData::Var(1)),
        "expected the referent's body to be folded to bare Y, got {:?}",
        *opt.at(*opt_root)
    );
}

/// One slot per distinct buffer identity, however many leaves name it — and,
/// because the arena hash-conses, two leaves naming the *same* identity are
/// the same value (`Buffer(slot)`, slot equal both times) and so land on the
/// very same node, not merely the same slot.
#[test]
fn one_buffer_identity_is_one_slot_and_one_node() {
    let decl = BufferDecl {
        id: BufferIdentity::mint(),
        width: 8,
        height: 4,
    };
    let mut arena = ExprArena::new();
    let a = {
        let slot = arena.declare_buffer(decl);
        arena.push_buffer(slot)
    };
    let b = {
        let slot = arena.declare_buffer(decl);
        arena.push_buffer(slot)
    };
    assert_eq!(
        arena.buffers().len(),
        1,
        "one identity must claim exactly one slot"
    );
    assert_eq!(
        a, b,
        "two Buffer leaves over the same identity are structurally identical \
         (the same slot both times), so hash-consing interns them to one node"
    );
}

/// The size a budget is read from is the class count the term inserts to, and
/// for an arena built by `push_*` that is the count of nodes the root reaches:
/// `push_*` interns, so a subterm spelled twice is one node, and insertion
/// hash-conses to the same classes. This is the premise of
/// `docs/results/2026-10-14-the-tier-is-the-class-count.md` (808 shipped
/// kernels, no band moved); it is pinned here so insertion starting to fold, or
/// an arena starting not to intern, fails a test instead of moving a tier.
#[test]
fn a_pushed_arena_inserts_to_as_many_classes_as_it_reaches() {
    let mut arena = ExprArena::new();
    let x = arena.push_var(0);
    let y = arena.push_var(1);
    let mut acc = arena.push_const(0.0);
    for k in 0..15 {
        let c = arena.push_const(1.0 + k as f32 * 0.37);
        let xc = arena.push_binary(OpKind::Mul, x, c);
        let yc = arena.push_binary(OpKind::Mul, y, c);
        // The same sum spelled twice, in both operand orders: one node each.
        let sum = arena.push_binary(OpKind::Add, xc, yc);
        let again = arena.push_binary(OpKind::Add, xc, yc);
        let swapped = arena.push_binary(OpKind::Add, yc, xc);
        assert_eq!(sum, again, "push_* interns a repeated spelling");
        let both = arena.push_binary(OpKind::Mul, sum, swapped);
        acc = arena.push_binary(OpKind::Add, acc, both);
    }
    // A node nothing reaches is neither reached nor inserted.
    let _unreached = arena.push_binary(OpKind::Sub, x, y);

    let mut eg = EGraph::new();
    insert(arena.term(acc), &mut eg, Vocabulary::Runtime).expect("every op is modelled");
    assert_eq!(eg.num_classes(), inserted_class_count(arena.term(acc)));
}
