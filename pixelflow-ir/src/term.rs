//! The term language the e-graph speaks.
//!
//! An optimizer is an endomorphism on the IR. Writing one requires a type for
//! "the IR" — and until this module there was none, only two hand-rolled
//! arena↔e-graph conversions with different failure modes (see
//! docs/archive/plans/2026-09-04-ir-as-a-trait.md §2). [`Ir`] is that type.
//!
//! Two operations, mutually inverse up to the equalities saturation adds:
//!
//! - [`Ir::project`] destructures one node, children already resolved to
//!   references — the unfold.
//! - [`Ir::embed`] builds one node from already-built children — the fold.
//!
//! [`Shape`] is the signature both are phrased in: the pattern functor of
//! [`ExprNode`](crate::arena::ExprNode), with a reference parameter in place
//! of `ExprId` and a whole [`BufferDecl`] in place of `BufferId`. The latter
//! is not an accident of convenience: an e-class outlives any one arena, so a
//! buffer leaf must carry the identity that answers "the same memory?" across
//! a merge rather than a slot index that only means something to the arena it
//! came from.
//!
//! The trait earns its keep with a single implementor. It names the API the
//! e-graph is entitled to use against a term language, which is the API tests
//! should be calling; the two conversions it replaces disagreed about
//! panicking, about which ops were representable, and about whether
//! unreachable nodes were inserted, precisely because no such boundary was
//! written down.

use crate::arena::{BufferDecl, BufferId, UniformDecl, UniformId};
use crate::dag::{Memo, Node};
use crate::expr::{Environment, ExprData};
use crate::fold::{Bound, Fold};
use crate::key::KernelKey;
use crate::kind::OpKind;
use crate::lit::Lit;

/// The children of one node, borrowed where they are contiguous.
///
/// Mirrors [`ExprChildren`](crate::arena::ExprChildren): a node with inline
/// children (unary through ternary) has no slice to lend, so projecting one
/// must not be forced to allocate or to borrow a temporary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Children<'a, R> {
    /// A leaf.
    Zero,
    /// One child.
    One(R),
    /// Two children, in operand order.
    Two(R, R),
    /// Three children, in operand order.
    Three(R, R, R),
    /// Four or more, or any count already held contiguously.
    Many(&'a [R]),
}

impl<R: Copy> Children<'_, R> {
    /// How many children this node has.
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Self::Zero => 0,
            Self::One(_) => 1,
            Self::Two(..) => 2,
            Self::Three(..) => 3,
            Self::Many(s) => s.len(),
        }
    }

    /// Whether this node is a leaf.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The `i`th child, or `None` past the end.
    #[must_use]
    pub fn get(&self, i: usize) -> Option<R> {
        match (self, i) {
            (Self::One(a), 0) | (Self::Two(a, _), 0) | (Self::Three(a, _, _), 0) => Some(*a),
            (Self::Two(_, b), 1) | (Self::Three(_, b, _), 1) => Some(*b),
            (Self::Three(_, _, c), 2) => Some(*c),
            (Self::Many(s), i) => s.get(i).copied(),
            _ => None,
        }
    }

    /// The children in operand order.
    pub fn iter(&self) -> impl Iterator<Item = R> + '_ {
        (0..self.len()).filter_map(move |i| self.get(i))
    }
}

/// One node of a term language, with children resolved to `R`.
///
/// The signature functor of [`ExprNode`](crate::arena::ExprNode). Every
/// variant an e-graph can hold appears here and nothing else does: no spans,
/// no source syntax, no cost. A term language carrying more than this is free
/// to keep it — [`Ir::embed`] hands the extra back in whatever the
/// implementor's own representation is — but the e-graph never sees it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Shape<'a, R> {
    /// Coordinate or bound variable by index.
    Var(u8),
    /// Literal: a number or a mask.
    Const(Lit),
    /// Unbound scalar slot: a leaf with no value. Kernel compilation refuses
    /// one, and a runtime-tier e-graph insert declines it rather than
    /// inventing a value for it.
    Param(u8),
    /// Bound-memory leaf, carrying the identity that survives a merge.
    Buffer(BufferDecl),
    /// Per-call scalar leaf, carrying its identity and default for the same
    /// reason a buffer carries its declaration.
    Uniform(UniformDecl),
    /// A kernel named by content — a leaf here, because its body is in the
    /// [`KernelStore`](crate::store::KernelStore) and not in this term. An
    /// e-graph insert holds one as an opaque leaf only when the graph was
    /// told it is a unit and given its variance (the runtime tier's unit
    /// walk), and otherwise declines it: there is nothing to reason about
    /// until something resolves it.
    ///
    /// (The `Ref` in [`Ir::Ref`] is unrelated — that is how a representation
    /// *names* one of its own nodes; this is a name for a whole kernel.)
    Ref(KernelKey),
    /// A kernel named by content, read at the warp `(cx, cy)` —
    /// [`ExprNode::Apply`](crate::arena::ExprNode::Apply). Like a [`Shape::Ref`]
    /// its body is not in this term, so an e-graph insert declines it until
    /// something resolves it; unlike one, it has two children, which is why
    /// it is not a leaf.
    Apply(KernelKey, R, R),
    /// An operation over `children`.
    Op(OpKind, Children<'a, R>),
    /// A fold: `⊕_{k} body[fold.binder() := k]` over its range's visited
    /// indices (see [`Fold`](crate::Fold)'s doc).
    ///
    /// Deliberately *not* a [`Shape::Op`]. A fold's algebra and binder are
    /// metadata, not operands, and so is a bound that is known: handing them
    /// to a walker as children is what let the combiner's `Const` share an
    /// e-class with any literal of the same value, and put a trip count within
    /// reach of every arithmetic rule in the set. The children are the body
    /// and each value bound, and the binder is bound in the body — this is the
    /// only shape in the language that binds anything.
    Reduce {
        fold: Fold,
        lo: Bound<R>,
        hi: Bound<R>,
        body: R,
    },
}

/// A term language the e-graph can destructure and rebuild.
///
/// Implementors are *term representations*, not optimizers: the trait says how
/// to read one node and how to write one node, and says nothing about which
/// nodes are worth writing. Cost, evaluation and codegen are deliberately
/// absent — they are where tiers genuinely differ, and requiring them here
/// would exclude implementors that have no business answering them.
pub trait Ir {
    /// How this representation names a node.
    ///
    /// `Copy + Ord` because callers memoize on it — a DAG-shared term must be
    /// walked once per node, not once per reference — and the memo has to be
    /// an `alloc`-only map, since the crates that walk terms build without
    /// `std`. A reference is an index or a handle in every representation this
    /// models, so ordering one is free.
    type Ref: Copy + Ord;

    /// Destructure the node `r` names.
    fn project(&self, r: Self::Ref) -> Shape<'_, Self::Ref>;

    /// Build a node from already-built children, returning its reference.
    ///
    /// Reusing a returned `Ref` is how sharing is expressed. An implementor
    /// whose representation is a DAG returns the same reference and is done;
    /// one whose representation is a tree decides here what reuse means for
    /// it (a let-binding, say). That choice belongs to the representation, not
    /// to the caller walking it.
    fn embed(&mut self, shape: Shape<'_, Self::Ref>) -> Self::Ref;
}

/// One rooted term of a term graph, borrowed: a node and the declarations its
/// `Buffer`/`Uniform` leaves name (docs/compiler/2026-12-14-one-term-two-phases.md
/// §1.2).
///
/// `⟦Term(n, env)⟧` is the function computed by what `n` reaches, a
/// `Buffer(i)`/`Uniform(i)` leaf meaning `env.buffers[i]`/`env.uniforms[i]`.
/// It is the same view of either phase — a node of an open
/// [`ExprArena`](crate::ExprArena) ([`ExprArena::term`](crate::ExprArena::term))
/// or a finished kernel's layout ([`Kernel::term`](crate::Kernel::term)) — so a
/// reader is a function of a `Term` alone and is written once (P2).
///
/// (The [`Ir`] trait above is unrelated: it is how the e-graph destructures
/// and rebuilds one node of any representation.)
#[derive(Clone, Copy, Debug)]
pub struct Term<'a> {
    node: Node<'a, ExprData>,
    env: &'a Environment,
}

impl<'a> Term<'a> {
    /// The term rooted at `node`, its leaves naming `env`'s declarations.
    /// Crate-private: nothing here can check that `node` and `env` belong
    /// together, and a node paired with another graph's declarations reads
    /// slot 0 as the wrong identity. Outside the crate a term comes from
    /// [`Kernel::term`](crate::Kernel::term) or [`ExprArena::term`](crate::ExprArena::term),
    /// and is moved with [`Self::at`] or made with [`Self::closed`].
    #[must_use]
    pub(crate) fn new(node: Node<'a, ExprData>, env: &'a Environment) -> Self {
        Self { node, env }
    }

    /// Another node of the same graph, read against the same declarations.
    ///
    /// # Panics
    ///
    /// Panics if `node` belongs to another graph: its leaves would name
    /// declarations it was never given.
    #[must_use]
    pub fn at(self, node: Node<'a, ExprData>) -> Self {
        assert!(
            self.node.dag().owns(node),
            "Term::at: the node belongs to another graph than this term's declarations"
        );
        Self { node, ..self }
    }

    /// A term that declares nothing — a rewrite pattern, a constant
    /// expression — so there is no environment to pair it with wrongly.
    ///
    /// # Panics
    ///
    /// Panics if a leaf it reaches names a buffer or a uniform: a closed
    /// term has no declaration for it to name.
    #[must_use]
    pub fn closed(node: Node<'a, ExprData>) -> Self {
        static NOTHING: Environment = Environment {
            buffers: alloc::vec::Vec::new(),
            uniforms: alloc::vec::Vec::new(),
        };
        if let Some(leaf) = node
            .descendants()
            .find(|n| matches!(n.get(), ExprData::Buffer(_) | ExprData::Uniform(_)))
        {
            panic!(
                "Term::closed: the term reads {:?}, which only a declaring term can name",
                leaf.get()
            );
        }
        Self {
            node,
            env: &NOTHING,
        }
    }

    /// The root node.
    #[must_use]
    pub fn node(self) -> Node<'a, ExprData> {
        self.node
    }

    /// The declarations the term's leaves name, in slot order.
    #[must_use]
    pub fn env(self) -> &'a Environment {
        self.env
    }

    /// The declaration a `Buffer(id)` leaf names.
    ///
    /// # Panics
    ///
    /// Panics if `id` is past the environment's buffer table: a leaf naming
    /// an undeclared slot is a corrupt graph.
    #[must_use]
    pub(crate) fn buffer_decl(self, id: BufferId) -> &'a BufferDecl {
        self.env.buffers.get(id.0 as usize).unwrap_or_else(|| {
            panic!(
                "Term: Buffer({}) is not declared (the table has {} entries)",
                id.0,
                self.env.buffers.len()
            )
        })
    }

    /// The declaration a `Uniform(id)` leaf names.
    ///
    /// # Panics
    ///
    /// Panics if `id` is past the environment's uniform table, as
    /// [`buffer_decl`](Self::buffer_decl) does.
    #[must_use]
    pub(crate) fn uniform_decl(self, id: UniformId) -> &'a UniformDecl {
        self.env.uniforms.get(id.0 as usize).unwrap_or_else(|| {
            panic!(
                "Term: Uniform({}) is not declared (the table has {} entries)",
                id.0,
                self.env.uniforms.len()
            )
        })
    }

    /// How many distinct structural nodes the term has: what the root reaches,
    /// with two nodes of one payload over the same children counted once — the
    /// size an interning arena gives the term
    /// ([`ExprArena::splice_term`](crate::ExprArena::splice_term) into an empty
    /// one), however its graph happened to be built.
    #[must_use]
    pub fn node_count(self) -> usize {
        let dag = self.node.dag();
        let mut reached = dag.side_table(false);
        for n in self.node.descendants() {
            reached[n] = true;
        }
        let mut class = dag.side_table(0u64);
        let mut classes: Memo<(ExprData, alloc::vec::Vec<u64>), u64> = Memo::new();
        for n in dag.iter().filter(|&n| reached[n]) {
            let key = (*n, n.children().map(|c| class[c]).collect());
            let fresh = classes.len() as u64;
            class[n] = *classes.entry(key).or_insert(fresh);
        }
        classes.len()
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec::Vec;

    use super::Term;
    use crate::arena::{BufferDecl, BufferIdentity, ExprArena};
    use crate::dag::Builder;
    use crate::expr::{ExprBuilderExt, to_arena};
    use crate::fold::Monoid;
    use crate::kernel::{Kernel, Uniform};
    use crate::key::{self, KernelKey};
    use crate::kind::OpKind;
    use crate::lit::Lit;
    use crate::variance;

    /// A kernel that reads a declared buffer through a gather.
    fn reads_a_buffer() -> Kernel {
        let mut arena = ExprArena::new();
        let buffer = arena.declare_buffer(BufferDecl {
            id: BufferIdentity::mint(),
            width: 4,
            height: 3,
        });
        let (x, y) = (arena.push_var(0), arena.push_var(1));
        let read = arena.push_gather(buffer, x, y);
        let two = arena.push_const(2.0);
        let root = arena.push_binary(OpKind::Mul, read, two);
        Kernel::from_parts(arena, root)
    }

    /// The kernels the readers are checked over: every way a layout is built.
    fn battery() -> Vec<(&'static str, Kernel)> {
        let n = Uniform::new(8.0);
        let lo = Uniform::new(2.0);
        let affine = |i: &Kernel| Kernel::x().mul(i).add(&Kernel::y());
        // `std` adds the referencing kernels below.
        #[cfg_attr(not(feature = "std"), allow(unused_mut))]
        let mut kernels = alloc::vec![
            ("x", Kernel::x()),
            ("y", Kernel::y()),
            ("constant", Kernel::constant(2.5)),
            ("uniform", n.kernel()),
            (
                "over_values to a uniform",
                Kernel::over_values(Monoid::SUM, &Kernel::constant(0.0), &n.kernel(), affine),
            ),
            (
                "over_values between uniforms",
                Kernel::over_values(Monoid::SUM, &lo.kernel(), &n.kernel(), affine),
            ),
            (
                "sum of 1,000 terms",
                Kernel::sum(
                    &(0..1000)
                        .map(|i| Kernel::x().mul(&Kernel::constant(i as f32)))
                        .collect::<Vec<_>>(),
                ),
            ),
            (
                "select",
                Kernel::x()
                    .lt(&Kernel::y())
                    .select(n.kernel(), Kernel::y().sqrt()),
            ),
            ("dx", Kernel::x().mul(&Kernel::x()).sin().dx()),
            ("buffer", reads_a_buffer()),
            (
                "at over a buffer",
                reads_a_buffer().at(Kernel::y(), Kernel::x().add(&Kernel::constant(1.0))),
            ),
            ("sum_over", Kernel::sum_over(4, affine)),
        ];
        #[cfg(feature = "std")]
        {
            let body = Kernel::x().mul(&Kernel::y()).add(&n.kernel());
            kernels.push((
                "at over by_ref",
                body.by_ref()
                    .at(Kernel::x().mul(&Kernel::constant(2.0)), Kernel::y()),
            ));
            kernels.push(("by_ref", body.by_ref().add(&Kernel::x())));
        }
        kernels
    }

    /// Every reader of a `Term` gives the arena's answer, over every way a
    /// kernel's layout is built: the layout and the arena are two graphs of
    /// one term (docs/compiler/2026-12-14-one-term-two-phases.md, P5).
    #[test]
    fn term_readers_agree_with_the_arena() {
        for (what, k) in battery() {
            let (arena, root) = k.parts();
            let term = k.term();
            assert_eq!(
                term.canonical(),
                key::canonical(arena, root),
                "{what}: canonical"
            );
            assert_eq!(term.key(), KernelKey::of(arena, root), "{what}: key");
            assert_eq!(
                variance::table(k.dag())[k.root()],
                variance::compute_arena_variance(arena)[root.0 as usize],
                "{what}: variance table"
            );
            assert_eq!(
                k.root().variance(),
                variance::compute_arena_variance(arena)[root.0 as usize],
                "{what}: rooted variance"
            );
            assert_eq!(
                k.root().free_index(),
                arena.free_index(root),
                "{what}: free index"
            );
            assert_eq!(
                k.root().names_a_kernel(),
                arena.at(root).names_a_kernel(),
                "{what}: names a kernel"
            );
            assert_eq!(
                term.node_count(),
                arena.compact(root).0.len(),
                "{what}: node count"
            );
            assert_eq!(term.env(), k.env(), "{what}: declarations");
            #[cfg(feature = "std")]
            {
                assert_eq!(
                    term.composition_key(),
                    key::composition_key(arena, root),
                    "{what}: composition key"
                );
                // The differential guard in `link_signature` runs here too.
                let _signature = k.link_signature();
            }
        }
    }

    /// P4: splicing a term into an arena keeps its meaning — the same
    /// canonical form, read back from the arena — whether the arena is empty
    /// or already holds a program, and into an empty one it is the term's
    /// distinct nodes and nothing else.
    #[test]
    fn splicing_a_term_keeps_its_canonical_form() {
        for (what, k) in battery() {
            let mut fresh = ExprArena::new();
            let root = fresh.splice_term(k.term());
            assert_eq!(
                fresh.term(root).canonical(),
                k.term().canonical(),
                "{what}: into an empty arena"
            );
            assert_eq!(fresh.len(), k.term().node_count(), "{what}: node count");
            assert_eq!(
                fresh.term(root).env(),
                k.env(),
                "{what}: declarations, in order"
            );

            let mut host = ExprArena::new();
            let x = host.push_var(0);
            let _held = host.push_unary(OpKind::Sin, x);
            let root = host.splice_term(k.term());
            assert_eq!(
                host.term(root).canonical(),
                k.term().canonical(),
                "{what}: into an arena already holding a program"
            );
        }
    }

    /// Into an empty arena, a layout that holds nothing it does not reach is
    /// built where a whole-graph conversion puts it: `dag.iter()` order,
    /// interned.
    #[test]
    fn splicing_into_an_empty_arena_keeps_a_whole_layouts_positions() {
        let mut compared = Vec::new();
        for (what, k) in battery() {
            if k.root().descendants().count() != k.dag().len() {
                continue;
            }
            compared.push(what);
            let mut fresh = ExprArena::new();
            let root = fresh.splice_term(k.term());
            let (converted, converted_root) = to_arena(k.root(), k.env());
            assert_eq!(root, converted_root, "{what}: root");
            assert!(
                fresh.nodes().eq(converted.nodes()),
                "{what}: node positions"
            );
        }
        assert!(
            compared.len() >= 8,
            "too few layouts without garbage: {compared:?}"
        );
    }

    /// An id is a position in one arena; a node from another graph — another
    /// arena, a clone of this one, a kernel's layout — has none here.
    #[test]
    #[should_panic(expected = "belongs to another graph")]
    fn id_of_refuses_a_node_from_another_arena() {
        let mut mine = ExprArena::new();
        let _x = mine.push_var(0);
        let mut theirs = ExprArena::new();
        let x = theirs.push_var(0);
        let _refused = mine.id_of(theirs.at(x));
    }

    #[test]
    #[should_panic(expected = "belongs to another graph")]
    fn id_of_refuses_a_node_from_a_clone() {
        let mut mine = ExprArena::new();
        let x = mine.push_var(0);
        let twin = mine.clone();
        let _refused = mine.id_of(twin.at(x));
    }

    #[test]
    fn id_of_inverts_at() {
        let mut arena = ExprArena::new();
        let x = arena.push_var(0);
        let s = arena.push_unary(OpKind::Sin, x);
        assert_eq!(arena.id_of(arena.at(s)), s);
        let _term: Term<'_> = arena.term(s);
    }

    /// A chain of two hundred thousand `add`s is a term, and reading it must
    /// not recurse once per link.
    #[test]
    fn readers_walk_a_200_000_link_chain_without_recursing() {
        const LINKS: usize = 200_000;
        let mut b = Builder::new();
        let x = b.push_var(0);
        let one = b.push_lit(Lit::Real(1.0));
        let mut acc = x;
        for _ in 0..LINKS {
            acc = b.push_binary(OpKind::Add, acc, one);
        }
        let chain = b.finish(&[acc]);
        let root = chain.entry();
        assert_eq!(root.depth(), LINKS + 1);
        assert!(root.has_var());
        assert!(!root.has_degenerate());
        assert!(root.subtree_eq(root));
        assert_eq!(root.free_index(), None);
        assert!(!root.names_a_kernel());
        let env = crate::expr::Environment::new();
        assert_eq!(Term::new(root, &env).node_count(), LINKS + 2);
    }

    /// A term moves only within its own graph: `at` refuses a node from
    /// another, whose leaves would name the wrong declarations.
    #[test]
    #[should_panic(expected = "belongs to another graph")]
    fn a_term_does_not_move_to_another_graph() {
        let (a, b) = (crate::Kernel::x(), crate::Kernel::y());
        let _wrong = a.term().at(b.root());
    }

    #[test]
    fn a_term_moves_within_its_graph() {
        let k = crate::Kernel::x().add(&crate::Kernel::y());
        let child = k.root().children().next().expect("an add has operands");
        assert_eq!(
            k.term().at(child).canonical(),
            crate::Kernel::x().term().canonical()
        );
    }

    /// A closed term reads nothing it would need declared.
    #[test]
    #[should_panic(expected = "only a declaring term can name")]
    fn a_closed_term_reads_no_declaration() {
        let read = crate::Uniform::new(1.0).kernel();
        let _wrong = Term::closed(read.root());
    }
}
