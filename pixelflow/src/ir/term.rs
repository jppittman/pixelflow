//! One rooted term, read the same way in either phase
//! (docs/compiler/2026-12-14-one-term-two-phases.md, P2): a [`Node`] of an
//! open arena or of a finished kernel's layout, with the declarations its
//! leaves name. The e-graph's insert, the content key and every other reader
//! take a [`Term`].

use crate::ir::arena::{BufferDecl, BufferId, UniformDecl, UniformId};
use crate::ir::dag::{Builder, Node};
use crate::ir::expr::{Declarations, Environment, ExprData};

/// One rooted term of a term graph, borrowed: a node and the declarations its
/// `Buffer`/`Uniform` leaves name (docs/compiler/2026-12-14-one-term-two-phases.md
/// §1.2).
///
/// `⟦Term(n, env)⟧` is the function computed by what `n` reaches, a
/// `Buffer(i)`/`Uniform(i)` leaf meaning `env.buffers[i]`/`env.uniforms[i]`.
/// It is the same view of either phase — a node of an open
/// [`ExprArena`](crate::ir::ExprArena) ([`ExprArena::term`](crate::ir::ExprArena::term))
/// or a finished kernel's layout ([`Kernel::term`](crate::ir::Kernel::term)) — so a
/// reader is a function of a `Term` alone and is written once (P2).
#[derive(Clone, Copy, Debug)]
pub struct Term<'a> {
    node: Node<'a, ExprData>,
    env: &'a Environment,
}

impl<'a> Term<'a> {
    /// An obligation reachable directly or via a named application.
    #[must_use]
    pub fn has_precision(self) -> bool {
        self.node.descendants().any(|n| match n.get() {
            ExprData::Precision(_) => true,
            ExprData::Ref(k) | ExprData::Apply(k) => k.has_precision(),
            _ => false,
        })
    }

    /// The term rooted at `node`, its leaves naming `env`'s declarations.
    /// Crate-private: nothing here can check that `node` and `env` belong
    /// together, and a node paired with another graph's declarations reads
    /// slot 0 as the wrong identity. Outside the crate a term comes from
    /// [`Kernel::term`](crate::ir::Kernel::term) or [`ExprArena::term`](crate::ir::ExprArena::term),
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
            buffers: Declarations::new(),
            uniforms: Declarations::new(),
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
    /// ([`ExprArena::splice_term`](crate::ir::ExprArena::splice_term) into an empty
    /// one), however its graph happened to be built.
    #[must_use]
    pub fn node_count(self) -> usize {
        let dag = self.node.dag();
        let mut reached = dag.side_table(false);
        for n in self.node.descendants() {
            reached[n] = true;
        }
        let mut class = dag.side_table(None);
        let mut classes = Builder::new();
        for n in dag.iter().filter(|&n| reached[n]) {
            let children: alloc::vec::Vec<_> = n
                .children()
                .map(|c| class[c].expect("node_count: child must precede its parent"))
                .collect();
            class[n] = Some(classes.intern(n.get().clone(), &children));
        }
        classes.dag().len()
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec::Vec;

    use super::Term;
    use crate::ir::arena::{BufferDecl, BufferIdentity, ExprArena};
    use crate::ir::dag::Builder;
    use crate::ir::expr::{ExprBuilderExt, arena_of};
    use crate::ir::fold::Monoid;
    use crate::ir::kernel::{Kernel, Uniform};
    use crate::ir::kind::OpKind;
    use crate::ir::lit::Lit;
    use crate::ir::variance;

    #[test]
    fn cached_kernel_properties_preserve_node_identity() {
        use crate::ir::{ExprData, KernelStore};
        let k = KernelStore::intern(&Kernel::x().cos());
        let mut b = Builder::new();
        let leaf = b.intern(ExprData::Ref(k.clone()), &[]);
        let call = b.intern(ExprData::Apply(k.clone()), &[leaf, leaf]);
        assert!(!k.has_precision());
        let _factors = k.factors().count();
        assert_eq!(leaf, b.intern(ExprData::Ref(k.clone()), &[]));
        assert_eq!(call, b.intern(ExprData::Apply(k.clone()), &[leaf, leaf]));
        assert_ne!(
            leaf,
            b.intern(ExprData::Ref(KernelStore::intern(&Kernel::y())), &[])
        );
    }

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

    /// Every reader of a `Term` gives one answer in either phase: a kernel's
    /// layout and the open arena it is spliced into are two graphs of one
    /// term, over every way a layout is built
    /// (docs/compiler/2026-12-14-one-term-two-phases.md, P5).
    #[test]
    fn term_readers_agree_in_either_phase() {
        for (what, k) in battery() {
            let mut arena = ExprArena::new();
            let root = arena.splice_term(k.term());
            let (term, open) = (k.term(), arena.term(root));
            assert_eq!(term.canonical(), open.canonical(), "{what}: canonical");
            assert_eq!(term.key(), open.key(), "{what}: key");
            assert_eq!(
                variance::table(k.dag())[k.root()],
                variance::table(arena.dag())[arena.at(root)],
                "{what}: variance table"
            );
            assert_eq!(
                k.root().variance(),
                arena.at(root).variance(),
                "{what}: rooted variance"
            );
            assert_eq!(
                k.root().free_index(),
                arena.at(root).free_index(),
                "{what}: free index"
            );
            assert_eq!(
                k.root().names_a_kernel(),
                arena.at(root).names_a_kernel(),
                "{what}: names a kernel"
            );
            assert_eq!(term.node_count(), open.node_count(), "{what}: node count");
            assert_eq!(term.env(), open.env(), "{what}: declarations");
            {
                assert_eq!(
                    term.composition_key(),
                    open.composition_key(),
                    "{what}: composition key"
                );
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
        // Every node in arena order, with its children's positions.
        fn positions(a: &ExprArena) -> Vec<(crate::ir::ExprData, Vec<crate::ir::ExprId>)> {
            a.dag()
                .iter()
                .map(|n| (n.get().clone(), n.children().map(|c| a.id_of(c)).collect()))
                .collect()
        }
        let mut compared = Vec::new();
        for (what, k) in battery() {
            if k.root().descendants().count() != k.dag().len() {
                continue;
            }
            compared.push(what);
            let mut fresh = ExprArena::new();
            let root = fresh.splice_term(k.term());
            let (converted, converted_roots) = arena_of(k.dag(), &[k.root()], k.env());
            assert_eq!(root, converted_roots[0], "{what}: root");
            assert_eq!(
                positions(&fresh),
                positions(&converted),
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
            acc = b.push_nary(OpKind::Add, &[acc, one]);
        }
        let chain = b.finish(&[acc]);
        let root = chain.entry();
        assert_eq!(root.depth(), LINKS + 1);
        assert!(root.has_var());
        assert!(!root.has_degenerate());
        assert!(root.subtree_eq(root));
        assert_eq!(root.free_index(), None);
        assert!(!root.names_a_kernel());
        let env = crate::ir::expr::Environment::new();
        assert_eq!(Term::new(root, &env).node_count(), LINKS + 2);
    }

    /// A term moves only within its own graph: `at` refuses a node from
    /// another, whose leaves would name the wrong declarations.
    #[test]
    #[should_panic(expected = "belongs to another graph")]
    fn a_term_does_not_move_to_another_graph() {
        let (a, b) = (crate::ir::Kernel::x(), crate::ir::Kernel::y());
        let _wrong = a.term().at(b.root());
    }

    #[test]
    fn a_term_moves_within_its_graph() {
        let k = crate::ir::Kernel::x().add(&crate::ir::Kernel::y());
        let child = k.root().children().next().expect("an add has operands");
        assert_eq!(
            k.term().at(child).canonical(),
            crate::ir::Kernel::x().term().canonical()
        );
    }

    /// A closed term reads nothing it would need declared.
    #[test]
    #[should_panic(expected = "only a declaring term can name")]
    fn a_closed_term_reads_no_declaration() {
        let read = crate::ir::Uniform::new(1.0).kernel();
        let _wrong = Term::closed(read.root());
    }
}
