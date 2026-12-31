//! Pure expression payload and DAG-centric expression APIs.
//!
//! Enforces the separation of concerns:
//! - **The DAG Structure** (`Dag<T>`): topology, acyclicity, ordering, and traversals.
//! - **The Node Payload** (`ExprData`): pure payload (`Var`, `Const`, `Param`, `Buffer`, `Uniform`, `Op`). Zero edges, zero child indices.
//! - **The Arena Shape / Environment**: pairs a `Rooted<ExprData>` with identity tables (`buffers`, `uniforms`).

use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::vec::Vec;

use crate::ir::KernelRef;
use crate::ir::arena::{
    Axis, BufferDecl, BufferId, REDUCE_BINDER_BASE, RETIRED_COORD_AXES, UniformDecl, UniformId,
};
use crate::ir::dag::{Builder, Dag, Id, Memo, Node, SideTable};
use crate::ir::fold::{FoldHeader, KnownRange};
use crate::ir::kind::OpKind;
use crate::ir::lit::Lit;

/// Pure expression node payload.
///
/// Contains only operator or terminal identity; carries no child references,
/// edge indices, or slab offsets. All edge topology is owned by [`Dag<ExprData>`].
///
/// A constant is a [`Lit`], whose `Eq`/`Ord`/`Hash` are by typed value (a
/// real bit-exactly, a mask by its truth) — what `dag::Key` needs for
/// interning, and what an `f32`'s `NaN` would refuse.
///
/// [`Ref`](Self::Ref) and [`Apply`](Self::Apply) carry an owning [`KernelRef`],
/// so any graph containing a reference owns its referent directly and a
/// dangling reference is unrepresentable.
#[derive(Clone, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
pub enum ExprData {
    /// Bound variable: coordinate (0 for X, 1 for Y), reduction binder (from
    /// 4, one per slot of the binder space), or rewrite rule metavariable.
    Var(u8),
    /// A fold index while its owning construction scope is open.
    Placeholder(u64),
    /// A literal: a number or a mask.
    Const(Lit),
    /// Unbound scalar slot (0..): a leaf with no value, which kernel
    /// compilation refuses.
    Param(u8),
    /// Memory buffer reference.
    Buffer(BufferId),
    /// Lattice-invariant scalar reference.
    Uniform(UniformId),
    /// Operator node. Arity (unary, binary, ternary, nary) is a property of the
    /// DAG edge count (`node.child_count()`).
    Op(OpKind),
    /// A fold. Its children are the body, then each bound that is a value;
    /// everything else about it — monoid, binder, step, and each bound that
    /// is a literal — is [`FoldHeader`], and lives here rather than in `Const`
    /// children.
    ///
    /// The alternative encoding is `Op(OpKind::Reduce)` over
    /// `[Const(combiner), Const(binder), Const(count), body]`, which is what
    /// this replaced. It costs a reader the question "is this float really a
    /// small integer, and is that integer really a binder slot?" — a question
    /// with no type-level answer, asked with `floorf` and a magic range, and
    /// re-asked by every pass. `FoldHeader` answers it once, by construction,
    /// and `FoldHeader::to_bits` gives the total order the cache keys need.
    ///
    /// "Arity is a property of the edge count" still holds: the header's
    /// [`arity`](FoldHeader::arity) is that count.
    Reduce(FoldHeader),
    /// A kernel named rather than spliced — an owning [`KernelRef`] into
    /// [`KernelStore`](crate::ir::store).
    ///
    /// A leaf, like [`Buffer`](Self::Buffer) and [`Uniform`](Self::Uniform),
    /// and for the same reason: it names something this graph does not
    /// contain. Holding `Ref` owns the interned referent directly, so it can
    /// always be resolved back into graph without a fallible store lookup.
    Ref(KernelRef),
    /// A named kernel evaluated at warped coordinates: `⟦k⟧[X := cx, Y := cy]`.
    /// Two children, the warp. Holds an owning [`KernelRef`].
    Apply(KernelRef),
    /// A choice among certified implementations. Resolve before equality saturation.
    Precision(alloc::sync::Arc<crate::ir::requirement::Precision>),
}

impl ExprData {
    /// Create a constant node from an `f32`.
    #[inline]
    #[must_use]
    pub const fn constant(v: f32) -> Self {
        Self::Const(Lit::Real(v))
    }

    /// Read the constant value if this is a `Const` node.
    #[inline]
    #[must_use]
    pub const fn as_f32(&self) -> Option<f32> {
        match *self {
            Self::Const(Lit::Real(v)) => Some(v),
            _ => None,
        }
    }

    /// The [`OpKind`] this node computes.
    ///
    /// Leaves map to: `Var`/`Placeholder -> OpKind::Var`,
    /// `Const`/`Param -> OpKind::Const`, `Buffer -> OpKind::Buffer`,
    /// `Uniform -> OpKind::Uniform`; a fold to `OpKind::Reduce`.
    ///
    /// # Panics
    ///
    /// Panics on a `Ref` or an `Apply`. A reference is a *name*, not an
    /// operation: giving it an `OpKind` would let it into every cost model,
    /// vocabulary and emitter that dispatches on one, and each of those would
    /// then price or emit a kernel it cannot see. Expand it first.
    #[inline]
    #[must_use]
    pub fn kind(&self) -> OpKind {
        match self {
            Self::Var(_) | Self::Placeholder(_) => OpKind::Var,
            Self::Const(_) | Self::Param(_) => OpKind::Const,
            Self::Buffer(_) => OpKind::Buffer,
            Self::Uniform(_) => OpKind::Uniform,
            Self::Ref(referent) => panic!(
                "ExprData::kind: {referent:?} is a reference to a kernel, not an \
                 operation; run passes::expand_refs before asking for a kind"
            ),
            Self::Op(op) => *op,
            Self::Apply(referent) => panic!(
                "ExprData::kind: {referent:?} applied to a warp is a reference to a kernel, \
                 not an operation; run passes::expand_refs before asking for a kind"
            ),
            Self::Precision(_) => {
                panic!("resolve precision alternatives before asking for an operation")
            }
            Self::Reduce(_) => OpKind::Reduce,
        }
    }

    /// Read the operation if this is an `Op` node.
    #[inline]
    #[must_use]
    pub const fn op(&self) -> Option<OpKind> {
        match *self {
            Self::Op(op) => Some(op),
            _ => None,
        }
    }

    /// Read the variable index if this is a `Var` node.
    #[inline]
    #[must_use]
    pub const fn var(&self) -> Option<u8> {
        match *self {
            Self::Var(v) => Some(v),
            _ => None,
        }
    }
}

/// Construction helpers on [`Builder<ExprData>`].
pub(crate) trait ExprBuilderExt {
    fn push_var(&mut self, var: u8) -> Id;
    fn push_placeholder(&mut self, placeholder: u64) -> Id;
    fn push_lit(&mut self, lit: Lit) -> Id;
    fn push_param(&mut self, param: u8) -> Id;
    fn push_buffer(&mut self, buf: BufferId) -> Id;
    fn push_uniform(&mut self, uni: UniformId) -> Id;
    fn push_nary(&mut self, op: OpKind, children: &[Id]) -> Id;
    fn push_reduce(&mut self, header: FoldHeader, children: &[Id]) -> Id;
    fn push_ref(&mut self, referent: KernelRef) -> Id;
    fn push_apply(&mut self, referent: KernelRef, cx: Id, cy: Id) -> Id;
}

impl ExprBuilderExt for Builder<ExprData> {
    #[inline]
    fn push_var(&mut self, var: u8) -> Id {
        self.push_unique(ExprData::Var(var), &[])
    }

    fn push_placeholder(&mut self, placeholder: u64) -> Id {
        self.push_unique(ExprData::Placeholder(placeholder), &[])
    }

    #[inline]
    fn push_lit(&mut self, lit: Lit) -> Id {
        self.push_unique(ExprData::Const(lit), &[])
    }

    #[inline]
    fn push_param(&mut self, param: u8) -> Id {
        self.push_unique(ExprData::Param(param), &[])
    }

    #[inline]
    fn push_buffer(&mut self, buf: BufferId) -> Id {
        self.push_unique(ExprData::Buffer(buf), &[])
    }

    #[inline]
    fn push_uniform(&mut self, uni: UniformId) -> Id {
        self.push_unique(ExprData::Uniform(uni), &[])
    }

    #[inline]
    fn push_nary(&mut self, op: OpKind, children: &[Id]) -> Id {
        self.push_unique(ExprData::Op(op), children)
    }

    #[inline]
    fn push_reduce(&mut self, header: FoldHeader, children: &[Id]) -> Id {
        assert_eq!(
            children.len(),
            header.arity(),
            "a fold header with {} value bounds was given {} children",
            header.arity() - 1,
            children.len().saturating_sub(1)
        );
        self.push_unique(ExprData::Reduce(header), children)
    }

    #[inline]
    fn push_ref(&mut self, referent: KernelRef) -> Id {
        self.push_unique(ExprData::Ref(referent), &[])
    }

    #[inline]
    fn push_apply(&mut self, referent: KernelRef, cx: Id, cy: Id) -> Id {
        // `Apply(k, X, Y)` is `Ref(k)`: one meaning, one node.
        let reads = |id: Id, axis: Axis| matches!(*self.dag().get(id.index()).get(), ExprData::Var(v) if v == axis.var());
        if reads(cx, Axis::X) && reads(cy, Axis::Y) {
            return self.push_ref(referent);
        }
        self.push_unique(ExprData::Apply(referent), &[cx, cy])
    }
}

// ────────────────────────────────────────── Splicing & Transforms ─────────────

/// Copy the reachable subgraph from `root` into `builder`, preserving DAG sharing.
pub(crate) fn copy_subgraph(builder: &mut Builder<ExprData>, root: Node<'_, ExprData>) -> Id {
    let mut table = root.dag().side_table(None);
    copy_subgraph_in(builder, root, &mut table)
}

/// Copy the reachable subgraph using an existing side table for memoization.
pub(crate) fn copy_subgraph_in(
    builder: &mut Builder<ExprData>,
    root: Node<'_, ExprData>,
    table: &mut SideTable<Option<Id>>,
) -> Id {
    let mut stack = alloc::vec![(root, false)];
    while let Some((node, expanded)) = stack.pop() {
        if table[node].is_some() {
            continue;
        }
        if expanded {
            let child_ids: Vec<Id> = node
                .children()
                .map(|c| table[c].expect("child must have been copied"))
                .collect();
            let id = builder.push_unique(node.get().clone(), &child_ids);
            table[node] = Some(id);
        } else {
            stack.push((node, true));
            for child in node.children() {
                if table[child].is_none() {
                    stack.push((child, false));
                }
            }
        }
    }
    table[root].expect("root must have been copied")
}

/// Copy subgraph, replacing variables according to `subs`.
pub(crate) fn substitute_vars(
    builder: &mut Builder<ExprData>,
    root: Node<'_, ExprData>,
    subs: &[(u8, Id)],
) -> Id {
    let mut table = root.dag().side_table(None);
    let mut stack = alloc::vec![(root, false)];
    while let Some((node, expanded)) = stack.pop() {
        if table[node].is_some() {
            continue;
        }
        if expanded {
            let id = if let ExprData::Var(idx) = *node {
                if let Some(&(_, repl)) = subs.iter().find(|(v, _)| *v == idx) {
                    repl
                } else {
                    builder.push_unique(node.get().clone(), &[])
                }
            } else if let ExprData::Ref(referent) = node.get() {
                // A name reads the coordinates and nothing else, so under a
                // warp it is `Apply` at the warped coordinates: the
                // composite is named, not expanded. With no coordinate
                // substituted both are the axis itself and `push_apply`
                // gives the `Ref` back.
                let mut at = |axis: Axis| match subs.iter().find(|(v, _)| *v == axis.var()) {
                    Some(&(_, repl)) => repl,
                    None => builder.push_var(axis.var()),
                };
                let (cx, cy) = (at(Axis::X), at(Axis::Y));
                builder.push_apply(referent.clone(), cx, cy)
            } else if let ExprData::Apply(referent) = node.get() {
                // The warps compose, and a composite that is the identity
                // is the bare name again: through `push_apply`, not copied.
                let mut warp = node
                    .children()
                    .map(|c| table[c].expect("child must have been copied"));
                let cx = warp.next().expect("an Apply node has two children");
                let cy = warp.next().expect("an Apply node has two children");
                builder.push_apply(referent.clone(), cx, cy)
            } else {
                let child_ids: Vec<Id> = node
                    .children()
                    .map(|c| table[c].expect("child must have been copied"))
                    .collect();
                builder.push_unique(node.get().clone(), &child_ids)
            };
            table[node] = Some(id);
        } else {
            stack.push((node, true));
            if !matches!(*node, ExprData::Var(_)) {
                for child in node.children() {
                    if table[child].is_none() {
                        stack.push((child, false));
                    }
                }
            }
        }
    }
    table[root].expect("root must have been copied")
}

/// Copy a subgraph, closing one construction-scoped fold index.
pub(crate) fn close_placeholder(
    builder: &mut Builder<ExprData>,
    root: Node<'_, ExprData>,
    placeholder: u64,
    replacement: Id,
) -> Id {
    let mut table = root.dag().side_table(None);
    let mut stack = alloc::vec![(root, false)];
    while let Some((node, expanded)) = stack.pop() {
        if table[node].is_some() {
            continue;
        }
        if !expanded {
            stack.push((node, true));
            for child in node.children() {
                stack.push((child, false));
            }
            continue;
        }
        let id = match *node {
            ExprData::Placeholder(identity) if identity == placeholder => replacement,
            _ => {
                let children: Vec<_> = node.children().map(|child| table[child].unwrap()).collect();
                builder.push_unique(node.get().clone(), &children)
            }
        };
        table[node] = Some(id);
    }
    table[root].expect("root must have been copied")
}

// ───────────────────────────────── Between the two phases ─────────────────────

/// The graph `roots` reach in an open arena, as a finished layout with the
/// arena's declarations, every one of them, slot for slot: what
/// [`Kernel::from_parts`](crate::ir::Kernel::from_parts) adopts and a fold is
/// closed through. Crate-private, with [`arena_of`]: outside this crate a term
/// enters an arena only by `ExprArena::splice_term`, and an arena becomes a
/// kernel through `from_parts` or `from_roots` (docs/compiler/2026-12-14-one-term-two-phases.md).
pub(crate) fn layout_of(
    arena: &crate::ir::arena::ExprArena,
    roots: &[crate::ir::arena::ExprId],
) -> (crate::ir::dag::Rooted<ExprData>, Environment) {
    let mut b = Builder::new();
    let mut map = arena.dag().side_table(None::<Id>);

    enum Task<'a> {
        Descend(Node<'a, ExprData>),
        Emit(Node<'a, ExprData>),
    }
    let mut stack = Vec::new();
    for &r in roots.iter().rev() {
        stack.push(Task::Descend(arena.at(r)));
    }

    while let Some(task) = stack.pop() {
        match task {
            Task::Descend(n) => {
                if map[n].is_some() {
                    continue;
                }
                stack.push(Task::Emit(n));
                let children: Vec<Node<'_, ExprData>> = n.children().collect();
                for c in children.into_iter().rev() {
                    stack.push(Task::Descend(c));
                }
            }
            Task::Emit(n) => {
                if map[n].is_some() {
                    continue;
                }
                let child_ids: Vec<Id> = n
                    .children()
                    .map(|c| map[c].expect("child must be emitted before parent"))
                    .collect();
                let new_id = match n.get() {
                    ExprData::Var(i) => b.push_var(*i),
                    ExprData::Placeholder(identity) => b.push_placeholder(*identity),
                    ExprData::Const(v) => b.push_lit(*v),
                    ExprData::Param(i) => b.push_param(*i),
                    ExprData::Buffer(buf) => b.push_buffer(*buf),
                    ExprData::Uniform(uni) => b.push_uniform(*uni),
                    ExprData::Ref(referent) => b.push_ref(referent.clone()),
                    ExprData::Apply(referent) => {
                        b.push_apply(referent.clone(), child_ids[0], child_ids[1])
                    }
                    ExprData::Precision(c) => {
                        b.push_unique(ExprData::Precision(c.clone()), &child_ids)
                    }
                    ExprData::Reduce(header) => b.push_reduce(*header, &child_ids),
                    ExprData::Op(op) => b.push_nary(*op, &child_ids),
                };
                map[n] = Some(new_id);
            }
        }
    }

    let rooted_ids: Vec<Id> = roots
        .iter()
        .map(|&r| map[arena.at(r)].expect("root must be mapped"))
        .collect();
    let env = Environment {
        buffers: arena.buffers().to_vec().into(),
        uniforms: arena.uniforms().to_vec().into(),
    };
    (b.finish(&rooted_ids), env)
}

/// A finished layout's `roots` as an open arena declaring `env`, slot for
/// slot: [`layout_of`]'s inverse on a graph with no garbage, for the passes
/// in this crate that build on an arena.
pub(crate) fn arena_of(
    dag: &Dag<ExprData>,
    roots: &[Node<'_, ExprData>],
    env: &Environment,
) -> (crate::ir::arena::ExprArena, Vec<crate::ir::arena::ExprId>) {
    let mut arena = crate::ir::arena::ExprArena::new();
    for b in env.buffers.iter() {
        arena.declare_buffer(*b);
    }
    for u in env.uniforms.iter() {
        arena.declare_uniform(*u);
    }

    let mut map = dag.side_table(None);
    for node in dag.iter() {
        let child_ids: Vec<crate::ir::arena::ExprId> = node
            .children()
            .map(|c| map[c].expect("child already in arena"))
            .collect();
        let id = match node.get() {
            ExprData::Var(i) => arena.push_var(*i),
            ExprData::Placeholder(identity) => arena.push_placeholder(*identity),
            ExprData::Const(lit) => arena.push_lit(*lit),
            ExprData::Param(i) => arena.push_param(*i),
            ExprData::Buffer(b) => arena.push_buffer(*b),
            ExprData::Uniform(u) => arena.push_uniform(*u),
            ExprData::Ref(referent) => arena.push_ref(referent.clone()),
            ExprData::Apply(referent) => {
                arena.push_apply(referent.clone(), child_ids[0], child_ids[1])
            }
            ExprData::Precision(c) => arena.push_precision(c.clone(), &child_ids),
            ExprData::Reduce(header) => {
                let (lo, hi) = header.attach(child_ids[1..].iter().copied());
                arena.push_reduce(header.fold(), lo, hi, child_ids[0])
            }
            ExprData::Op(op) => match child_ids.len() {
                1 => arena.push_unary(*op, child_ids[0]),
                2 => arena.push_binary(*op, child_ids[0], child_ids[1]),
                3 => arena.push_ternary(*op, child_ids[0], child_ids[1], child_ids[2]),
                _ => arena.push_nary(*op, &child_ids),
            },
        };
        map[node] = Some(id);
    }

    let root_ids = roots
        .iter()
        .map(|r| map[*r].expect("root must be mapped"))
        .collect();
    (arena, root_ids)
}

// ────────────────────────────────────────── Environment & Splicing ────────────

/// The declarations a table of slots holds: what one is found by.
pub(crate) trait Declared: Copy + PartialEq + core::fmt::Debug {
    /// Which instance this declares, whatever else it says about it.
    fn instance(&self) -> u64;
}

impl Declared for BufferDecl {
    fn instance(&self) -> u64 {
        self.id.instance()
    }
}

impl Declared for UniformDecl {
    fn instance(&self) -> u64 {
        self.id.instance()
    }
}

/// The longest table searched entry by entry. Past it a table keeps an index;
/// up to it, which is nearly every kernel, it is its entries and nothing more.
/// Declaring n uniforms by scan and by index broke even between 64 and 96 on
/// an x86-64 host.
const LONGEST_SCAN: usize = 64;

/// Declarations in slot order: entry `i` is slot `i`, read as a slice. It only
/// grows at the end, so a slot once given never moves.
#[derive(Clone)]
pub struct Declarations<D> {
    entries: Vec<D>,
    /// Instance → the first slot declaring it, for every entry. Built by the
    /// first lookup in a table longer than [`LONGEST_SCAN`], and kept in step
    /// from then on.
    index: Option<Box<Memo<u64, u64>>>,
}

impl<D> Declarations<D> {
    pub(crate) const fn new() -> Self {
        Self {
            entries: Vec::new(),
            index: None,
        }
    }

    /// Forget every entry, keeping the storage.
    pub(crate) fn clear(&mut self) {
        self.entries.clear();
        if let Some(index) = &mut self.index {
            index.clear();
        }
    }

    pub(crate) fn into_vec(self) -> Vec<D> {
        self.entries
    }

    /// Bytes held on the heap: the entries, and the index if there is one.
    pub(crate) fn heap_bytes(&self) -> usize {
        self.entries.capacity() * size_of::<D>()
            + self.index.as_ref().map_or(0, |index| {
                size_of::<Memo<u64, u64>>() + index.len() * size_of::<(u64, u64)>()
            })
    }
}

#[expect(
    private_bounds,
    reason = "every method here is crate-private, as the bound is"
)]
impl<D: Declared> Declarations<D> {
    /// The first slot declaring `decl`'s instance, if one does.
    #[inline]
    pub(crate) fn find(&mut self, decl: &D) -> Option<u64> {
        let instance = decl.instance();
        if self.index.is_none() && self.entries.len() <= LONGEST_SCAN {
            let scanned = self.entries.iter().position(|d| d.instance() == instance);
            return scanned.map(|slot| slot as u64);
        }
        self.find_indexed(instance)
    }

    /// [`find`](Self::find) past the scan, building the index if this is the
    /// first lookup there. Out of line, so a short table's lookup is its scan.
    #[inline(never)]
    fn find_indexed(&mut self, instance: u64) -> Option<u64> {
        let entries = &self.entries;
        let index = self.index.get_or_insert_with(|| {
            // Last to first, so the first slot naming an instance wins.
            let slots = entries.iter().enumerate().rev();
            Box::new(slots.map(|(slot, d)| (d.instance(), slot as u64)).collect())
        });
        index.get(&instance).copied()
    }

    /// The slot declaring `decl`'s instance, the next one if none does yet.
    ///
    /// # Panics
    ///
    /// Panics with `disagreement` if that slot declares the instance as
    /// something else.
    #[inline]
    pub(crate) fn slot_for(&mut self, decl: D, disagreement: &str) -> u64 {
        if let Some(slot) = self.find(&decl) {
            assert_eq!(self.entries[slot as usize], decl, "{disagreement}");
            return slot;
        }
        let slot = self.entries.len() as u64;
        self.entries.push(decl);
        if let Some(index) = &mut self.index {
            index.insert(decl.instance(), slot);
        }
        slot
    }
}

impl<D> Default for Declarations<D> {
    fn default() -> Self {
        Self::new()
    }
}

impl<D> From<Vec<D>> for Declarations<D> {
    fn from(entries: Vec<D>) -> Self {
        Self {
            entries,
            index: None,
        }
    }
}

impl<D> core::ops::Deref for Declarations<D> {
    type Target = [D];

    fn deref(&self) -> &[D] {
        &self.entries
    }
}

impl<D: PartialEq> PartialEq for Declarations<D> {
    fn eq(&self, other: &Self) -> bool {
        self.entries == other.entries
    }
}

impl<D: core::fmt::Debug> core::fmt::Debug for Declarations<D> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        self.entries.fmt(f)
    }
}

/// Environment tables for buffers and uniforms.
#[derive(Clone, Default, Debug, PartialEq)]
pub struct Environment {
    pub buffers: Declarations<BufferDecl>,
    pub uniforms: Declarations<UniformDecl>,
}

impl Environment {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn slot_for_buffer(&mut self, decl: BufferDecl) -> BufferId {
        let slot = self.buffers.slot_for(
            decl,
            "two declarations share a BufferIdentity but disagree on extents",
        );
        BufferId(slot as u16)
    }

    pub fn slot_for_uniform(&mut self, decl: UniformDecl) -> UniformId {
        UniformId(self.uniforms.slot_for(
            decl,
            "two declarations share a UniformIdentity but disagree on default",
        ))
    }
}

/// Splicing: copy donor subgraph into `builder`, remapping buffer and uniform
/// slots into `env` by identity.
///
/// Every uniform the donor *declares* joins `env`, in the donor's
/// declaration order, before any node is copied — read or not, and whatever
/// order the walk would first reach them in. A kernel's declaration order is
/// the positional binding of its arguments (`UniformBlock::set_declared`, a
/// `kernel!` entry's `Args`), so a composition must keep it: the
/// receiver's declarations, then each operand's, each in its own order. Had
/// the walk declared them, `c + entry(..)` would hold the entry's arguments
/// permuted and its unread ones dropped — the same count, bound to the
/// wrong places. Buffers bind by identity, never by position, so they are
/// declared as the walk reaches them.
pub(crate) fn splice(
    builder: &mut Builder<ExprData>,
    env: &mut Environment,
    root: Node<'_, ExprData>,
    donor_env: &Environment,
) -> Id {
    let mut table = root.dag().side_table(None);
    // A named sampler can read a slot without an explicit Buffer node.
    let buf_map: Vec<_> = donor_env
        .buffers
        .iter()
        .map(|&d| env.slot_for_buffer(d))
        .collect();
    let uni_map: Vec<UniformId> = donor_env
        .uniforms
        .iter()
        .map(|decl| env.slot_for_uniform(*decl))
        .collect();

    let mut stack = alloc::vec![(root, false)];
    while let Some((node, expanded)) = stack.pop() {
        if table[node].is_some() {
            continue;
        }
        if expanded {
            let data = match node.get() {
                ExprData::Buffer(b) => {
                    let slot = buf_map[b.0 as usize];
                    ExprData::Buffer(slot)
                }
                ExprData::Uniform(u) => ExprData::Uniform(uni_map[u.0 as usize]),
                other => other.clone(),
            };
            let child_ids: Vec<Id> = node
                .children()
                .map(|c| table[c].expect("child must have been copied"))
                .collect();
            let id = builder.push_unique(data, &child_ids);
            table[node] = Some(id);
        } else {
            stack.push((node, true));
            for child in node.children() {
                if table[child].is_none() {
                    stack.push((child, false));
                }
            }
        }
    }
    table[root].expect("root must have been copied")
}

// ────────────────────────────────────────── Inherent Node APIs ────────────────

impl<'a> Node<'a, ExprData> {
    /// Depth of the expression subtree rooted at `self`: the most nodes on
    /// one path from it to a leaf. Iterative, and once per node: a layout can
    /// be a chain of thirty thousand operations.
    #[must_use]
    pub fn depth(self) -> usize {
        let mut depth: BTreeMap<u32, usize> = BTreeMap::new();
        let mut stack = alloc::vec![(self, false)];
        while let Some((node, expanded)) = stack.pop() {
            if depth.contains_key(&node.index()) {
                continue;
            }
            if expanded {
                let below = node.children().map(|c| depth[&c.index()]).max();
                depth.insert(node.index(), 1 + below.unwrap_or(0));
                continue;
            }
            stack.push((node, true));
            stack.extend(
                node.children()
                    .filter(|c| !depth.contains_key(&c.index()))
                    .map(|c| (c, false)),
            );
        }
        depth[&self.index()]
    }

    /// Whether any node in `self`'s reachable subgraph is a `Var`.
    #[must_use]
    pub fn has_var(self) -> bool {
        self.descendants().any(|x| matches!(*x, ExprData::Var(_)))
    }

    /// Whether any constant in `self`'s reachable subgraph is NaN or infinity.
    #[must_use]
    pub fn has_degenerate(self) -> bool {
        self.descendants().any(|x| match *x {
            ExprData::Const(Lit::Real(v)) => v.is_nan() || v.is_infinite(),
            _ => false,
        })
    }

    /// The header of this fold: its fold and how its bounds are held.
    ///
    /// # Panics
    ///
    /// Panics if this node is not a `Reduce`: only a fold has a header.
    #[must_use]
    pub fn fold_header(self) -> FoldHeader {
        let ExprData::Reduce(header) = *self else {
            panic!(
                "fold_header: {:?} is not a Reduce — only a fold has a header",
                *self
            );
        };
        header
    }

    /// This fold's range, when it is known: `Some` when both bounds are
    /// literals, `None` when either is a value — the one reader of a fold's
    /// range on a term ([`KnownRange::of`] is the definition it shares).
    ///
    /// # Panics
    ///
    /// Panics if this node is not a `Reduce`: only a fold has a range, and
    /// asking another node for one is a caller that lost track of which node
    /// it holds.
    #[must_use]
    pub fn known_range(self) -> Option<KnownRange> {
        let ExprData::Reduce(header) = *self else {
            panic!(
                "known_range: {:?} is not a Reduce — only a fold has a range",
                *self
            );
        };
        header.known_range()
    }

    /// Whether anything this node reaches names a kernel by content — a
    /// `Ref` or an `Apply` — which every pass that reads structure must
    /// expand, refuse, or hold as a unit.
    #[must_use]
    pub fn names_a_kernel(self) -> bool {
        self.descendants().any(|n| names_a_kernel(&n))
    }

    /// The lowest index this term reads that no fold within it binds — a
    /// reduction binder's `Var`, or a placeholder's — or `None` when the term
    /// is **closed**: every index it reads is bound by a `Reduce` around the
    /// read, inside it.
    ///
    /// `Var`'s index space is three namespaces stacked in one integer —
    /// coordinates, then the reserved retired axes, then reduction binders,
    /// then a binder's under-construction placeholder. A coordinate is read,
    /// never bound, and is not an index; everything from the first binder up
    /// is one, and a term that reads one it does not bind means nothing on
    /// its own: its value depends on a fold outside it. That is the question
    /// a name ([`Kernel::by_ref`](crate::ir::Kernel::by_ref)) and a kernel-typed
    /// argument ([`ExprArena::admit`](crate::ir::ExprArena::admit)) both ask.
    ///
    /// Scoped, not a scan: a binder read under the `Reduce` that binds it is
    /// bound, and the same `Var` read outside it is free. A fold's bound is
    /// read outside the fold's binding, so a binder its bound reads is free
    /// in the fold (L4's shape). Reachable from this node, not every node of
    /// its graph: a graph keeps what a rebuild replaced, and nothing
    /// evaluates that.
    #[must_use]
    pub fn free_index(self) -> Option<u8> {
        /// One bit per `Var` index a `u8` can name.
        type Indices = [u128; 2];
        fn bit(index: u8) -> Indices {
            let mut indices = [0; 2];
            indices[usize::from(index / 128)] = 1 << (index % 128);
            indices
        }
        fn union([low, high]: Indices, [other_low, other_high]: Indices) -> Indices {
            [low | other_low, high | other_high]
        }
        let reach = self.index() as usize + 1;
        let mut reached = alloc::vec![false; reach];
        let mut has_placeholder = false;
        for n in self.descendants() {
            reached[n.index() as usize] = true;
            has_placeholder |= matches!(*n, ExprData::Placeholder(_));
        }
        // Children precede their parents in a graph, so one ascending pass
        // sees every child's free indices before its parent asks for them.
        let mut free: Vec<Indices> = alloc::vec![[0; 2]; reach];
        let dag = self.dag();
        for index in (0..reach).filter(|&index| reached[index]) {
            let n = dag.get(index as u32);
            let read = |c: Node<'_, ExprData>| free[c.index() as usize];
            free[index] = match *n {
                ExprData::Var(i) if i >= REDUCE_BINDER_BASE => bit(i),
                ExprData::Reduce(header) => {
                    // The body, then each value bound: a bound is outside its
                    // fold's binding, so what it reads is free in the fold,
                    // unmasked.
                    let bound = bit(header.fold().binder().var());
                    let mut kids = n.children();
                    let [low, high] = read(kids.next().expect("a Reduce has its body"));
                    kids.fold([low & !bound[0], high & !bound[1]], |acc, value| {
                        union(acc, read(value))
                    })
                }
                _ => n.children().fold([0; 2], |acc, c| union(acc, read(c))),
            };
        }
        match free[self.index() as usize] {
            [0, 0] if has_placeholder => Some(REDUCE_BINDER_BASE),
            [0, 0] => None,
            [0, high] => Some(128 + high.trailing_zeros() as u8),
            [low, _] => Some(low.trailing_zeros() as u8),
        }
    }

    /// Check if any retired coordinate axis (Z=2 or W=3) is referenced.
    #[must_use]
    pub fn retired_axis(self) -> Option<u8> {
        self.descendants().find_map(|x| match *x {
            ExprData::Var(i) if RETIRED_COORD_AXES.contains(&i) => Some(i),
            _ => None,
        })
    }

    /// Count unique nodes in `self`'s reachable subgraph.
    #[must_use]
    pub fn node_count(self) -> usize {
        self.descendants().count()
    }

    /// Structural equality between this subtree and `other`.
    #[must_use]
    pub fn subtree_eq(self, other: Node<'_, ExprData>) -> bool {
        // Iterative: a layout can be a chain of thirty thousand operations.
        let mut pairs = alloc::vec![(self, other)];
        while let Some((a, b)) = pairs.pop() {
            if *a != *b || a.child_count() != b.child_count() {
                return false;
            }
            pairs.extend(a.children().zip(b.children()));
        }
        true
    }
}

/// Whether a node names a kernel by content rather than containing it: the
/// one definition both [`Node::names_a_kernel`] and
/// [`ExprArena::names_a_kernel`](crate::ir::ExprArena::names_a_kernel) ask of
/// each node they scan.
pub(crate) fn names_a_kernel(data: &ExprData) -> bool {
    matches!(data, ExprData::Ref(_) | ExprData::Apply(_))
}

// ────────────────────────────────────────── Traversal Functions ───────────────

/// Depth of the expression tree rooted at `n`.
#[must_use]
pub fn depth(n: Node<'_, ExprData>) -> usize {
    n.depth()
}

/// Bottom-up depth analysis for an entire DAG.
#[must_use]
pub fn compute_dag_depth(dag: &Dag<ExprData>) -> SideTable<usize> {
    let mut table = dag.side_table(0usize);
    for n in dag.iter() {
        table[n] = 1 + n.children().map(|c| table[c]).max().unwrap_or(0);
    }
    table
}

/// Whether any node in `n`'s reachable subgraph is a `Var`.
#[must_use]
pub fn has_var(n: Node<'_, ExprData>) -> bool {
    n.has_var()
}

/// Whether any constant in `n`'s reachable subgraph is NaN or infinity.
#[must_use]
pub fn has_degenerate(n: Node<'_, ExprData>) -> bool {
    n.has_degenerate()
}

/// Check if any retired coordinate axis (Z=2 or W=3) is referenced.
#[must_use]
pub fn retired_axis(n: Node<'_, ExprData>) -> Option<u8> {
    n.retired_axis()
}

/// Count unique nodes in `n`'s reachable subgraph.
#[must_use]
pub fn node_count_subtree(n: Node<'_, ExprData>) -> usize {
    n.node_count()
}

/// Structural equality between two expression subtrees.
#[must_use]
pub fn subtree_eq(a: Node<'_, ExprData>, b: Node<'_, ExprData>) -> bool {
    a.subtree_eq(b)
}

// ────────────────────────────────────────── Tests ─────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    /// What a term graph stores per node, in either phase, pinned as a byte
    /// count: measured, not budgeted. `ExprData` is a `FoldHeader` packed
    /// into the widest variant of its own. A change that still fits the
    /// stored width fails here with a number.
    #[test]
    fn what_a_node_costs_is_measured_not_budgeted() {
        assert_eq!(
            core::mem::size_of::<ExprData>(),
            16,
            "ExprData: the FoldHeader's 16 bytes and no more; the tag fits its niches"
        );
    }

    #[test]
    fn builder_ext_and_traversals() {
        let mut b = Builder::new();
        let x = b.push_var(0);
        let c = b.push_lit(Lit::Real(2.0));
        let mul = b.push_nary(OpKind::Mul, &[x, c]);
        let add = b.push_nary(OpKind::Add, &[mul, x]);
        let rooted = b.finish(&[add]);

        let root = rooted.entry();
        assert_eq!(depth(root), 3);
        assert!(has_var(root));
        assert!(!has_degenerate(root));
        assert_eq!(retired_axis(root), None);
        assert_eq!(node_count_subtree(root), 4); // add, mul, x, c (x shared)
    }

    #[test]
    fn subtree_equality() {
        let mut b1 = Builder::new();
        let x1 = b1.push_var(0);
        let c1 = b1.push_lit(Lit::Real(42.0));
        let add1 = b1.push_nary(OpKind::Add, &[x1, c1]);
        let r1 = b1.finish(&[add1]);

        let mut b2 = Builder::new();
        let x2 = b2.push_var(0);
        let c2 = b2.push_lit(Lit::Real(42.0));
        let add2 = b2.push_nary(OpKind::Add, &[x2, c2]);
        let r2 = b2.finish(&[add2]);

        assert!(subtree_eq(r1.entry(), r2.entry()));
    }

    #[test]
    fn copy_and_substitute() {
        let mut b1 = Builder::new();
        let x = b1.push_var(0);
        let c = b1.push_lit(Lit::Real(10.0));
        let root1 = b1.push_nary(OpKind::Mul, &[x, c]);
        let r1 = b1.finish(&[root1]);

        let mut b2 = Builder::new();
        let y = b2.push_var(1);
        let subbed = substitute_vars(&mut b2, r1.entry(), &[(0, y)]);
        let r2 = b2.finish(&[subbed]);

        let root2 = r2.entry();
        assert_eq!(root2.op(), Some(OpKind::Mul));
        let mut kids = root2.children();
        let left = kids.next().unwrap();
        let right = kids.next().unwrap();
        assert_eq!(*left, ExprData::Var(1));
        assert_eq!(*right, ExprData::constant(10.0));
    }

    #[test]
    fn splice_merges_environment() {
        let mut donor_b = Builder::new();
        let mut donor_env = Environment::new();
        let u_decl = crate::ir::Uniform::new(3.5).decl();
        let u_id = donor_env.slot_for_uniform(u_decl);
        let u_node = donor_b.push_uniform(u_id);
        let x = donor_b.push_var(0);
        let donor_root = donor_b.push_nary(OpKind::Add, &[x, u_node]);
        let donor_rooted = donor_b.finish(&[donor_root]);

        let mut target_b = Builder::new();
        let mut target_env = Environment::new();
        let spliced_root = splice(
            &mut target_b,
            &mut target_env,
            donor_rooted.entry(),
            &donor_env,
        );
        let target_rooted = target_b.finish(&[spliced_root]);

        assert_eq!(target_env.uniforms.len(), 1);
        assert_eq!(target_env.uniforms[0], u_decl);
        let r = target_rooted.entry();
        assert_eq!(r.op(), Some(OpKind::Add));
    }

    /// A spliced operand's uniforms follow the receiver's in the operand's
    /// own declaration order — not the order the walk reaches them in, and
    /// not only the ones it reads — because that order is how arguments
    /// are bound by position.
    #[test]
    fn splice_keeps_the_donors_declaration_order() {
        let [r, a, b, c] = [1.0, 2.0, 3.0, 4.0].map(|v| crate::ir::Uniform::new(v).decl());
        let mut donor_b = Builder::new();
        let mut donor_env = Environment::new();
        let [sa, _sb, sc] = [a, b, c].map(|decl| donor_env.slot_for_uniform(decl));
        // `c` is reached first, `a` second, and `b` never.
        let (uc, ua) = (donor_b.push_uniform(sc), donor_b.push_uniform(sa));
        let donor_root = donor_b.push_nary(OpKind::Sub, &[uc, ua]);
        let donor_rooted = donor_b.finish(&[donor_root]);

        let mut target_b = Builder::new();
        let mut target_env = Environment::new();
        target_env.slot_for_uniform(r);
        splice(
            &mut target_b,
            &mut target_env,
            donor_rooted.entry(),
            &donor_env,
        );
        assert_eq!(*target_env.uniforms, [r, a, b, c]);
    }

    /// Slots number declarations by first sight on both sides of
    /// [`LONGEST_SCAN`], and a repeat finds the slot it was given, in the
    /// table, in a clone of it, and in one cleared and filled again.
    #[test]
    fn slots_are_first_sight_order_past_the_scan() {
        let decls: Vec<UniformDecl> = (0..3 * LONGEST_SCAN)
            .map(|i| crate::ir::Uniform::new(i as f32).decl())
            .collect();
        let fill = |env: &mut Environment, order: &[UniformDecl]| {
            for (i, &decl) in order.iter().enumerate() {
                assert_eq!(env.slot_for_uniform(decl), UniformId(i as u64));
                assert_eq!(env.slot_for_uniform(order[0]), UniformId(0));
                assert_eq!(env.slot_for_uniform(decl), UniformId(i as u64));
            }
            assert_eq!(*env.uniforms, *order);
        };
        let (most, rest) = decls.split_at(2 * LONGEST_SCAN);
        let mut env = Environment::new();
        fill(&mut env, most);

        let mut grown = env.clone();
        for &decl in rest {
            grown.slot_for_uniform(decl);
        }
        assert_eq!(*grown.uniforms, *decls);
        assert_eq!(*env.uniforms, *most, "the clone's growth is its own");

        env.uniforms.clear();
        let reversed: Vec<UniformDecl> = decls.iter().rev().copied().collect();
        fill(&mut env, &reversed);
    }

    /// A table adopted whole may name one instance twice; the first slot is
    /// the one found, scanned or indexed.
    #[test]
    fn a_repeated_instance_is_found_at_its_first_slot() {
        for len in [2, 3 * LONGEST_SCAN] {
            let mut entries: Vec<UniformDecl> = (0..len)
                .map(|i| crate::ir::Uniform::new(i as f32).decl())
                .collect();
            let first = entries[0];
            entries.push(first);
            let mut table = Declarations::from(entries);
            assert_eq!(table.find(&first), Some(0));
            assert_eq!(table.find(&crate::ir::Uniform::new(0.0).decl()), None);
            assert_eq!(table.len(), len + 1, "a lookup declares nothing");
        }
    }

    /// A fold node's edges are its body and one per value bound, and the
    /// builder refuses a node whose edges disagree with its header.
    #[test]
    #[should_panic(expected = "value bounds was given")]
    fn a_fold_with_a_child_its_header_has_no_bound_for_is_refused() {
        let binder = crate::ir::fold::Binder::from_slot(0).expect("slot 0");
        let header = FoldHeader::new(
            crate::ir::fold::Fold::new(crate::ir::fold::Monoid::SUM, binder),
            crate::ir::fold::Bound::Lit(0),
            crate::ir::fold::Bound::Lit(4),
        );
        let mut b = Builder::new();
        let x = b.push_var(0);
        let _refused = b.push_reduce(header, &[x, x]);
    }

    #[test]
    fn an_arena_and_its_layout_roundtrip() {
        let mut arena = crate::ir::arena::ExprArena::new();
        let x = arena.push_var(0);
        let c = arena.push_const(7.5);
        let add = arena.push_binary(OpKind::Add, x, c);

        let (rooted, env) = layout_of(&arena, &[add]);
        let root = rooted.entry();
        assert_eq!(root.op(), Some(OpKind::Add));
        assert_eq!(root.depth(), 2);

        let (arena2, roots) = arena_of(&rooted, &[root], &env);
        assert_eq!(arena2.depth(roots[0]), 2);
    }
}
