//! An arena-backed DAG whose consumers never see the arena.
//!
//! `no_std`; needs `alloc` for the two backing `Vec`s and the memo.
//!
//! Construction is index-based and private to `Builder`, which hands
//! back an `Id`.
//! Consumption is handle-based: everything downstream takes a
//! `Node<'a, T>`, a `Copy` pair of `(&Dag, u32)`, which exposes
//! only `.get()`, `Deref<Target = T>`, `.children()`, `.descendants()`.
//!
//! Acyclicity is an invariant of the constructor, not a runtime check:
//! a node may only point at nodes that already exist, so every edge
//! goes from a higher index to a lower one. Consequences worth knowing:
//!   - index order is a reverse topological order (children first);
//!   - no cycle detection, no `visited` set needed to terminate;
//!   - a node's edges are contiguous, so children iterate as a slice.
//!
//! The lifecycle is build-once: `Builder` accumulates, `finish()` freezes
//! it into a `Rooted`, and reading happens after. That is narrower than
//! `ExprArena`'s `&mut self` methods *look*, but not narrower than what
//! they actually do — every one of them is already pure at its call site,
//! and `Kernel` clones its arena before composing, so composition is
//! already "fresh graph, splice, done". An earlier draft of these docs
//! claimed the interleaving ruled `ExprArena` out; it does not.
//!
//! `ExprArena` is a `Builder<ExprData>` and keeps no storage of its own: its
//! one read API is this module's `Node`, and its `ExprId` is a private
//! position that only the arena mints (`at`, `id_of`) — there is no node
//! view beside `Node` and no offset to name
//! (docs/compiler/2026-12-14-one-term-two-phases.md, U7).

extern crate alloc;
#[cfg(test)]
extern crate std;

use alloc::vec;
use alloc::vec::Vec;

// `BTreeMap` (needs only `Ord`, always available via `alloc`) is the
// unconditional fallback so this crate keeps building under
// `--no-default-features` — no_std, no optional deps. `hash-memo` upgrades
// it to a `hashbrown::HashMap` (needs `Eq + Hash` instead) for callers who
// want the faster lookup and can afford the dependency. Crate-visible: the
// key walk and the link step index a uniform table by identity through the
// same alias, so there is one answer to "which map under `no_std`".
#[cfg(feature = "hash-memo")]
pub(crate) type Memo<K, V> = hashbrown::HashMap<K, V>;
#[cfg(not(feature = "hash-memo"))]
pub(crate) type Memo<K, V> = alloc::collections::BTreeMap<K, V>;

use core::fmt;
use core::hash::{Hash, Hasher};
use core::ops::Deref;

/// Build-time handle. Opaque, and never needed by consumers.
///
/// The guarantee is over *construction* and *observation* both: there is no
/// public constructor and no public accessor, so the only way to hold one is
/// to have been given it by `push`/`intern`, the only thing it can be spent
/// on is the `Builder` that issued it, and `Debug` does not render the
/// underlying index — printing an `Id` learns nothing that could be turned
/// back into one or compared against another builder's.
#[derive(Copy, Clone, PartialEq, Eq)]
pub(crate) struct Id(u32);

impl fmt::Debug for Id {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // No index: printing an `Id` must not hand back the thing the type
        // exists to withhold. `Dag::push`'s panic on a foreign/not-yet-built
        // child names the failure, not the index, for the same reason.
        f.write_str("Id")
    }
}

impl Id {
    /// This id's dense position — the same integer [`Node::index`] reads
    /// off a handle at this position.
    ///
    /// `pub(crate)`, not part of the withholding [`fmt::Debug`] respects:
    /// a representation that keeps its own *translated* public handle over
    /// this crate's boundary — [`ExprArena`](crate::ir::arena::ExprArena)'s
    /// `ExprId`, dense from zero in exactly this same order — needs to
    /// convert one of its handles into an `Id` to grow the `Dag` further,
    /// and back into its own handle to hand out. Ordinary consumers reach
    /// the DAG through [`Node`], never through this.
    pub(crate) fn index(self) -> u32 {
        self.0
    }

    /// The id at dense position `ix` — the inverse of [`Self::index`], for
    /// the same translated-handle reason. Does not check `ix` against any
    /// `Dag`; the caller's own translated handle already came from one.
    pub(crate) fn from_index(ix: u32) -> Self {
        Self(ix)
    }
}

struct Slot<T> {
    value: T,
    edge_start: u32,
    edge_len: u32,
}

/// Which DAG a [`Scratch`] or [`SideTable`] was built for.
///
/// Minted, not read off the DAG's address. An address answers "where does
/// this live right now", which is not the question: a `Dag` that is moved —
/// boxed, or returned in a tuple beside its own scratch — is the same DAG at
/// a new address, and a fresh `Dag` allocated where a dropped one used to sit
/// is a different DAG at the same one. Both mistakes are silent under a
/// pointer comparison and impossible under a minted one.
///
/// Same discipline, for the same reason, as `BufferIdentity` and
/// `UniformIdentity` in `arena.rs`: identity is provenance.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct DagIdentity(u32);

impl DagIdentity {
    /// Mint an identity distinct from every other in this process.
    ///
    /// # Panics
    ///
    /// Panics if the counter is exhausted, rather than wrapping onto a live
    /// identity and letting two unrelated DAGs share a scratch.
    fn mint() -> Self {
        static NEXT: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);
        // `try_update`, not `fetch_add` + assert: the add would wrap
        // *before* the assert fires, so a caught panic would leave the
        // counter back on a live identity. Declining to store leaves it
        // permanently exhausted instead. (`arena.rs`'s `mint_identity` has
        // the long version of this note.)
        Self(
            NEXT.try_update(
                core::sync::atomic::Ordering::Relaxed,
                core::sync::atomic::Ordering::Relaxed,
                |n| n.checked_add(1),
            )
            .unwrap_or_else(|_| panic!("DagIdentity: counter exhausted")),
        )
    }
}

pub struct Dag<T> {
    identity: DagIdentity,
    nodes: Vec<Slot<T>>,
    edges: Vec<u32>,
}

impl<T: Clone> Clone for Dag<T> {
    fn clone(&self) -> Self {
        Dag {
            // A clone is a different DAG, so it mints rather than copies:
            // the original's `Scratch` must not silently accept it. Today
            // the two agree on length and shape, so accepting would be
            // harmless — which is exactly the kind of "true until someone
            // edits it" reasoning the identity exists to stop relying on.
            identity: DagIdentity::mint(),
            nodes: self
                .nodes
                .iter()
                .map(|s| Slot {
                    value: s.value.clone(),
                    edge_start: s.edge_start,
                    edge_len: s.edge_len,
                })
                .collect(),
            edges: self.edges.clone(),
        }
    }
}

impl<T> Dag<T> {
    fn new() -> Self {
        Dag {
            identity: DagIdentity::mint(),
            nodes: Vec::new(),
            edges: Vec::new(),
        }
    }

    /// Truncate to zero nodes without deallocating backing storage — the
    /// same "ready for reuse" shape
    /// [`ExprArena::clear`](crate::ir::arena::ExprArena::clear) already
    /// promised before it was `Builder`-backed, for a caller (a generator
    /// clearing its scratch arena once per draw) that reuses one `Dag`
    /// across many builds rather than allocating a fresh one each time.
    ///
    /// Mints a new identity: an old `Scratch`/`SideTable` sized for the
    /// pre-clear node count must not silently be accepted by the
    /// post-clear (and generally smaller) one.
    pub(crate) fn clear(&mut self) {
        self.identity = DagIdentity::mint();
        self.nodes.clear();
        self.edges.clear();
    }

    /// Add a node whose children already exist. Panics on a foreign or
    /// not-yet-created child, which is the only way a cycle could appear.
    fn push(&mut self, value: T, children: &[Id]) -> Id {
        let edge_start = self.edges.len() as u32;
        let here = self.nodes.len() as u32;
        for c in children {
            assert!(c.0 < here, "child does not exist yet in this builder");
            self.edges.push(c.0);
        }
        self.nodes.push(Slot {
            value,
            edge_start,
            edge_len: children.len() as u32,
        });
        Id(here)
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Backing heap bytes owned by this DAG's node and edge vectors.
    pub(crate) fn heap_bytes(&self) -> usize {
        self.nodes.capacity() * core::mem::size_of::<Slot<T>>()
            + self.edges.capacity() * core::mem::size_of::<u32>()
    }

    /// Whether `node` is one of this DAG's own nodes: the same minted
    /// identity, not merely a position in range. A handle into a clone, or
    /// into any other DAG, is refused, as [`Scratch`] and [`SideTable`]
    /// refuse one.
    pub(crate) fn owns(&self, node: Node<'_, T>) -> bool {
        node.dag.identity == self.identity
    }

    /// Every node, children strictly before parents.
    #[must_use = "iterators do nothing unless consumed"]
    pub fn iter(&self) -> impl DoubleEndedIterator<Item = Node<'_, T>> + '_ {
        (0..self.nodes.len() as u32).map(move |ix| Node { dag: self, ix })
    }

    /// Nodes nothing points at. O(V + E).
    pub fn roots(&self) -> impl Iterator<Item = Node<'_, T>> + '_ {
        let mut has_parent = vec![false; self.nodes.len()];
        for &e in &self.edges {
            has_parent[e as usize] = true;
        }
        self.iter().filter(move |n| !has_parent[n.ix as usize])
    }

    /// The node at dense position `ix` — [`Id::index`]/[`Node::index`]'s
    /// inverse, for the same translated-handle reason
    /// ([`ExprArena`](crate::ir::arena::ExprArena)'s `ExprId`): a caller
    /// holding one of those needs to look a node up by the bare integer it
    /// carries, which [`iter`](Self::iter)/[`roots`](Self::roots) do not
    /// offer (they hand out `Node`s, never take one back by position).
    ///
    /// # Panics
    ///
    /// Panics if `ix >= self.len()`.
    pub(crate) fn get(&self, ix: u32) -> Node<'_, T> {
        assert!(
            (ix as usize) < self.nodes.len(),
            "Dag::get: {ix} is out of bounds for {} nodes",
            self.nodes.len()
        );
        Node { dag: self, ix }
    }
}

/// A node, borrowed. This is the whole consumption surface.
pub struct Node<'a, T> {
    dag: &'a Dag<T>,
    ix: u32,
}

// Manual: derive would demand `T: Copy`/`T: Clone`.
impl<'a, T> Clone for Node<'a, T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<'a, T> Copy for Node<'a, T> {}

impl<'a, T> Node<'a, T> {
    /// Borrow for the arena's lifetime, not the handle's.
    #[must_use]
    pub fn get(self) -> &'a T {
        &self.dag.nodes[self.ix as usize].value
    }

    /// The DAG this node belongs to.
    #[must_use]
    pub fn dag(self) -> &'a Dag<T> {
        self.dag
    }

    /// This node's dense position in its `Dag` — [`Id::index`]'s inverse,
    /// for the same translated-handle reason
    /// ([`ExprArena`](crate::ir::arena::ExprArena)'s `ExprId`). Ordinary
    /// consumers never need this: a `Node` is already the handle, and
    /// `descendants`/`children`/equality all work from it directly.
    pub(crate) fn index(self) -> u32 {
        self.ix
    }

    #[must_use]
    pub fn children(self) -> Children<'a, T> {
        let slot = &self.dag.nodes[self.ix as usize];
        let start = slot.edge_start as usize;
        let end = start + slot.edge_len as usize;
        Children {
            dag: self.dag,
            edges: self.dag.edges[start..end].iter(),
        }
    }

    /// The children, in order, as a slice-shaped value: what a reader
    /// matches on beside the payload, `match (*n, &*n.kids())`.
    ///
    /// Equal, element for element, to [`children`](Self::children)
    /// collected. Owned, so it allocates nothing for the arities every
    /// operation has (up to three) and spills to a `Vec` only for a wider
    /// node.
    #[must_use]
    pub fn kids(self) -> Kids<'a, T> {
        self.select_children(self.children())
    }

    /// Collect a projection of the children with the same inline storage
    /// as the full operand list.
    pub(crate) fn select_children(self, children: impl Iterator<Item = Self>) -> Kids<'a, T> {
        if self.child_count() > KIDS_INLINE {
            return Kids(KidsRepr::Spilled(children.collect()));
        }
        let mut nodes = [self; KIDS_INLINE];
        let mut len = 0;
        for child in children {
            nodes[len] = child;
            len += 1;
        }
        Kids(KidsRepr::Inline { nodes, len })
    }

    #[must_use]
    pub fn child_count(self) -> usize {
        self.dag.nodes[self.ix as usize].edge_len as usize
    }

    #[must_use]
    pub fn is_leaf(self) -> bool {
        self.child_count() == 0
    }

    /// Self and everything reachable, each yielded once, parents before
    /// children. Allocates one bitmap per call.
    #[must_use]
    pub fn descendants(self) -> Descendants<'a, T> {
        Descendants {
            dag: self.dag,
            stack: vec![self.ix],
            seen: vec![false; self.dag.nodes.len()],
        }
    }

    /// Same traversal as `descendants`, borrowing its state instead of
    /// allocating it. The scratch must come from this DAG.
    pub fn descendants_in<'s>(self, scratch: &'s mut Scratch) -> DescendantsIn<'a, 's, T> {
        scratch.begin(self);
        DescendantsIn {
            dag: self.dag,
            scratch,
        }
    }

    /// The payload stored at this node.
    #[must_use]
    pub fn data(&self) -> &T {
        self
    }
}

impl<'a, T> Deref for Node<'a, T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.dag.nodes[self.ix as usize].value
    }
}

// Identity is (arena, index) — two handles into different arenas are
// never equal even if their values are.
impl<'a, T> PartialEq for Node<'a, T> {
    fn eq(&self, other: &Self) -> bool {
        self.ix == other.ix && core::ptr::eq(self.dag, other.dag)
    }
}
impl<'a, T> Eq for Node<'a, T> {}
impl<'a, T> Hash for Node<'a, T> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.ix.hash(state);
        (self.dag as *const Dag<T>).hash(state);
    }
}

impl<'a, T> PartialOrd for Node<'a, T> {
    fn partial_cmp(&self, other: &Self) -> Option<core::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl<'a, T> Ord for Node<'a, T> {
    fn cmp(&self, other: &Self) -> core::cmp::Ordering {
        (self.dag as *const Dag<T>)
            .cmp(&(other.dag as *const Dag<T>))
            .then_with(|| self.ix.cmp(&other.ix))
    }
}

impl<'a, T: fmt::Debug> fmt::Debug for Node<'a, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Node")
            .field("value", self.get())
            .field("children", &self.child_count())
            .finish()
    }
}

pub struct Children<'a, T> {
    dag: &'a Dag<T>,
    edges: core::slice::Iter<'a, u32>,
}

impl<'a, T> Iterator for Children<'a, T> {
    type Item = Node<'a, T>;
    fn next(&mut self) -> Option<Self::Item> {
        let dag = self.dag;
        self.edges.next().map(|&ix| Node { dag, ix })
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.edges.size_hint()
    }
}
impl<'a, T> ExactSizeIterator for Children<'a, T> {}
impl<'a, T> DoubleEndedIterator for Children<'a, T> {
    fn next_back(&mut self) -> Option<Self::Item> {
        let dag = self.dag;
        self.edges.next_back().map(|&ix| Node { dag, ix })
    }
}

/// How many children [`Kids`] holds without allocating: every operation's
/// arity, so only a variadic node spills.
const KIDS_INLINE: usize = 3;

/// A node's children, in order, owned: [`Node::kids`].
///
/// Dereferences to `[Node]`, so a reader binds children by slice pattern.
pub struct Kids<'a, T>(KidsRepr<'a, T>);

enum KidsRepr<'a, T> {
    Inline {
        nodes: [Node<'a, T>; KIDS_INLINE],
        len: usize,
    },
    Spilled(Vec<Node<'a, T>>),
}

impl<'a, T> Deref for Kids<'a, T> {
    type Target = [Node<'a, T>];
    fn deref(&self) -> &[Node<'a, T>] {
        match &self.0 {
            KidsRepr::Inline { nodes, len } => &nodes[..*len],
            KidsRepr::Spilled(nodes) => nodes,
        }
    }
}

impl<'a, T: fmt::Debug> fmt::Debug for Kids<'a, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}

pub struct Descendants<'a, T> {
    dag: &'a Dag<T>,
    stack: Vec<u32>,
    seen: Vec<bool>,
}

impl<'a, T> Iterator for Descendants<'a, T> {
    type Item = Node<'a, T>;
    fn next(&mut self) -> Option<Self::Item> {
        while let Some(ix) = self.stack.pop() {
            if core::mem::replace(&mut self.seen[ix as usize], true) {
                continue;
            }
            let slot = &self.dag.nodes[ix as usize];
            let start = slot.edge_start as usize;
            let end = start + slot.edge_len as usize;
            self.stack
                .extend(self.dag.edges[start..end].iter().rev().copied());
            return Some(Node { dag: self.dag, ix });
        }
        None
    }
}

/// Hash-consing front end. Structurally identical terms collapse to one
/// node, so `Id` equality *is* structural equality and the DAG shares
/// maximally without the caller tracking what it has already built.
///
/// The bound lives here and dies at `finish()`: `Dag<T>` and `Node<'_, T>`
/// stay unbounded, so consumers inherit nothing from the interning
/// strategy. Which bound depends on which `Memo` backs it — `Ord + Clone`
/// for the always-available `BTreeMap` fallback, `Eq + Hash + Clone` when
/// `hash-memo` swaps in a `HashMap`.
#[cfg(not(feature = "hash-memo"))]
pub(crate) trait Key: Ord + Clone {}
#[cfg(not(feature = "hash-memo"))]
impl<T: Ord + Clone> Key for T {}

#[cfg(feature = "hash-memo")]
pub(crate) trait Key: Eq + Hash + Clone {}
#[cfg(feature = "hash-memo")]
impl<T: Eq + Hash + Clone> Key for T {}

/// A payload owns its data while the index retains only its stable identity.
pub(crate) trait Intern: Clone {
    type Identity: Key;
    fn identity(&self) -> Self::Identity;
}

pub(crate) struct Builder<T: Intern> {
    dag: Dag<T>,
    // Keyed on raw indices rather than `Id`, so the memo's `Ord`/`Hash`
    // requirement lands on a `u32` instead of forcing those bounds onto the
    // public handle, which needs neither.
    memo: Memo<(T::Identity, Vec<u32>), u32>,
}

// Manual, like `Dag<T>`'s own: a clone's `dag` mints a new identity (see
// `Dag`'s `Clone` impl), and the memo clones in lockstep since its `u32`
// values are dense positions into that same `dag`, meaningful only paired
// with it. A representation that keeps a `Builder` growing across many
// calls — `ExprArena` — clones the whole arena the way every `Kernel`
// combinator already does (composition is "fresh graph, splice, done"),
// so this has to exist for that `#[derive(Clone)]` to keep working.
impl<T: Intern> Clone for Builder<T> {
    fn clone(&self) -> Self {
        Builder {
            dag: self.dag.clone(),
            memo: self.memo.clone(),
        }
    }
}

impl<T: Intern> Default for Builder<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Intern> Builder<T> {
    #[must_use]
    pub(crate) fn new() -> Self {
        Builder {
            dag: Dag::new(),
            memo: Memo::new(),
        }
    }

    #[must_use]
    pub(crate) fn with_capacity(nodes: usize, edges: usize) -> Self {
        Builder {
            dag: Dag {
                identity: DagIdentity::mint(),
                nodes: Vec::with_capacity(nodes),
                edges: Vec::with_capacity(edges),
            },
            memo: Memo::new(),
        }
    }

    /// Read access to what has been built so far, before [`Self::finish`].
    ///
    /// A representation that grows a `Dag` incrementally over its own
    /// public API calls, rather than accumulating everything and finishing
    /// once — [`ExprArena`](crate::ir::arena::ExprArena) is the one today —
    /// needs to look a node up (by [`Dag::get`], keyed by its own
    /// translated handle) between pushes, which nothing on `Builder`
    /// itself offers.
    pub(crate) fn dag(&self) -> &Dag<T> {
        &self.dag
    }

    /// Truncate to zero nodes without deallocating backing storage, and
    /// forget every interned key. See [`Dag::clear`].
    pub(crate) fn clear(&mut self) {
        self.dag.clear();
        self.memo.clear();
    }

    pub(crate) fn intern(&mut self, value: T, children: &[Id]) -> Id {
        let key = (
            value.identity(),
            children.iter().map(|c| c.0).collect::<Vec<_>>(),
        );
        if let Some(&ix) = self.memo.get(&key) {
            return Id(ix);
        }
        let id = self.dag.push(value, children);
        self.memo.insert(key, id.0);
        id
    }

    /// Uninterned insert, for nodes that must stay distinct despite
    /// comparing equal (fresh temporaries, debug markers).
    pub(crate) fn push_unique(&mut self, value: T, children: &[Id]) -> Id {
        self.dag.push(value, children)
    }

    /// Spends the ids. Entry points are recorded as indices, so the
    /// caller's `Id`s die with the builder and consumers start from
    /// `Rooted::entries()` — a handle iterator.
    #[must_use]
    pub(crate) fn finish(self, entries: &[Id]) -> Rooted<T> {
        let n = self.dag.nodes.len() as u32;
        let entries = entries
            .iter()
            .map(|e| {
                assert!(e.0 < n, "entry point from a foreign builder");
                e.0
            })
            .collect();
        Rooted {
            dag: self.dag,
            entries,
        }
    }
}

/// A finished DAG plus its declared entry points. This is what crosses
/// the phase boundary; `Id` does not.
pub struct Rooted<T> {
    dag: Dag<T>,
    entries: Vec<u32>,
}

impl<T: Clone> Clone for Rooted<T> {
    fn clone(&self) -> Self {
        Rooted {
            dag: self.dag.clone(),
            entries: self.entries.clone(),
        }
    }
}

impl<T> Rooted<T> {
    /// The nodes the builder was told to keep.
    #[must_use = "iterators do nothing unless consumed"]
    pub fn entries(&self) -> impl ExactSizeIterator<Item = Node<'_, T>> + '_ {
        self.entries
            .iter()
            .map(move |&ix| Node { dag: &self.dag, ix })
    }

    #[must_use]
    pub fn entry(&self) -> Node<'_, T> {
        assert_eq!(self.entries.len(), 1, "not a single-entry DAG");
        Node {
            dag: &self.dag,
            ix: self.entries[0],
        }
    }

    /// Access the i-th declared entry point.
    #[must_use]
    pub fn entry_at(&self, idx: usize) -> Node<'_, T> {
        Node {
            dag: &self.dag,
            ix: self.entries[idx],
        }
    }

    /// Backing heap bytes owned by this rooted DAG.
    pub(crate) fn heap_bytes(&self) -> usize {
        self.dag.heap_bytes() + self.entries.capacity() * core::mem::size_of::<u32>()
    }
}

impl<T> Deref for Rooted<T> {
    type Target = Dag<T>;
    fn deref(&self) -> &Dag<T> {
        &self.dag
    }
}

/// Reusable walk state: the visited marks plus the DFS stack. Created
/// once, cleared per walk, so a traversal in a loop allocates nothing
/// after the stack reaches its high-water mark.
///
/// The clear is an O(V) `fill`, which beats the O(V) zeroing `vec!` was
/// already doing and drops the allocator call. If you walk tiny
/// subgraphs of a large arena often enough for that memset to show up,
/// swap `seen` for `Vec<u32>` epoch stamps: O(1) reset, 4x the memory.
pub struct Scratch {
    seen: Vec<bool>,
    stack: Vec<u32>,
    owner: DagIdentity,
}

impl Scratch {
    fn begin<T>(&mut self, n: Node<'_, T>) {
        assert_eq!(
            n.dag.identity, self.owner,
            "scratch used with a node from another DAG"
        );
        self.seen.fill(false);
        self.stack.clear();
        self.stack.push(n.ix);
    }

    /// Nodes the scratch can mark. Equals the arena's node count.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.seen.len()
    }
}

pub struct DescendantsIn<'a, 's, T> {
    dag: &'a Dag<T>,
    scratch: &'s mut Scratch,
}

impl<'a, 's, T> Iterator for DescendantsIn<'a, 's, T> {
    type Item = Node<'a, T>;
    fn next(&mut self) -> Option<Self::Item> {
        while let Some(ix) = self.scratch.stack.pop() {
            if core::mem::replace(&mut self.scratch.seen[ix as usize], true) {
                continue;
            }
            let s = &self.dag.nodes[ix as usize];
            let (start, len) = (s.edge_start as usize, s.edge_len as usize);
            self.scratch
                .stack
                .extend(self.dag.edges[start..start + len].iter().rev().copied());
            return Some(Node { dag: self.dag, ix });
        }
        None
    }
}

pub struct SideTable<V> {
    vals: Vec<V>,
    owner: DagIdentity,
}

impl<T> Dag<T> {
    /// Allocate reusable traversal state for `descendants_in`.
    ///
    /// Bound to this DAG's identity, not its address, so the DAG may be
    /// moved afterwards — boxed, or returned in a tuple beside the scratch
    /// itself — without invalidating it.
    #[must_use]
    pub fn scratch(&self) -> Scratch {
        Scratch {
            seen: vec![false; self.nodes.len()],
            stack: Vec::new(),
            owner: self.identity,
        }
    }

    /// Dense per-node storage for an analysis. Bound to this DAG's identity
    /// on the same terms as [`Dag::scratch`].
    pub fn side_table<V: Clone>(&self, init: V) -> SideTable<V> {
        SideTable {
            vals: vec![init; self.nodes.len()],
            owner: self.identity,
        }
    }
}

impl<V> SideTable<V> {
    /// Keep old entries and initialize just the nodes appended since the
    /// previous walk. Cloning or clearing a DAG starts a different table.
    pub(crate) fn extend_to<T>(&mut self, dag: &Dag<T>, init: V)
    where
        V: Clone,
    {
        assert_eq!(
            self.owner, dag.identity,
            "side table extended from a different DAG"
        );
        assert!(
            self.vals.len() <= dag.len(),
            "DAG shrank without a new identity"
        );
        self.vals.resize(dag.len(), init);
    }

    fn slot<T>(&self, n: Node<'_, T>) -> usize {
        assert_eq!(
            n.dag.identity, self.owner,
            "side table used with a node from another DAG"
        );
        n.index() as usize
    }

    #[must_use]
    pub fn get<T>(&self, n: Node<'_, T>) -> &V {
        &self.vals[self.slot(n)]
    }

    pub fn set<T>(&mut self, n: Node<'_, T>, v: V) {
        let i = self.slot(n);
        self.vals[i] = v;
    }
}

impl<'a, T, V> core::ops::Index<Node<'a, T>> for SideTable<V> {
    type Output = V;
    fn index(&self, n: Node<'a, T>) -> &V {
        &self.vals[self.slot(n)]
    }
}

impl<'a, T, V> core::ops::IndexMut<Node<'a, T>> for SideTable<V> {
    fn index_mut(&mut self, n: Node<'a, T>) -> &mut V {
        let i = self.slot(n);
        &mut self.vals[i]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::vec::Vec as StdVec;

    #[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
    enum Op {
        Var(&'static str),
        Add,
        Mul,
    }

    impl crate::ir::dag::Intern for Op {
        type Identity = Self;

        fn identity(&self) -> Self {
            self.clone()
        }
    }

    fn depth<T>(n: Node<'_, T>) -> usize {
        1 + n.children().map(depth).max().unwrap_or(0)
    }

    fn build() -> Rooted<Op> {
        let mut b = Builder::new();
        let x = b.intern(Op::Var("x"), &[]);
        let y = b.intern(Op::Var("y"), &[]);
        let add = b.intern(Op::Add, &[x, y]);
        let root = b.intern(Op::Mul, &[add, x]);
        b.finish(&[root])
    }

    #[test]
    fn consumption_never_names_an_id() {
        let g = build();
        let r = g.entry();
        assert_eq!(depth(r), 3);
        assert_eq!(g.len(), 4);
        assert_eq!(r.descendants().count(), 4); // x shared, visited once
    }

    #[test]
    fn interning_is_structural_equality() {
        let mut b = Builder::new();
        let x = b.intern(Op::Var("x"), &[]);
        let y = b.intern(Op::Var("y"), &[]);
        assert_eq!(b.intern(Op::Add, &[x, y]), b.intern(Op::Add, &[x, y]));
        assert_ne!(b.intern(Op::Add, &[x, y]), b.intern(Op::Add, &[y, x]));
        assert_eq!(b.finish(&[]).len(), 4);
    }

    #[test]
    fn side_table_does_the_indexing() {
        let g = build();
        // Bottom-up: iter() is children-before-parents, so one pass suffices.
        let mut size = g.side_table(0usize);
        for n in g.iter() {
            size[n] = 1 + n.children().map(|c| size[c]).sum::<usize>();
        }
        assert_eq!(size[g.entry()], 5); // counts the shared x twice, by path
    }

    #[test]
    fn descendants_in_matches_and_reuses() {
        let g = build();
        let mut sc = g.scratch();
        assert_eq!(sc.capacity(), g.len());

        let owned: StdVec<_> = g.entry().descendants().map(|n| n.get().clone()).collect();
        for _ in 0..3 {
            let borrowed: StdVec<_> = g
                .entry()
                .descendants_in(&mut sc)
                .map(|n| n.get().clone())
                .collect();
            assert_eq!(borrowed, owned);
        }

        // Abandoning a walk part-way must not poison the next one.
        let _ = g.entry().descendants_in(&mut sc).next();
        let after: StdVec<_> = g
            .entry()
            .descendants_in(&mut sc)
            .map(|n| n.get().clone())
            .collect();
        assert_eq!(after, owned);
    }

    // `repeated_walks_do_not_allocate` (proving `descendants_in` amortizes to
    // zero allocations) lives in `tests/dag_scratch_allocation.rs`, not here:
    // it needs a process-wide `#[global_allocator]` to count, and `cargo
    // test` runs this module's tests concurrently with every other test in
    // the same `--lib` binary — unrelated tests allocating on other threads
    // pollute a shared counter. A separate integration-test binary is its
    // own process, so nothing else is allocating into the same count.

    #[test]
    #[should_panic(expected = "another DAG")]
    fn scratch_is_arena_checked() {
        let g = build();
        let h = build();
        let mut sc = g.scratch();
        let _ = h.entry().descendants_in(&mut sc).count();
    }

    #[test]
    #[should_panic(expected = "another DAG")]
    fn side_table_is_arena_checked() {
        let g = build();
        let h = build();
        let t = g.side_table(0usize);
        let _ = t[h.entry()];
    }

    #[test]
    fn moving_the_dag_does_not_invalidate_its_scratch_or_side_table() {
        // The reason both are keyed on a minted identity rather than on
        // `&self`'s address: a DAG can be moved after handing one out, and
        // it is still the same DAG. Under an address comparison this
        // panicked with "from another DAG".
        let g = build();
        let mut sc = g.scratch();
        let mut sizes = g.side_table(0usize);

        let g = alloc::boxed::Box::new(g); // moves the Dag; its address changes

        assert_eq!(g.entry().descendants_in(&mut sc).count(), 4);
        for n in g.iter() {
            sizes[n] = 1 + n.children().map(|c| sizes[c]).sum::<usize>();
        }
        assert_eq!(sizes[g.entry()], 5);
    }

    #[test]
    fn a_clone_is_a_different_dag() {
        // Structurally identical, so accepting the original's scratch would
        // be harmless *today* — which is why it is refused: that harmlessness
        // is a property of the current code, not of the type.
        let g = build();
        let mut sc = g.scratch();
        let twin = g.clone();
        assert_eq!(g.entry().descendants_in(&mut sc).count(), 4);
        assert_eq!(twin.len(), g.len());

        let mut twin_sc = twin.scratch();
        assert_eq!(twin.entry().descendants_in(&mut twin_sc).count(), 4);
    }

    #[test]
    #[should_panic(expected = "another DAG")]
    fn a_clone_does_not_inherit_the_originals_scratch() {
        let g = build();
        let mut sc = g.scratch();
        let twin = g.clone();
        let _ = twin.entry().descendants_in(&mut sc).count();
    }

    /// A node with `arity` distinct leaf children, and those children.
    fn fan(arity: usize) -> Rooted<Op> {
        const NAMES: [&str; 7] = ["a", "b", "c", "d", "e", "f", "g"];
        let mut b = Builder::new();
        let leaves: StdVec<Id> = NAMES[..arity]
            .iter()
            .map(|name| b.intern(Op::Var(name), &[]))
            .collect();
        let root = b.intern(Op::Add, &leaves);
        b.finish(&[root])
    }

    #[test]
    fn kids_equals_children_collected() {
        for arity in [0, 1, 2, 3, 4, 7] {
            let g = fan(arity);
            let n = g.entry();
            let collected: StdVec<_> = n.children().collect();
            assert_eq!(&*n.kids(), collected.as_slice(), "arity {arity}");
            assert_eq!(n.kids().len(), arity);
        }
    }

    #[test]
    fn kids_binds_by_slice_pattern() {
        let g = build();
        let n = g.entry();
        let (Op::Mul, &[add, x]) = (n.get().clone(), &*n.kids()) else {
            panic!("a binary Mul, got {n:?}");
        };
        assert_eq!(*add.get(), Op::Add);
        assert_eq!(*x.get(), Op::Var("x"));
    }

    #[test]
    fn topological_by_construction() {
        let g = build();
        let mut done = g.side_table(false);
        for n in g.iter() {
            assert!(n.children().all(|c| done[c]));
            done[n] = true;
        }
    }
}
