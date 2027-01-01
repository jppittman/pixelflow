//! What it means for two kernels to be *the same kernel*.
//!
//! [`Term::canonical`] walks the subgraph reachable from a root in post-order from
//! that root, hash-consing structurally equal subterms, and encodes each node
//! by its tag, its payload and its children's canonical ids — buffer and
//! uniform leaves by dense slot rather than by minted identity, so two
//! compositions of one shape canonicalize alike. Neither construction garbage
//! (the unreachable nodes an append-only arena accumulates) nor the order a
//! builder pushed the reachable ones in enters the walk, so build history does
//! not perturb the result.
//!
//! That walk IS what says two kernels are the same kernel. It lived in
//! `pixelflow-codegen`'s `jit_cache` as the compile cache's key; it depends on
//! nothing but [`crate::ir::ExprArena`], and a kernel's identity is not codegen's private
//! business — a reference names a kernel by exactly this
//! (docs/language/2026-09-09-composition-is-linking.md §2), so it belongs at the
//! bottom of the dependency graph where every crate can see it.
//!
//! The identity is the whole [`crate::ir::key::Canonical`], not its `key` field. The bytes
//! answer *what code to emit*, which is deliberately blind to which memory a
//! slot binds; the two tables beside them answer *which memory*, and a
//! reference has to carry both. The compile cache keys on the bytes alone
//! because it wants exactly that blindness — one region, many links — and
//! that difference is the one thing easy to get wrong here.
//!
//! [`KernelKey`] is the fixed-size digest of the whole form, which is what
//! lets an identity be a leaf in an arena. It is **not** a substitute for it:
//! a digest can collide, so anything keyed on one keeps the full form and
//! compares it (see [`crate::ir::KernelStore`]).

use alloc::vec;
use alloc::vec::Vec;

use crate::ir::KernelRef;
use crate::ir::arena::{BufferDecl, UniformDecl};
use crate::ir::dag::Node;
use crate::ir::expr::{Declarations, ExprData};
use crate::ir::lit::Lit;
use crate::ir::term::Term;

/// The identity of a kernel: a 64-bit digest of its whole [`Canonical`] form
/// — the shape bytes **and** the link.
///
/// Both halves, because the shape bytes alone are deliberately blind to
/// *which* memory a slot binds: they number buffers and uniforms by dense
/// slot rather than by minted identity, which is exactly what lets a thousand
/// circles reading a thousand different atlases share one compiled region.
/// The compile cache can live with that because it hands the link back beside
/// the code; a reference store cannot, because `resolve` must return the very
/// kernel that was interned. Two samplers over two different 4×3 tables have
/// identical shape bytes and are not the same kernel.
///
/// **Why 64 bits and not 128.** Collision resistance past 64 bits is not
/// needed: the store keyed on this compares the *full* canonical bytes on
/// every lookup and panics on a mismatch, so a collision is a loud
/// programming-error-class event, never a kernel silently resolving to the
/// wrong body. (This was once argued from a node view's width as well, a
/// 16-byte static assertion that was a tripwire and not a requirement; the
/// choice stands on the collision argument alone.)
///
/// The digest is computed here rather than through `core::hash` so that it is
/// a fixed function of the bytes: `DefaultHasher`'s algorithm is explicitly
/// not stable across Rust releases, and an identity that changes when the
/// toolchain does is not an identity.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
pub struct KernelKey(u64);

/// FNV-1a's 64-bit offset basis.
const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
/// FNV-1a's 64-bit prime.
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
/// SplitMix64's finalizer constants: FNV-1a alone avalanches poorly in its
/// low bits, and the store indexes a hash map by this value.
const MIX_ODD_A: u64 = 0xbf58_476d_1ce4_e5b9;
const MIX_ODD_B: u64 = 0x94d0_49bb_1331_11eb;
const MIX_SHIFT_A: u32 = 30;
const MIX_SHIFT_B: u32 = 27;
const MIX_SHIFT_C: u32 = 31;

/// FNV-1a over bytes, continuing from `state`.
const fn fnv1a64_from(mut state: u64, bytes: &[u8]) -> u64 {
    // `while`, not an iterator: iterators are not callable in a `const fn`.
    let mut i = 0;
    while i < bytes.len() {
        state = (state ^ bytes[i] as u64).wrapping_mul(FNV_PRIME);
        i += 1;
    }
    state
}

/// FNV-1a over bytes: the workspace's one definition. A *stable* digest,
/// unlike `DefaultHasher`, whose output is explicitly not guaranteed across
/// releases, so an identity built from it (a `RuleId`, a schema, a probe's
/// code digest) is reproducible by a different build. A `const fn` so a
/// schema identity can be derived at compile time.
#[must_use]
pub const fn fnv1a64(bytes: &[u8]) -> u64 {
    fnv1a64_from(FNV_OFFSET_BASIS, bytes)
}

/// FNV-1a as a [`core::hash::Hasher`], so the link tables can be folded into
/// the digest through their derived [`Hash`](core::hash::Hash) — the
/// identities they carry have no byte accessor, and adding one to widen a
/// private field is a worse trade than using the trait that already exists.
struct Fnv1a(u64);

impl core::hash::Hasher for Fnv1a {
    fn write(&mut self, bytes: &[u8]) {
        self.0 = fnv1a64_from(self.0, bytes);
    }

    fn finish(&self) -> u64 {
        // FNV-1a avalanches poorly in its low bits and the store indexes a
        // hash map by this, so finish with SplitMix64's mixer.
        let mut h = self.0;
        h ^= h >> MIX_SHIFT_A;
        h = h.wrapping_mul(MIX_ODD_A);
        h ^= h >> MIX_SHIFT_B;
        h = h.wrapping_mul(MIX_ODD_B);
        h ^= h >> MIX_SHIFT_C;
        h
    }
}

impl KernelKey {
    /// The key of an already-computed canonical form.
    #[must_use]
    pub fn of_canonical(form: &Canonical) -> Self {
        use core::hash::{Hash, Hasher};
        let mut h = Fnv1a(FNV_OFFSET_BASIS);
        h.write(&form.key);
        form.buffers.hash(&mut h);
        form.uniforms.hash(&mut h);
        Self(h.finish())
    }

    /// This key's bits, for a store that must index by them.
    #[must_use]
    pub fn bits(self) -> u64 {
        self.0
    }

    /// A key with these exact bits — the collision test's only way to force
    /// two different canonical forms onto one key. The store's tests use it,
    /// and the store is `std`.
    #[cfg(test)]
    pub(crate) const fn from_bits(bits: u64) -> Self {
        Self(bits)
    }
}

/// The canonical form of a reachable subgraph: its shape bytes, and the
/// buffer and uniform declarations in the dense order those bytes number them
/// by.
///
/// The two tables come out of the same walk that produces the bytes because
/// they must agree with it: the code is compiled against the dense slots, and
/// the tables say which identity each slot binds. All three together are a
/// kernel's identity — [`KernelKey`] digests all three, and
/// `pixelflow-codegen`'s compile cache keys on `key` alone precisely because
/// it wants the *opposite* of an identity there (one compiled region per
/// shape, many links).
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Canonical {
    /// The canonical serialization of the graph's shape.
    pub key: Vec<u8>,
    /// The buffer each dense slot binds, in slot order.
    pub buffers: Vec<BufferDecl>,
    /// The uniform each dense offset holds, in offset order.
    pub uniforms: Vec<UniformDecl>,
}

impl Canonical {
    pub(crate) fn heap_bytes(&self) -> usize {
        self.key.capacity()
            + self.buffers.capacity() * core::mem::size_of::<BufferDecl>()
            + self.uniforms.capacity() * core::mem::size_of::<UniformDecl>()
    }
}

impl Term<'_> {
    /// Canonical serialization of the subgraph this term reaches: a
    /// post-order walk from the root, children first to last, in which
    /// structurally equal subterms are hash-consed — a node's canonical id is a
    /// function of its tag, its payload bits and its children's canonical ids,
    /// and of nothing else. Buffer and uniform leaves are numbered by dense slot
    /// by first occurrence in that same walk — never by identity, which is what
    /// lets two compositions of one shape share code.
    ///
    /// The arena's own ids do not enter the result. An id is where a builder
    /// happened to push a node, and two constructions of one kernel push in two
    /// orders: `X + Y` with its leaves pushed either way round, or a
    /// [`Kernel::sum`](crate::ir::Kernel::sum) whose head is copied and whose tail is
    /// spliced, so that every leaf the pieces share is interned at the head's
    /// position and sorts to the front of every later piece's ascending-id walk
    /// but not the head's own — which is how N summed pieces keyed as `N−1` of one
    /// form and `1` of another. Walking from the root instead makes the bytes a
    /// function of the term the root *denotes* — its tree unfolding — and a
    /// duplicated subterm and a shared one unfold alike.
    ///
    /// **Why no two programs share a key.** Each emitted node names its children
    /// by canonical ids smaller than its own, every tag has a fixed encoding
    /// length given its payload (an n-ary node carries its count, a fold's header
    /// says how many children follow it,
    /// [`FoldHeader::arity`](crate::ir::fold::FoldHeader::arity)), and the root is the
    /// last node emitted: it cannot equal an earlier one, because that one would
    /// be its own descendant. So the bytes parse back into exactly one tree over
    /// (tag, payload, dense slot), and two programs with different unfoldings have
    /// different bytes. What is deliberately *not* in the bytes — which memory a
    /// slot binds — is the two tables beside them.
    ///
    /// Byte-identical whichever phase the term is read from (P5).
    #[must_use]
    pub fn canonical(self) -> Canonical {
        let mut walk = Walk::new(self);
        walk.post_order(self.node(), None);
        walk.finish()
    }

    /// Canonicalize this term with a caller-provided key projection for `Ref`
    /// and `Apply` nodes, letting external callers (such as a wire serializer)
    /// substitute portable identities for process-local [`KernelKey`]s.
    #[must_use]
    pub fn canonical_with_ref_ids(self, mut ref_id: impl FnMut(&KernelRef) -> u64) -> Canonical {
        let mut walk = Walk::new(self);
        walk.post_order(self.node(), Some(&mut ref_id));
        walk.finish()
    }

    /// The identity of the kernel this term is: [`KernelKey::of_canonical`]
    /// of its [`canonical`](Self::canonical) form.
    #[must_use]
    pub fn key(self) -> KernelKey {
        KernelKey::of_canonical(&self.canonical())
    }

    /// Application layout for the JIT cache. Pair with the expanded canonical
    /// key, which records aliasing across caller and child slots. A fresh
    /// table of the same shape must not turn every application into a cache
    /// miss.
    #[must_use]
    pub(crate) fn composition_key(self) -> Vec<u8> {
        fn encode(referent: &KernelRef, out: &mut Vec<u8>) {
            if let Some(symbol) = referent.import() {
                out.extend_from_slice(&u64::MAX.to_le_bytes());
                out.extend_from_slice(&symbol.to_le_bytes());
                return;
            }
            let bytes = referent.kernel().term().composition_key();
            out.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
            out.extend_from_slice(&bytes);
        }
        let mut walk = Walk::new(self);
        walk.encode_application = encode;
        walk.post_order(self.node(), None);
        walk.finish().key
    }
}

/// The canonical id of an arena node the walk has not emitted yet.
// A canonical id is bounded by the arena's node count, so its width is
// `ExprId`'s; widening `ExprId` widens these and the key's child references.
const UNVISITED: u32 = u32::MAX;

/// What [`Term::canonical`]'s post-order walk carries: the bytes so far, the
/// hash-cons table over them, and the two link tables the bytes number by.
///
/// The table is the classic one: open addressing over canonical ids, probed
/// by the digest of a node's encoding, never more than half full because it
/// is sized to the arena up front. It holds no copy of any encoding — a
/// node's bytes live once, in `key`, and a probe compares against them there
/// — so emitting a node allocates nothing. A general-purpose map keyed on an
/// owned copy of the bytes measured 7× the cost of the whole walk on a glyph
/// kernel, in the copy, the second hash of it, the growth rehashes and the
/// free; keyed on the digest alone with a chain beside it, still 4×.
struct Walk<'a> {
    encode_application: fn(&KernelRef, &mut Vec<u8>),
    term: Term<'a>,
    /// Node position → canonical id, [`UNVISITED`] until the node is emitted.
    canon: Vec<u32>,
    /// The canonical id whose encoding digests to this slot, or
    /// [`UNVISITED`]; a power of two long, at most half full.
    table: Vec<u32>,
    /// Canonical id → where its encoding starts in `key`; it ends where the
    /// next one starts, or where the key does.
    starts: Vec<usize>,
    key: Vec<u8>,
    /// One node's encoding, reused across nodes.
    scratch: Vec<u8>,
    buffers: Vec<BufferDecl>,
    uniforms: Declarations<UniformDecl>,
}

/// The table holds twice the arena's nodes, so a probe sequence is short
/// however the digests fall — every canonical id is one arena node, so it can
/// never fill past half.
const TABLE_SLOTS_PER_NODE: usize = 2;

/// One step of the iterative post-order: reach a node, or emit one whose
/// children have all been emitted.
enum Step<'a> {
    Descend(Node<'a, ExprData>),
    Emit(Node<'a, ExprData>),
}

/// What a probe for one encoding finds: the canonical id already emitted
/// under it, or the empty slot it would take.
enum Probe {
    Emitted(u32),
    Empty(usize),
}

impl<'a> Walk<'a> {
    fn new(term: Term<'a>) -> Self {
        let len = term.node().dag().len();
        Self {
            term,
            encode_application: |referent, out| {
                out.extend_from_slice(&referent.key().bits().to_le_bytes())
            },
            canon: vec![UNVISITED; len],
            table: vec![UNVISITED; (len * TABLE_SLOTS_PER_NODE).next_power_of_two()],
            starts: Vec::with_capacity(len),
            key: Vec::with_capacity(len * 8),
            scratch: Vec::new(),
            buffers: Vec::new(),
            uniforms: Declarations::new(),
        }
    }

    fn post_order(
        &mut self,
        root: Node<'a, ExprData>,
        mut ref_id: Option<&mut dyn FnMut(&KernelRef) -> u64>,
    ) {
        let mut work = vec![Step::Descend(root)];
        while let Some(step) = work.pop() {
            match step {
                Step::Descend(node) => {
                    if self.canon[node.index() as usize] != UNVISITED {
                        continue;
                    }
                    work.push(Step::Emit(node));
                    // Reversed, so the stack pops the first child first.
                    work.extend(node.children().rev().map(Step::Descend));
                }
                Step::Emit(node) => self.emit(node, &mut ref_id),
            }
        }
    }

    /// Emit `node`, whose children are all emitted: encode it, and give it the
    /// canonical id of an earlier node with the same encoding if there is
    /// one, or the next id and a place in the key if there is not.
    fn emit(
        &mut self,
        node: Node<'a, ExprData>,
        ref_id: &mut Option<&mut dyn FnMut(&KernelRef) -> u64>,
    ) {
        // The DAG has no cycles, so nothing above an `Emit` on the stack can
        // be a second `Descend` of the same node.
        debug_assert_eq!(
            self.canon[node.index() as usize],
            UNVISITED,
            "a node is emitted once"
        );
        self.encode(node, ref_id);
        let canonical_id = match self.probe() {
            Probe::Emitted(seen) => seen,
            Probe::Empty(slot) => self.intern(slot),
        };
        self.canon[node.index() as usize] = canonical_id;
    }

    /// Linear probing from `scratch`'s digest: the canonical id already
    /// emitted with exactly these bytes, or the empty slot the probe stopped
    /// at. It stops, because the table is at most half full.
    fn probe(&self) -> Probe {
        let digest = {
            use core::hash::Hasher;
            let mut h = Fnv1a(FNV_OFFSET_BASIS);
            h.write(&self.scratch);
            h.finish()
        };
        let mask = self.table.len() - 1;
        let mut slot = digest as usize & mask;
        loop {
            match self.table[slot] {
                UNVISITED => return Probe::Empty(slot),
                seen if self.encoding(seen) == self.scratch.as_slice() => {
                    return Probe::Emitted(seen);
                }
                _ => slot = (slot + 1) & mask,
            }
        }
    }

    /// The bytes canonical id `c` was emitted as.
    fn encoding(&self, c: u32) -> &[u8] {
        let c = c as usize;
        let start = self.starts[c];
        let end = self.starts.get(c + 1).copied().unwrap_or(self.key.len());
        &self.key[start..end]
    }

    /// Give `scratch`'s encoding the next canonical id, its place in the
    /// key, and the table `slot` its probe ended at.
    fn intern(&mut self, slot: usize) -> u32 {
        let fresh = u32::try_from(self.starts.len())
            .expect("canonical ids are dense over the arena, which indexes by u32");
        self.starts.push(self.key.len());
        self.key.extend_from_slice(&self.scratch);
        self.table[slot] = fresh;
        fresh
    }

    /// The canonical bytes of the child `node`, which must be emitted already.
    fn push_child(&mut self, node: Node<'a, ExprData>) {
        let c = self.canon[node.index() as usize];
        debug_assert_ne!(c, UNVISITED, "child emitted before parent");
        self.scratch.extend_from_slice(&c.to_le_bytes());
    }

    /// `node`'s encoding into `scratch`: its tag, its payload, its children's
    /// canonical ids. An operation's tag is its child count's — 3, 4 and 5
    /// for one, two and three children, 6 and the count for any other — so
    /// a node is keyed by what it is, never by which builder call made it.
    fn encode(
        &mut self,
        node: Node<'a, ExprData>,
        ref_id: &mut Option<&mut dyn FnMut(&KernelRef) -> u64>,
    ) {
        self.scratch.clear();
        match node.get() {
            // A key names a closed program, and an escaped fold index is a
            // read of an index no fold inside it binds: refused here, at
            // interning, before any unit walk sees it.
            ExprData::Placeholder(identity) => panic!(
                "KernelKey: the kernel reads an index no fold inside it binds (fold index \
                 scope {identity} escaped without its binder)"
            ),
            ExprData::Var(i) => {
                self.scratch.push(0);
                self.scratch.push(*i);
            }
            ExprData::Const(Lit::Real(v)) => {
                self.scratch.push(1);
                self.scratch.extend_from_slice(&v.to_bits().to_le_bytes());
            }
            // Its own tag, not tag 1 with the mask's lane: a true mask and
            // the NaN that shares its bits are two kernels.
            ExprData::Const(Lit::Mask(b)) => {
                self.scratch.push(13);
                self.scratch.push(u8::from(*b));
            }
            // And its own again: a word is neither the real nor the mask
            // that shares its bits.
            ExprData::Const(Lit::Int(v)) => {
                self.scratch.push(15);
                self.scratch.extend_from_slice(&v.to_le_bytes());
            }
            ExprData::Param(i) => {
                self.scratch.push(2);
                self.scratch.push(*i);
            }
            ExprData::Op(op) => {
                let count = node.child_count();
                let tag = match count {
                    1 => 3,
                    2 => 4,
                    3 => 5,
                    _ => 6,
                };
                self.scratch.push(tag);
                self.scratch.extend_from_slice(&op.marshal().to_bytes());
                if tag == 6 {
                    let n = u16::try_from(count)
                        .expect("push_nary already asserted children.len() <= u16::MAX");
                    self.scratch.extend_from_slice(&n.to_le_bytes());
                }
                for child in node.children() {
                    self.push_child(child);
                }
            }
            // Slot by first occurrence, extents in the key: the code folds
            // its address arithmetic against them. Encoded at `BufferId`'s
            // own width, which `declare_buffer` already bounds the table by.
            ExprData::Buffer(b) => {
                let decl = *self.term.buffer_decl(*b);
                self.scratch.push(7);
                let slot = u16::try_from(dense_slot(&mut self.buffers, decl))
                    .expect("declare_buffer already asserted the buffer table fits u16");
                self.scratch.extend_from_slice(&slot.to_le_bytes());
                self.scratch.extend_from_slice(&decl.width.to_le_bytes());
                self.scratch.extend_from_slice(&decl.height.to_le_bytes());
            }
            // Offset by first occurrence, at `UniformId`'s full width, followed
            // by its portable `Admits` domain so caches and compiled artifacts
            // never share domain-dependent optimizations across incompatible
            // inputs. The default is the block's business, not the code's.
            ExprData::Uniform(u) => {
                let decl = *self.term.uniform_decl(*u);
                let slot = self.uniform_slot(decl);
                let tag = match decl.id.stage() {
                    crate::ir::arena::BindingStage::Schedule => 17,
                    _ => 8,
                };
                self.scratch.push(tag);
                self.scratch.extend_from_slice(&slot.to_le_bytes());
                decl.id.admits().encode_canonical(&mut self.scratch);
            }
            // A leaf with an identity of its own, like `Buffer`: the key it
            // names is exactly the referent's canonical bytes digested, so
            // encoding the key is encoding the referent.
            ExprData::Ref(referent) => {
                self.scratch.push(9);
                let id = match ref_id {
                    Some(f) => f(referent),
                    None => referent.key().bits(),
                };
                self.scratch.extend_from_slice(&id.to_le_bytes());
            }
            // The same name read at warped coordinates: the referent's key
            // and the warp's canonical ids, so the composite is keyed from
            // its parts and naming it needs no expansion. Content
            // addressing composes (docs/language/2026-09-09-composition-is-linking.md
            // §8). Tag 14: 13 is the mask literal's.
            ExprData::Apply(referent) => {
                self.scratch.push(14);
                match ref_id {
                    Some(f) => self.scratch.extend_from_slice(&f(referent).to_le_bytes()),
                    None => (self.encode_application)(referent, &mut self.scratch),
                }
                for child in node.children() {
                    self.push_child(child);
                }
            }
            // Tag 15 belongs to integer literals. Two obligations may
            // have identical arms and still expose different interfaces.
            ExprData::Precision(proof) => {
                self.scratch.push(16);
                proof.write(&mut self.scratch);
                for child in node.children() {
                    self.push_child(child);
                }
            }
            // The fold's header is metadata, so it is *in the tag bytes*
            // rather than encoded as three child nodes; a bound that is a
            // value writes its header field's marker and its child's key after
            // the body's (the node's edges are the body, then each value
            // bound, `lo`'s before `hi`'s). Two folds over the same body under
            // different algebras, binders or ranges are different kernels, and
            // this is where that is said. A known bound is header data at its
            // `to_bits` field, so a fold over literals keys as it always has.
            // A uniform bound contributes its dense slot, not its default, so
            // every count is one key (L9).
            ExprData::Fold(header) => {
                self.scratch.push(10);
                self.scratch
                    .extend_from_slice(&header.to_bits().to_le_bytes());
                for child in node.children() {
                    self.push_child(child);
                }
            } // Tag 11 was `Guard`'s and tag 12 `Write`'s, both retired; tags
              // are literal bytes in every canonical key, so neither is reused.
        }
    }

    /// The dense slot of `decl`'s instance, appending it on first sight. An
    /// instance is one slot: a second declaration of its identity with another
    /// default is the corrupt graph [`Environment::slot_for_uniform`] refuses,
    /// and is refused here the same way rather than silently numbered as a
    /// second argument.
    ///
    /// [`Environment::slot_for_uniform`]: crate::ir::expr::Environment::slot_for_uniform
    fn uniform_slot(&mut self, decl: UniformDecl) -> u64 {
        self.uniforms.slot_for(
            decl,
            "two declarations share a UniformIdentity but disagree on default",
        )
    }

    fn finish(self) -> Canonical {
        Canonical {
            key: self.key,
            buffers: self.buffers,
            uniforms: self.uniforms.into_vec(),
        }
    }
}

/// The dense slot of `decl` in `table`, appending it on first sight. A
/// control-plane index, so 64 bits; a caller whose id type is narrower
/// narrows it, and says why. A search, so its cost is the table's length:
/// fine for a buffer table, which [`ExprArena::declare_buffer`](crate::ir::ExprArena::declare_buffer) bounds by
/// `BufferId`; a uniform table is unbounded and is indexed instead
/// ([`Walk::uniform_slot`]).
fn dense_slot<T: PartialEq + Copy>(table: &mut Vec<T>, decl: T) -> u64 {
    let slot = table.iter().position(|d| *d == decl).unwrap_or_else(|| {
        table.push(decl);
        table.len() - 1
    });
    slot as u64
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::arena::{ExprArena, ExprId};
    use crate::ir::expr::ExprData;
    use crate::ir::kind::OpKind;

    /// Pins `canonical`'s bytes for a root that reaches an `Nary` node — the
    /// one shape whose encoding could drift when its children stop coming
    /// from a raw slab offset (Stage A,
    /// docs/archive/plans/2026-09-09-exprarena-on-dag.md) and its node stops naming
    /// one at all (Stage B). Written out in the walk's own order — post-order
    /// from the root, children first to last — so the arena's push order
    /// (`v0` first) is visibly *not* what the bytes follow: `v1` is the
    /// root's first child, so it is emitted first, and `v0` is reached
    /// through `inner` before the root's own third child names it again.
    ///
    /// The tag is the child count's (docs/compiler/2026-12-14-one-term-two-phases.md,
    /// P1): `inner`'s four children are tag 6 with its count, and the
    /// root's three are tag 5, though both were pushed by `push_nary`.
    #[test]
    fn nary_canonical_bytes_are_pinned() {
        let mut arena = ExprArena::new();
        let v0 = arena.push_var(0);
        let v1 = arena.push_var(1);
        let c = arena.push_const(2.0);
        let inner = arena.push_nary(OpKind::Tuple, &[v0, c, v1, c]);
        let root = arena.push_nary(OpKind::Tuple, &[v1, inner, v0]);

        #[rustfmt::skip]
        let expected: &[u8] = &[
            // v1 = Var(1): the root's first child -> canonical 0
            0, 1,
            // v0 = Var(0): inner's first child -> canonical 1
            0, 0,
            // c = Const(2.0) -> canonical 2
            1, 0, 0, 0, 0x40,
            // inner = Nary(Tuple, [v0, c, v1, c]) -> [1, 2, 0, 2], canonical 3
            6, 37, 4, 0, 1, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0,
            // root = Tuple over [v1, inner, v0], three children: tag 5 ->
            // [0, 3, 1], canonical 4
            5, 37, 0, 0, 0, 0, 3, 0, 0, 0, 1, 0, 0, 0,
        ];
        assert_eq!(arena.term(root).canonical().key, expected);
    }

    /// A word, a real and a mask that share their 32 bits are three programs:
    /// the ops above them read them as different things.
    #[test]
    fn literals_that_share_their_bits_are_different_keys() {
        let key = |lit: Lit| {
            let mut a = ExprArena::new();
            let root = a.push_lit(lit);
            a.term(root).canonical().key
        };
        for (word, other) in [
            (Lit::Int(0x3f80_0000), Lit::Real(1.0)),
            (Lit::Int(0), Lit::Real(0.0)),
            (Lit::Int(0), Lit::Mask(false)),
            (Lit::Int(-1), Lit::Mask(true)),
        ] {
            assert_eq!(word.bits(), other.bits());
            assert_ne!(key(word), key(other), "{word:?} and {other:?}");
        }
        assert_ne!(key(Lit::Int(1)), key(Lit::Int(2)));
    }

    /// `X + Y` with its two leaves pushed in either order is one program, and
    /// the key says so — the arena's ids are where a builder happened to put
    /// the nodes, not part of what the root denotes.
    #[test]
    fn x_plus_y_pushed_in_either_order_is_one_key() {
        let mut x_first = ExprArena::new();
        let x = x_first.push_var(0);
        let y = x_first.push_var(1);
        let root_x_first = x_first.push_binary(OpKind::Add, x, y);

        let mut y_first = ExprArena::new();
        let y = y_first.push_var(1);
        let x = y_first.push_var(0);
        let root_y_first = y_first.push_binary(OpKind::Add, x, y);

        let operands = |a: &ExprArena, root: ExprId| -> Vec<ExprId> {
            a.at(root).children().map(|c| a.id_of(c)).collect()
        };
        assert_ne!(
            operands(&x_first, root_x_first),
            operands(&y_first, root_y_first),
            "the two roots really name their children by different ids"
        );
        assert_eq!(
            x_first.term(root_x_first).canonical(),
            y_first.term(root_y_first).canonical()
        );
        assert_eq!(
            x_first.term(root_x_first).key(),
            y_first.term(root_y_first).key()
        );
    }

    /// A duplicated subterm and a shared one unfold to the same tree, so they
    /// are one key. Construction interns by slot, and declaring one uniform
    /// instance twice is one slot, so a subterm written twice is the shared
    /// one by construction: there is no second leaf for the key to see
    /// through.
    #[test]
    fn a_duplicated_subterm_and_a_shared_one_are_one_key() {
        let decl = crate::ir::Uniform::new(0.25).decl();

        let mut shared = ExprArena::new();
        let u = shared.declare_uniform(decl);
        let x = shared.push_var(0);
        let leaf = shared.push_uniform(u);
        let xu = shared.push_binary(OpKind::Mul, x, leaf);
        let root_shared = shared.push_binary(OpKind::Add, xu, xu);

        let mut duplicated = ExprArena::new();
        let u1 = duplicated.declare_uniform(decl);
        let u2 = duplicated.declare_uniform(decl);
        let x = duplicated.push_var(0);
        let leaf1 = duplicated.push_uniform(u1);
        let leaf2 = duplicated.push_uniform(u2);
        let xu1 = duplicated.push_binary(OpKind::Mul, x, leaf1);
        let xu2 = duplicated.push_binary(OpKind::Mul, x, leaf2);
        let root_duplicated = duplicated.push_binary(OpKind::Add, xu1, xu2);

        assert_eq!(
            duplicated.len(),
            shared.len(),
            "declaring the instance twice is one slot, so the duplicate interns onto the shared term"
        );
        assert_eq!(
            duplicated.term(root_duplicated).canonical(),
            shared.term(root_shared).canonical()
        );
        assert_eq!(
            duplicated.term(root_duplicated).key(),
            shared.term(root_shared).key()
        );
    }

    /// A piece in its uniform form, `σ·Σ_j Σ_i [X + i < e + j]` over its own
    /// two instances: two nested folds whose bodies read leaves every piece
    /// shares (the literals, the axis).
    fn piece() -> crate::ir::Kernel {
        use crate::ir::{Kernel, Uniform};
        let (zero, one) = (Kernel::constant(0.0), Kernel::constant(1.0));
        let edge = Uniform::new(0.5).kernel();
        let sigma = Uniform::new(1.0).kernel();
        let folds = Kernel::sum_over(2, |j| {
            Kernel::sum_over(3, |i| {
                Kernel::x().add(i).lt(&edge.add(j)).select(&one, &zero)
            })
        });
        sigma.mul(&folds)
    }

    /// Every fold of `k`'s graph, as the term it roots.
    fn folds(k: &crate::ir::Kernel) -> Vec<Term<'_>> {
        k.dag()
            .iter()
            .filter(|n| matches!(**n, ExprData::Fold(_)))
            .map(|n| Term::new(n, k.env()))
            .collect()
    }

    /// N pieces summed by `Kernel::sum`: every instance's folds have the one
    /// canonical form the piece has on its own. This is the measured
    /// failure: `sum` copies its head and splices its tail, so every leaf the
    /// pieces share is interned at the head's position, which sorted it to
    /// the front of each spliced piece's ascending-id walk and not the
    /// head's — N summed pieces keyed as `N−1` of one form and `1` of another.
    #[test]
    fn every_instance_of_a_summed_piece_has_one_fold_key() {
        const PIECES: usize = 3;
        let pieces: Vec<crate::ir::Kernel> = (0..PIECES).map(|_| piece()).collect();
        let alone = &pieces[0];
        let alone_folds: Vec<Vec<u8>> = folds(alone)
            .into_iter()
            .map(|fold| fold.canonical().key)
            .collect();
        assert_eq!(alone_folds.len(), 2, "the piece is two nested folds");
        assert_ne!(alone_folds[0], alone_folds[1], "the inner and the outer");

        let sum = crate::ir::Kernel::sum(&pieces);
        assert!(
            sum.term().node_count() < PIECES * alone.term().node_count(),
            "the sum really shares leaves between its pieces"
        );
        let summed_folds: Vec<Vec<u8>> = folds(&sum)
            .into_iter()
            .map(|fold| fold.canonical().key)
            .collect();
        assert_eq!(summed_folds.len(), PIECES * alone_folds.len());
        for fold in &alone_folds {
            assert_eq!(
                summed_folds.iter().filter(|k| *k == fold).count(),
                PIECES,
                "every instance's fold keys as the piece's own does"
            );
        }
    }

    /// Two genuinely different programs never share a key: operand order,
    /// how many arguments are read, a fold's range and a fold's binder each
    /// tell two programs apart on their own.
    #[test]
    fn two_different_programs_are_two_keys() {
        use crate::ir::fold::{Binder, Bound, Monoid};

        let x_minus_y = {
            let mut a = ExprArena::new();
            let (x, y) = (a.push_var(0), a.push_var(1));
            let r = a.push_binary(OpKind::Sub, x, y);
            a.term(r).key()
        };
        let y_minus_x = {
            let mut a = ExprArena::new();
            let (x, y) = (a.push_var(0), a.push_var(1));
            let r = a.push_binary(OpKind::Sub, y, x);
            a.term(r).key()
        };
        assert_ne!(x_minus_y, y_minus_x, "X − Y is not Y − X");

        let one_argument_read_twice = {
            let mut a = ExprArena::new();
            let u = a.declare_uniform(crate::ir::Uniform::new(0.0).decl());
            let leaf = a.push_uniform(u);
            let r = a.push_binary(OpKind::Add, leaf, leaf);
            a.term(r).canonical().key
        };
        let two_arguments = {
            let mut a = ExprArena::new();
            let u = a.declare_uniform(crate::ir::Uniform::new(0.0).decl());
            let v = a.declare_uniform(crate::ir::Uniform::new(0.0).decl());
            let (lu, lv) = (a.push_uniform(u), a.push_uniform(v));
            let r = a.push_binary(OpKind::Add, lu, lv);
            a.term(r).canonical().key
        };
        assert_ne!(
            one_argument_read_twice, two_arguments,
            "u + u reads one argument, u + v reads two"
        );

        let slot = |s: u8| Binder::from_slot(s).expect("a binder slot");
        let folded = |binder: Binder, hi: u64| {
            let mut a = ExprArena::new();
            let x = a.push_var(0);
            let body = a.push_binary(OpKind::Mul, x, x);
            let r =
                a.push_monoid_fold((Monoid::SUM, binder), [Bound::Lit(0), Bound::Lit(hi)], body);
            a.term(r).key()
        };
        let over_three = folded(slot(0), 3);
        let over_four = folded(slot(0), 4);
        let under_another_binder = folded(slot(1), 3);
        assert_ne!(over_three, over_four, "a fold's range is part of its key");
        assert_ne!(
            over_three, under_another_binder,
            "a fold's binder is part of its key"
        );
    }

    /// A fold's record is its tag, its header's bits and its body — the
    /// bytes a fold has always keyed as, now that its bounds are the node's:
    /// `[10] ++ to_bits().to_le_bytes()` for a fold over literals, the layout
    /// assembled by hand rather than read back from `to_bits`.
    #[test]
    fn a_folds_key_record_is_tag_ten_then_its_bits() {
        use crate::ir::fold::{Binder, Bound, Fold};

        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let init = a.push_const(0.0);
        let body = a.push_binary(OpKind::Mul, x, x);
        let slot1 = Binder::from_slot(1).expect("a binder slot");
        let slot2 = Binder::from_slot(2).expect("an acc slot");
        let r = a.push_fold(
            Fold::new(slot1, slot2),
            [Bound::Lit(3), Bound::Lit(11)],
            [init, body],
        );
        let mut record = vec![10u8];
        record.extend_from_slice(&0x0000_0000_0001_0201_0000_0003_0000_000bu128.to_le_bytes());
        let key = a.term(r).canonical().key;
        assert!(
            key.windows(record.len()).any(|window| window == record),
            "no tag-ten record in {key:?}"
        );
    }

    /// `Σ_{k ∈ [lo, hi)} k` over binder slot 1, each bound the literal it is
    /// or the uniform its declaration names.
    fn counted(
        lo: crate::ir::Bound<UniformDecl>,
        hi: crate::ir::Bound<UniformDecl>,
    ) -> (ExprArena, ExprId) {
        use crate::ir::fold::{Binder, Fold};

        let mut a = ExprArena::new();
        let slot1 = Binder::from_slot(1).expect("a binder slot");
        let slot2 = Binder::from_slot(2).expect("an acc slot");
        let init = a.push_const(0.0);
        let body = a.push_var(slot1.var());
        let mut leaf = |bound: crate::ir::Bound<UniformDecl>| {
            bound.map(|decl| {
                let slot = a.declare_uniform(decl);
                a.push_uniform(slot)
            })
        };
        let (lo, hi) = (leaf(lo), leaf(hi));
        let r = a.push_fold(Fold::new(slot1, slot2), [lo, hi], [init, body]);
        (a, r)
    }

    #[test]
    fn a_value_bounded_folds_key_record_is_tag_ten_its_bits_and_its_children() {
        use crate::ir::Bound;

        let u = crate::ir::Uniform::new(8.0);
        let (a, r) = counted(Bound::Lit(0), Bound::Value(u.decl()));
        // Canonical 0: Const(0.0) (tag 1, 0u32 LE)
        let mut want = vec![1u8];
        want.extend_from_slice(&0.0f32.to_bits().to_le_bytes());
        // Canonical 1: Var(slot 1)
        want.push(0);
        want.push(crate::ir::fold::Binder::from_slot(1).expect("slot").var());
        // Canonical 2: Uniform at dense slot 0, with `Admits::Finite` (tag 0).
        want.push(8);
        want.extend_from_slice(&0u64.to_le_bytes());
        want.push(0);
        // Canonical 3: Fold (tag 10, header bits, init=0, step=1, hi=2).
        want.push(10);
        want.extend_from_slice(&0x0000_0000_0001_0201_0000_0000_ffff_ffffu128.to_le_bytes());
        want.extend_from_slice(&0u32.to_le_bytes());
        want.extend_from_slice(&1u32.to_le_bytes());
        want.extend_from_slice(&2u32.to_le_bytes());
        assert_eq!(a.term(r).canonical().key, want);
    }

    /// A count is not part of the program: two uniform instances bounding one
    /// fold are one canonical shape however their defaults differ, which is
    /// what the JIT cache keys on. Their [`KernelKey`]s differ, as every two
    /// uniform instances' do, because the instance is part of a kernel's
    /// identity and the shape is not.
    #[test]
    fn every_count_is_one_key() {
        use crate::ir::Bound;

        let (a, ra) = counted(
            Bound::Lit(0),
            Bound::Value(crate::ir::Uniform::new(0.0).decl()),
        );
        let (b, rb) = counted(
            Bound::Lit(0),
            Bound::Value(crate::ir::Uniform::new(7.0).decl()),
        );
        let (shape_a, shape_b) = (a.term(ra).canonical(), b.term(rb).canonical());
        assert_eq!(shape_a.key, shape_b.key);
        assert_eq!(shape_a.uniforms.len(), 1);
        assert_ne!(shape_a.uniforms, shape_b.uniforms);
        assert_ne!(a.term(ra).key(), b.term(rb).key());
    }

    /// Which end is a value, and whether the other is the literal 0 or a value
    /// too, each tell two folds apart: the mark sits in the field it bounds.
    #[test]
    fn which_end_is_a_value_is_in_the_key() {
        use crate::ir::Bound;

        let u = crate::ir::Uniform::new(4.0).decl();
        let shape = |lo, hi| {
            let (a, r) = counted(lo, hi);
            a.term(r).canonical().key
        };
        let value_below = shape(Bound::Value(u), Bound::Lit(4));
        let value_above = shape(Bound::Lit(0), Bound::Value(u));
        let literal = shape(Bound::Lit(0), Bound::Lit(4));
        let both = shape(Bound::Value(u), Bound::Value(u));
        let keys = [&value_below, &value_above, &literal, &both];
        for (i, one) in keys.iter().enumerate() {
            for other in &keys[i + 1..] {
                assert_ne!(one, other);
            }
        }
    }

    /// `√(x² + y²)`.
    fn circle() -> (ExprArena, ExprId) {
        circle_in(ExprArena::new())
    }

    /// `√(x² + y²)`, after whatever `a` already holds.
    fn circle_in(mut a: ExprArena) -> (ExprArena, ExprId) {
        let x = a.push_var(0);
        let y = a.push_var(1);
        let x2 = a.push_binary(OpKind::Mul, x, x);
        let y2 = a.push_binary(OpKind::Mul, y, y);
        let s = a.push_binary(OpKind::Add, x2, y2);
        let root = a.push_unary(OpKind::Sqrt, s);
        (a, root)
    }

    #[test]
    fn same_content_is_the_same_key() {
        let (a, ra) = circle();
        let (b, rb) = circle();
        assert_eq!(a.term(ra).key(), b.term(rb).key());
        assert_eq!(a.term(ra).canonical().key, b.term(rb).canonical().key);
    }

    #[test]
    fn different_content_is_a_different_key() {
        let (a, ra) = circle();
        let mut b = ExprArena::new();
        let x = b.push_var(0);
        let y = b.push_var(1);
        let rb = b.push_binary(OpKind::Sub, x, y);
        assert_ne!(a.term(ra).key(), b.term(rb).key());
    }

    /// Construction garbage and a different id ordering for the *same*
    /// reachable subgraph must not perturb the identity — otherwise two
    /// build histories of one kernel would be two kernels.
    #[test]
    fn the_key_ignores_node_ordering_and_garbage() {
        let (clean, rc) = circle();
        let mut garbage = ExprArena::new();
        let g = garbage.push_const(123.0);
        let _ = garbage.push_unary(OpKind::Sqrt, g);
        let (littered, rl) = circle_in(garbage);
        assert_ne!(
            clean.len(),
            littered.len(),
            "the littered arena must actually hold more nodes"
        );
        assert_ne!(rc, rl, "and its root must sit at a different id");
        assert_eq!(
            clean.term(rc).canonical().key,
            littered.term(rl).canonical().key
        );
        assert_eq!(clean.term(rc).key(), littered.term(rl).key());
    }

    /// The shape bytes are *deliberately* blind to which memory a slot binds
    /// — that is what lets one compiled region serve a thousand atlases — so
    /// the key must not be. Two samplers over two different tables of equal
    /// extents are two kernels, and a store that conflated them would resolve
    /// a reference to the wrong memory and render the wrong picture.
    #[test]
    fn the_key_separates_two_buffers_of_equal_extents() {
        let read = |decl: BufferDecl| {
            let mut a = ExprArena::new();
            let slot = a.declare_buffer(decl);
            let x = a.push_var(0);
            let y = a.push_var(1);
            let root = a.push_gather(slot, x, y);
            (a, root)
        };
        let shape = |id| BufferDecl {
            id,
            width: 4,
            height: 3,
        };
        let (a, ra) = read(shape(crate::ir::arena::BufferIdentity::mint()));
        let (b, rb) = read(shape(crate::ir::arena::BufferIdentity::mint()));

        assert_eq!(
            a.term(ra).canonical().key,
            b.term(rb).canonical().key,
            "one shape, so one compiled region — this is the compile cache's              whole point and must not change"
        );
        assert_ne!(
            a.term(ra).key(),
            b.term(rb).key(),
            "but two memories, so two kernels"
        );
    }

    /// The same for uniforms: two instances of one builder are two arguments,
    /// and a reference to either must not resolve to the other.
    #[test]
    fn the_key_separates_two_uniform_instances() {
        let read = |decl: UniformDecl| {
            let mut a = ExprArena::new();
            let slot = a.declare_uniform(decl);
            let u = a.push_uniform(slot);
            let x = a.push_var(0);
            let root = a.push_binary(OpKind::Mul, x, u);
            (a, root)
        };
        let (a, ra) = read(crate::ir::Uniform::new(0.25).decl());
        let (b, rb) = read(crate::ir::Uniform::new(0.25).decl());
        assert_eq!(a.term(ra).canonical().key, b.term(rb).canonical().key);
        assert_ne!(a.term(ra).key(), b.term(rb).key());
    }

    /// A `Ref` leaf is keyed by the identity it names, and two references to
    /// different kernels are different content.
    #[test]
    fn a_ref_leaf_is_keyed_by_what_it_names() {
        let (a, ra) = circle();
        let mut b = ExprArena::new();
        let x = b.push_var(0);
        let rb = b.push_unary(OpKind::Neg, x);
        let a_ref = crate::ir::KernelStore::intern(&crate::ir::Kernel::from_parts(a, ra));
        let b_ref = crate::ir::KernelStore::intern(&crate::ir::Kernel::from_parts(b, rb));

        let mut host = ExprArena::new();
        let ref_a = host.push_ref(a_ref.clone());
        let ref_b = host.push_ref(b_ref);
        assert_ne!(
            host.term(ref_a).canonical().key,
            host.term(ref_b).canonical().key,
            "two references naming different kernels are different content"
        );

        let mut twin = ExprArena::new();
        let ref_a_again = twin.push_ref(a_ref);
        assert_eq!(
            host.term(ref_a).canonical().key,
            twin.term(ref_a_again).canonical().key
        );
    }

    /// An `Apply` is keyed by the name it applies *and* the warp it applies
    /// it at, from the parts — no expansion — so the same name at two warps
    /// is two kernels, the same name at the same warp is one, and neither is
    /// the bare name.
    #[test]
    fn an_apply_is_keyed_by_its_name_and_its_warp() {
        let (a, ra) = circle();
        let referent = crate::ir::KernelStore::intern(&crate::ir::Kernel::from_parts(a, ra));

        let build = |warp: &dyn Fn(&mut ExprArena) -> [ExprId; 2]| {
            let mut host = ExprArena::new();
            let [cx, cy] = warp(&mut host);
            let root = host.push_apply(referent.clone(), cx, cy);
            host.term(root).canonical().key
        };
        let shifted = |host: &mut ExprArena| {
            let (x, y) = (host.push_var(0), host.push_var(1));
            let one = host.push_const(1.0);
            [host.push_binary(OpKind::Add, x, one), y]
        };
        let swapped = |host: &mut ExprArena| [host.push_var(1), host.push_var(0)];

        assert_eq!(build(&shifted), build(&shifted));
        assert_ne!(build(&shifted), build(&swapped));

        let mut host = ExprArena::new();
        let bare = host.push_ref(referent.clone());
        assert_ne!(build(&shifted), host.term(bare).canonical().key);
    }

    /// Nothing bounds a program's argument count — a glyph carries ten
    /// uniforms per piece and the font decides the piece count — so a kernel
    /// past the 65,535 slots `UniformId` used to stop at declares, keys and
    /// links like any other. Declared and keyed, never compiled at a lattice:
    /// the width is the claim here, not the emitter.
    ///
    /// The key pin is semantic rather than a byte search: under a 16-bit
    /// slot, slot `65,536 + k` encodes as slot `k`, so a program reading
    /// that argument and one reading argument `k` in its place hash-cons to
    /// the same bytes, and the cache would hand the second the first's code.
    #[test]
    fn a_kernel_past_the_old_u16_width_declares_keys_and_links() {
        use crate::ir::arena::{UniformDecl, UniformId, UniformIdentity};

        const ARGUMENTS: usize = u16::MAX as usize + 1_000;
        const LAST: usize = ARGUMENTS - 1;
        /// The slot `LAST` would have wrapped to at 16 bits.
        const LAST_WRAPPED: usize = LAST - (u16::MAX as usize + 1);

        let decls: Vec<UniformDecl> = (0..ARGUMENTS)
            .map(|i| UniformDecl {
                id: UniformIdentity::mint(),
                default: Some(i as f32),
            })
            .collect();
        // A balanced sum over every argument, the last leaf reading `last`.
        let sum_of_all = |last: usize| -> (ExprArena, ExprId) {
            let mut arena = ExprArena::new();
            let slots: Vec<UniformId> = decls.iter().map(|d| arena.declare_uniform(*d)).collect();
            let mut terms: Vec<ExprId> = (0..ARGUMENTS)
                .map(|i| arena.push_uniform(slots[if i == LAST { last } else { i }]))
                .collect();
            while terms.len() > 1 {
                terms = terms
                    .chunks(2)
                    .map(|pair| match *pair {
                        [a, b] => arena.push_binary(OpKind::Add, a, b),
                        [a] => a,
                        _ => unreachable!("chunks of two"),
                    })
                    .collect();
            }
            (arena, terms[0])
        };

        let (arena, root) = sum_of_all(LAST);
        assert_eq!(arena.uniforms().len(), ARGUMENTS, "every argument declared");
        let linked = arena.term(root).canonical();
        assert_eq!(
            linked.uniforms.len(),
            ARGUMENTS,
            "every argument in the link"
        );
        assert_eq!(
            linked.uniforms[LAST], decls[LAST],
            "in first-occurrence order"
        );

        let (aliased, aliased_root) = sum_of_all(LAST_WRAPPED);
        assert_ne!(
            linked.key,
            aliased.term(aliased_root).canonical().key,
            "slot {LAST} must not key as slot {LAST_WRAPPED}"
        );

        // The link step maps every reachable leaf to its slot in the link,
        // the last of them past the old width.
        let (relinked, _) = arena.relink(root, &linked.buffers, &linked.uniforms);
        assert_eq!(relinked.uniforms().len(), ARGUMENTS);
        assert!(
            relinked
                .dag()
                .iter()
                .any(|node| *node == ExprData::Uniform(UniformId(LAST as u64))),
            "the last argument is read at slot {LAST}"
        );
    }
}
