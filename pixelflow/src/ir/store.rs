//! The content-addressed store a [`Ref`](crate::ir::expr::ExprData::Ref) names
//! into.
//!
//! Process-global, the way [`BufferIdentity::mint`](crate::ir::arena::BufferIdentity::mint)
//! is process-unique: a [`KernelKey`] means the same kernel everywhere in one
//! program, and nothing outside a program can hold one. Interning is
//! idempotent — the same content interns to the same entry and is stored once —
//! so `by_ref` on a kernel a thousand times costs one entry.
//!
//! **A collision never resolves to the wrong kernel.** [`KernelKey`] is a
//! 64-bit digest (see its docs for why it cannot be wider), so the store keeps
//! the full [`crate::ir::key::Canonical`] form beside each entry — shape bytes and link — and
//! compares it on every intern. Two different kernels landing on one key is a
//! programming-error-class event with no recovery worth writing — the two
//! kernels are both correct and one of them would silently become the other —
//! so it panics rather than returning an error nobody could act on.
//!
//! **Ownership is liveness.** [`KernelStore::intern`] returns an owning
//! [`KernelRef`], and [`ExprData::Ref`] /
//! [`ExprData::Apply`] carry [`KernelRef`]
//! directly. The global index stores only [`std::sync::Weak`] pointers: holding a name
//! *is* holding the referent alive, so a dangling reference is unrepresentable
//! and dropping the last [`KernelRef`] reclaims the store entry automatically
//! with no side tables and no manual pin tracking.
//!
//! **This module is the `std` feature**, and that is the whole of what the
//! feature buys: a global map needs a lock, `core` has none, and a
//! hand-rolled spinlock is a synchronisation primitive the workspace has no
//! other use for. So under `no_std` there is no store, [`KernelRef`] is
//! uninhabited, and there is no way to mint a `Ref` at all. The language is
//! the same minus the ability to *name* a kernel: composition still splices,
//! which is what it did everywhere before a name existed.

use core::cmp::Ordering;
use core::fmt;
use core::hash::{Hash, Hasher};
use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::sync::{Arc, Mutex, OnceLock, Weak};

use crate::ir::kernel::{Kernel, KernelHeapMeasure};
use crate::ir::key::{Canonical, KernelKey};
use crate::ir::{ExprData, Term, Variance};

/// Residency and cumulative activity snapshot of [`KernelStore`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StoreStats {
    /// Live entries currently retained by the store.
    pub resident: usize,
    /// Total `intern` calls (hits + admissions).
    pub interns: u64,
    /// Intern calls that matched an already-resident entry.
    pub hits: u64,
    /// Entries reclaimed after their last [`KernelRef`] dropped.
    pub reclaimed: u64,
    /// Heap bytes in resident [`Canonical`] forms.
    pub canonical_bytes: usize,
    /// Deduplicated heap bytes in resident interned [`Kernel`] graphs.
    pub kernel_bytes: usize,
    /// Deduplicated heap bytes in any discrete buffers carried by resident kernels.
    pub buffer_bytes: usize,
}

/// One interned kernel: the identity in full, and the kernel it names.
struct Interned {
    key: KernelKey,
    /// Projections in this definition's coordinates, shared by all callers.
    precision: OnceLock<bool>,
    factors: OnceLock<Factors>,
    /// The canonical form the key digests — shape bytes *and* link. Kept so
    /// a lookup can *verify* rather than trust the digest.
    canonical: Canonical,
    /// The whole value — arena, root, and the tabulations it carries — so a
    /// reference expands to everything the referent was, not to its graph
    /// alone.
    definition: Definition,
}

/// Scalar field sort used in record ranges.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum FieldSort {
    /// Floating-point real lane (`f32`).
    Real,
    /// Signed 32-bit integer lane (`i32`).
    Int,
    /// Boolean mask lane.
    Mask,
}

/// Output range sort of a kernel.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RangeSort {
    /// Single real scalar field.
    Real,
    /// Single integer scalar field.
    Int,
    /// Single mask field.
    Mask,
    /// Fixed-arity tuple/record of fields.
    Record(Vec<FieldSort>),
}

enum Definition {
    Local(Kernel),
    Import {
        body: Option<Kernel>,
        symbol: u64,
        variance: Variance,
        range: RangeSort,
    },
}

// Only keep the values at a change of projection. Arena positions are
// private to the owning definition. No caller receives a bare position,
// and the summary retains neither an Arc back to its owner nor a copy of
// any subgraph.
struct Factors {
    differentiated: bool,
    captures: OnceLock<crate::ir::variance::InputFactors>,
    result: Variance,
    roots: Box<[(u32, Variance)]>,
}

impl Factors {
    fn of(kernel: &Kernel) -> Self {
        let root = kernel.root();
        let dag = root.dag();
        let scopes = crate::ir::variance::table(dag);
        let may_have_indices = dag.iter().any(|n| {
            matches!(*n, ExprData::Placeholder(_))
                || matches!(*n,ExprData::Var(i) if i>=crate::ir::arena::REDUCE_BINDER_BASE)
        });
        let roots = crate::ir::variance::frontier(root, |parent, c| {
            let port = parent.is_some_and(|n| scopes[c] != scopes[n])
                && !scopes[c].depends_on_binder()
                && (!c.is_leaf() || matches!(c.get(), ExprData::Ref(_)));
            (port, true)
        })
        .filter(|&n| !may_have_indices || n.free_index().is_none())
        .map(|n| (n.index(), scopes[n]))
        .collect();
        Self {
            captures: OnceLock::new(),
            result: scopes[root],
            differentiated: kernel.term().has_dwrt(),
            roots,
        }
    }
}

impl Drop for Interned {
    fn drop(&mut self) {
        // Remove the dead weak entry under the lock, then release the lock
        // before Rust drops `self.canonical` and `self.definition` so nested
        // `KernelRef` drops inside `self.definition` never re-enter the lock.
        if let Some(store) = STORE.get()
            && let Ok(mut guard) = store.lock()
        {
            if let Some(weak) = guard.entries.get(&self.key)
                && weak.strong_count() == 0
            {
                guard.entries.remove(&self.key);
            }
            guard.reclaimed += 1;
        }
    }
}

/// An owning reference to a kernel interned in [`KernelStore`].
///
/// Holding a `KernelRef` *is* keeping its referent alive: cloning increments
/// the reference count, and dropping the last `KernelRef` for a key reclaims
/// the store entry automatically. Because [`KernelStore`] refuses any digest
/// collision among live entries, two live `KernelRef`s have equal [`key`](Self::key)
/// iff they name the exact same canonical kernel.
#[derive(Clone)]
pub struct KernelRef(Arc<Interned>);

impl KernelRef {
    /// Whether this definition or a transitive callee needs precision extraction.
    #[must_use]
    pub fn has_precision(&self) -> bool {
        *self
            .0
            .precision
            .get_or_init(|| self.body().is_some_and(|k| k.term().has_precision()))
    }

    /// The content-addressed key naming this interned kernel.
    #[must_use]
    #[inline]
    pub fn key(&self) -> KernelKey {
        self.0.key
    }

    fn summary(&self) -> &Factors {
        self.0.factors.get_or_init(|| match &self.0.definition {
            Definition::Local(kernel) | Definition::Import { body: Some(kernel), .. } => Factors::of(kernel),
            Definition::Import { variance, .. } => Factors {
                captures: OnceLock::new(),
                result: *variance,
                differentiated: false,
                roots: Box::default(),
            },
        })
    }

    pub(crate) fn has_dwrt(&self) -> bool {
        self.summary().differentiated
    }

    pub(crate) fn captures(&self) -> &crate::ir::variance::InputFactors {
        use crate::ir::variance::KernelInput::{X, Y};
        self.summary()
            .captures
            .get_or_init(|| self.kernel().term().factor_over(|i| !matches!(i, X | Y)).0)
    }

    /// Free axes of the result before the caller substitutes its arguments.
    #[must_use]
    pub fn variance(&self) -> Variance {
        self.summary().result
    }

    /// Values passed from a smaller projection into a larger one. These
    /// are borrowed terms in the definition's environment. A caller can
    /// project each dependency set through its arguments with
    /// [`Variance::pullback`] without linking, copying or saturating the body.
    /// Names in the definition retain their own summaries.
    pub fn factors(&self) -> impl ExactSizeIterator<Item = (Term<'_>, Variance)> + '_ {
        self.summary().roots.iter().map(move |&(index, axes)| {
            let term = self.kernel().term();
            (term.at(term.node().dag().get(index)), axes)
        })
    }

    /// The definition, when supplied for inlining.
    pub fn body(&self) -> Option<&Kernel> {
        match &self.0.definition {
            Definition::Local(k) => Some(k),
            Definition::Import { body, .. } => body.as_ref(),
        }
    }

    pub(crate) fn import_range(&self) -> Option<&RangeSort> {
        match &self.0.definition {
            Definition::Import { range, .. } => Some(range),
            Definition::Local(_) => None,
        }
    }

    pub(crate) fn import(&self) -> Option<u64> {
        match self.0.definition {
            Definition::Import { symbol, .. } => Some(symbol),
            Definition::Local(_) => None,
        }
    }

    /// The body of a local definition.
    ///
    /// # Panics
    /// Panics on an external symbol. Use [Self::body] at a link boundary.
    #[must_use]
    #[inline]
    pub fn kernel(&self) -> &Kernel {
        self.body()
            .expect("an imported definition has no inline body")
    }
}

impl PartialEq for KernelRef {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.0.key == other.0.key
    }
}

impl Eq for KernelRef {}

impl PartialOrd for KernelRef {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for KernelRef {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.key.cmp(&other.0.key)
    }
}

impl Hash for KernelRef {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.key.hash(state);
    }
}

impl fmt::Debug for KernelRef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&self.0.key, f)
    }
}

struct StoreState {
    entries: HashMap<KernelKey, Weak<Interned>>,
    interns: u64,
    hits: u64,
    reclaimed: u64,
}

static STORE: OnceLock<Mutex<StoreState>> = OnceLock::new();

fn store() -> &'static Mutex<StoreState> {
    STORE.get_or_init(|| {
        Mutex::new(StoreState {
            entries: HashMap::new(),
            interns: 0,
            hits: 0,
            reclaimed: 0,
        })
    })
}

/// The process-global store of kernels, addressed by content.
///
/// A namespace rather than a value: there is exactly one store, for the same
/// reason there is exactly one `BufferIdentity` counter — an identity that
/// meant different things in two stores would not be an identity.
pub struct KernelStore;

impl KernelStore {
    /// Intern `kernel`, returning an owning [`KernelRef`] that names it and
    /// keeps the store entry resident for as long as any clone survives.
    ///
    /// Idempotent: interning the same content twice shares one resident entry.
    ///
    /// # Panics
    ///
    /// Panics if a *different* live kernel is already interned under this key —
    /// a digest collision, which would otherwise silently rename one kernel
    /// to the other.
    #[must_use]
    pub fn intern(kernel: &Kernel) -> KernelRef {
        let form = kernel.term().canonical();
        let key = KernelKey::of_canonical(&form);
        intern_with(key, form, kernel)
    }

    /// An import owns the symbol and its coordinate contract. The linker
    /// owns its realizations. The reserved first byte separates the identity
    /// from every encoding of a local term.
    pub(crate) fn import(symbol: u64, variance: Variance, range: RangeSort) -> KernelRef {
        Self::import_with_body(symbol, variance, range, None)
    }

    /// Instances share the executable symbol but have independent bindings.
    pub(crate) fn import_with_body(symbol: u64, variance: Variance, range: RangeSort, body: Option<Kernel>) -> KernelRef {
        let mut key = vec![u8::MAX];
        key.extend_from_slice(&symbol.to_le_bytes());
        key.extend_from_slice(&variance.bits().to_le_bytes());
        match &range {
            RangeSort::Real => key.push(0),
            RangeSort::Int => key.push(1),
            RangeSort::Mask => key.push(2),
            RangeSort::Record(fields) => {
                key.push(3);
                key.extend(fields.iter().map(|field| *field as u8));
            }
        }
        key.push(u8::from(body.is_some()));
        let form = Canonical {
            key,
            buffers: body.as_ref().map_or_else(Vec::new, |k| k.buffers().to_vec()),
            uniforms: body.as_ref().map_or_else(Vec::new, |k| k.uniforms().to_vec()),
        };
        intern_definition(
            KernelKey::of_canonical(&form),
            form,
            Definition::Import {
                body,
                symbol,
                variance,
                range,
            },
        )
    }

    /// The kernel `key` names, or `None` if nothing is currently resident under it.
    ///
    /// A `Kernel` is `Arc<KernelData>`, so this is a refcount bump handing
    /// back the whole value — arena, root, and carried tabulations — not a
    /// copy and not a fragment of one.
    #[must_use]
    pub fn resolve(key: KernelKey) -> Option<Kernel> {
        let held = {
            let store = STORE.get()?;
            let guard = store.lock().expect("KernelStore: lock poisoned");
            guard.entries.get(&key).and_then(Weak::upgrade)
        };
        held.and_then(|entry| KernelRef(entry).body().cloned())
    }

    /// Snapshot of current residency and cumulative interning activity.
    #[must_use]
    pub fn stats() -> StoreStats {
        let Some(store) = STORE.get() else {
            return StoreStats::default();
        };
        let (live, interns, hits, reclaimed) = {
            let guard = store.lock().expect("KernelStore: lock poisoned");
            let live: Vec<Arc<Interned>> =
                guard.entries.values().filter_map(Weak::upgrade).collect();
            (live, guard.interns, guard.hits, guard.reclaimed)
        };
        let mut canonical_bytes = 0;
        let mut measure = KernelHeapMeasure::new();
        for entry in &live {
            canonical_bytes += entry.canonical.heap_bytes();
            if let Definition::Local(kernel) = &entry.definition {
                measure.add(kernel);
            }
            if let Some(summary) = entry.factors.get() {
                measure.kernel_bytes += core::mem::size_of_val(summary.roots.as_ref());
            }
        }
        let resident = live.len();
        drop(live);
        StoreStats {
            resident,
            interns,
            hits,
            reclaimed,
            canonical_bytes,
            kernel_bytes: measure.kernel_bytes,
            buffer_bytes: measure.buffer_bytes,
        }
    }
}

/// Insert `kernel` under `key`, verifying that `key` does not already name
/// different live content.
///
/// Separate from [`KernelStore::intern`] so the collision path can be
/// reached by a test: forcing two canonical byte strings onto one key is not
/// something the digest will do on demand.
fn intern_with(key: KernelKey, form: Canonical, kernel: &Kernel) -> KernelRef {
    intern_definition(key, form, Definition::Local(kernel.clone()))
}

fn intern_definition(key: KernelKey, form: Canonical, definition: Definition) -> KernelRef {
    let offered = form.key.len();
    // Detect collisions under the lock and panic *outside* it so the store
    // lock is never poisoned. Also drop any temporary `Arc` outside the lock.
    let mut guard = store().lock().expect("KernelStore: lock poisoned");
    guard.interns += 1;
    match guard.entries.entry(key) {
        Entry::Occupied(mut slot) => {
            if let Some(held) = slot.get().upgrade() {
                if held.canonical != form {
                    let held_len = held.canonical.key.len();
                    drop(guard);
                    drop(held);
                    panic!(
                        "KernelStore: {key:?} already names a different kernel \
                         ({held_len} canonical bytes held, {offered} offered) — a content-hash \
                         collision, which cannot be resolved because both kernels are \
                         correct and either answer is the other one's bug"
                    );
                }
                guard.hits += 1;
                KernelRef(held)
            } else {
                let entry = Arc::new(Interned {
                    key,
                    canonical: form,
                    precision: OnceLock::new(),
                    factors: OnceLock::new(),
                    definition,
                });
                slot.insert(Arc::downgrade(&entry));
                KernelRef(entry)
            }
        }
        Entry::Vacant(slot) => {
            let entry = Arc::new(Interned {
                key,
                canonical: form,
                precision: OnceLock::new(),
                factors: OnceLock::new(),
                definition,
            });
            slot.insert(Arc::downgrade(&entry));
            KernelRef(entry)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::expr::ExprData;
    use crate::ir::kernel::Kernel;

    #[test]
    fn placement_keeps_nested_producers_below_the_first_cut() {
        let scalar = crate::ir::Uniform::new(3.).kernel().sin();
        let strip = Kernel::x().mul(&scalar);
        let field = strip.add(&Kernel::y());
        let def = KernelStore::intern(&field);
        let keys: Vec<_> = def.factors().map(|(t, _)| t.key()).collect();
        assert!(keys.contains(&scalar.term().key()));
        assert!(keys.contains(&strip.term().key()));
    }

    #[test]
    fn a_definition_publishes_the_two_strips_behind_a_mixed_result() {
        let x = Kernel::x().sin();
        let y = Kernel::y().cos();
        let k = KernelStore::intern(&x.mul(&y));
        assert_eq!(k.variance(), Variance::COORDS);
        let again = k.clone();
        assert!(core::ptr::eq(k.summary(), again.summary()));
        let mut factors = k.factors().collect::<Vec<_>>();
        factors.sort_by_key(|(_, v)| v.bits());
        assert_eq!(factors.len(), 2);
        for ((piece, v), original) in factors.into_iter().zip([x, y]) {
            assert_eq!(piece.key(), original.term().key());
            assert_eq!(v, original.root().variance());
            for [u, w] in [
                [Kernel::x(), Kernel::y()],
                [Kernel::y(), Kernel::x()],
                [Kernel::x().add(&Kernel::y()), Kernel::y()],
                [Kernel::x(), Kernel::x()],
                [Kernel::constant(3.), Kernel::y()],
            ] {
                assert_eq!(
                    v.pullback([u.root().variance(), w.root().variance()]),
                    original.at([u, w]).linked().root().variance()
                );
            }
        }
    }

    #[test]
    fn arena_calls_intern_only_live_ports() {
        let mut arena = crate::ir::ExprArena::new();
        let x = arena.push_var(0);
        let y = arena.push_var(1);
        let i = arena.push_var(crate::ir::arena::REDUCE_BINDER_BASE);
        let body = KernelStore::intern(&Kernel::y().cos());
        let first = arena.push_apply(body.clone(), i, x);
        assert_eq!(first, arena.push_apply(body.clone(), y, x));
        assert!(arena.at(first).free_index().is_none());
        let original = arena.push_ref(body.clone());
        assert_eq!(original, arena.push_apply(body.clone(), i, y));
        let bound = arena.push_apply(body, x, i);
        assert!(arena.at(bound).free_index().is_some());
    }

    #[test]
    fn applications_erase_dead_indices_before_the_fold_closes() {
        let f = Kernel::x().sin().by_ref();
        let u = crate::ir::Uniform::new(3.0);
        let y = Kernel::y();
        let expected = f.at([Kernel::from(&y), Kernel::from(Kernel::constant(0.0))]);
        let _fold = Kernel::sum_over(4, |i| {
            let dead = i.mul(&u.kernel());
            let identity = f.at([Kernel::from(Kernel::x()), Kernel::from(&dead)]);
            assert!(matches!(identity.root().get(), ExprData::Ref(_)));
            assert_eq!(identity.uniforms(), dead.uniforms());
            let applied = f.at([&y, &dead]);
            assert!(applied.root().free_index().is_none());
            assert_eq!(applied.root().variance(), Variance::Y);
            assert_eq!(
                applied.root().kids()[1].get(),
                expected.root().kids()[1].get()
            );
            assert!(
                f.at([Kernel::from(i), Kernel::from(&y)])
                    .root()
                    .free_index()
                    .is_some()
            );
            applied
        });
    }

    #[test]
    fn factor_boundaries_respect_unused_arguments_and_fold_indices() {
        let x = Kernel::x();
        let y = Kernel::y();
        let unused = y.sin().cos();
        let k = x.sin().by_ref().at([x.clone(), unused]);
        let def = KernelStore::intern(&k);
        assert_eq!(def.variance(), Variance::X);
        assert_eq!(def.factors().len(), 0);
        let fold = Kernel::sum_over(4, |i| i.sin().mul(&y.cos()).add(&x));
        let named = KernelStore::intern(&fold);
        let parts = named.factors().collect::<Vec<_>>();
        assert!(parts.iter().any(|(_, v)| *v == Variance::Y));
        assert!(
            parts
                .iter()
                .all(|(t, v)| t.node().free_index().is_none() && !v.depends_on_binder())
        );
        let inner = Variance::from_var(crate::ir::arena::REDUCE_BINDER_BASE);
        assert_eq!(Variance::X.pullback([inner, Variance::Y]), inner);
    }

    #[test]
    fn interning_is_idempotent_and_resolves_to_the_content() {
        let k = Kernel::x().mul(&Kernel::y()).add(&Kernel::constant(7.5));
        let first = KernelStore::intern(&k);
        let again = KernelStore::intern(&k);
        assert_eq!(first, again, "the same content interns to one entry");
        assert!(Arc::ptr_eq(&first.0, &again.0));

        // A structurally identical kernel built separately shares the same entry.
        let twin = Kernel::x().mul(&Kernel::y()).add(&Kernel::constant(7.5));
        assert_eq!(KernelStore::intern(&twin), first);

        let got = KernelStore::resolve(first.key()).expect("live interned kernels resolve");
        assert!(got.root().subtree_eq(k.root()));
        assert!(first.kernel().root().subtree_eq(k.root()));
    }

    #[test]
    fn different_content_interns_to_different_keys() {
        let a = KernelStore::intern(&Kernel::x().sub(&Kernel::constant(11.25)));
        let b = KernelStore::intern(&Kernel::x().sub(&Kernel::constant(11.5)));
        assert_ne!(a, b);
    }

    #[test]
    fn an_unknown_key_resolves_to_nothing() {
        assert!(KernelStore::resolve(KernelKey::from_bits(0xdead_beef_dead_beef)).is_none());
    }

    /// The whole point of keeping the canonical bytes: a key that already
    /// names different content is refused loudly, so a 64-bit digest can
    /// never quietly rename one kernel to another.
    #[test]
    #[should_panic(expected = "already names a different kernel")]
    fn a_collision_is_refused_rather_than_resolved() {
        const FORCED: KernelKey = KernelKey::from_bits(0x0123_4567_89ab_cdef);
        let first = Kernel::x();
        let second = Kernel::y();
        let a_form = first.term().canonical();
        let b_form = second.term().canonical();
        assert!(a_form != b_form, "the two kernels must differ");

        let _held = intern_with(FORCED, a_form, &first);
        let _refused = intern_with(FORCED, b_form, &second);
    }

    #[test]
    fn dropping_last_referencing_kernel_reclaims_store_entry() {
        let body = Kernel::x()
            .mul(&Kernel::constant(31337.25))
            .add(&Kernel::y());
        let expected_key = body.term().key();

        {
            let named = body.by_ref();
            assert!(
                KernelStore::resolve(expected_key).is_some(),
                "live by_ref kernel must keep its store entry alive"
            );
            let shifted = named.at([Kernel::x().add(&Kernel::constant(1.0)), Kernel::y()]);
            drop(named);
            assert!(
                KernelStore::resolve(expected_key).is_some(),
                "warped kernel holding Apply(KernelRef) must keep the referent alive"
            );
            drop(shifted);
        }

        assert!(
            KernelStore::resolve(expected_key).is_none(),
            "dropping the last referencing kernel must reclaim the store entry"
        );
    }

    #[test]
    fn nested_warps_reclaim_cleanly_without_deadlock() {
        let u = crate::ir::Uniform::new(42.0).kernel();
        let inner = Kernel::x().add(&u);
        let mid = inner.at([Kernel::x().mul(&Kernel::constant(2.0)), Kernel::y()]);
        let outer = mid.at([Kernel::x().add(&Kernel::constant(3.0)), Kernel::y()]);
        let keys: Vec<KernelKey> = outer
            .dag()
            .iter()
            .filter_map(|n| match n.get() {
                ExprData::Ref(r) | ExprData::Apply(r) => Some(r.key()),
                _ => None,
            })
            .collect();
        assert!(!keys.is_empty());
        for &key in &keys {
            assert!(KernelStore::resolve(key).is_some());
        }
        drop(mid);
        drop(outer);
        for &key in &keys {
            assert!(
                KernelStore::resolve(key).is_none(),
                "nested warped key {key:?} must be reclaimed once all live kernels drop"
            );
        }
    }

    #[test]
    fn expr_arena_owns_spliced_refs_after_source_kernel_drops() {
        let u = crate::ir::Uniform::new(123.5).kernel();
        let body = Kernel::x().mul(&u).add(&Kernel::y());
        let key = body.term().key();

        let mut arena = crate::ir::arena::ExprArena::new();
        let root = {
            let unit = body.by_ref();
            arena.splice_term(unit.term())
        };
        assert!(
            KernelStore::resolve(key).is_some(),
            "open ExprArena must own spliced Ref after source Kernel drops"
        );

        let cloned = arena.clone();
        arena.clear();
        assert!(
            KernelStore::resolve(key).is_some(),
            "cloned ExprArena must keep Ref alive after original is cleared"
        );

        let rebuilt = Kernel::from_parts(cloned, root);
        assert!(
            KernelStore::resolve(key).is_some(),
            "Kernel built from ExprArena must own Ref after ExprArena drops"
        );
        let linked = rebuilt.linked();
        assert!(linked.root().subtree_eq(body.root()));

        drop(rebuilt);
        assert!(
            KernelStore::resolve(key).is_none(),
            "dropping final Kernel must reclaim the store entry"
        );
    }

    #[test]
    fn expr_arena_clear_releases_owned_refs() {
        let u = crate::ir::Uniform::new(456.25).kernel();
        let body = Kernel::x().add(&u);
        let key = body.term().key();

        let mut arena = crate::ir::arena::ExprArena::new();
        {
            let unit = body.by_ref();
            let _ = arena.splice_term(unit.term());
        }
        assert!(KernelStore::resolve(key).is_some());
        arena.clear();
        assert!(
            KernelStore::resolve(key).is_none(),
            "clearing ExprArena must drop its ExprData::Ref values"
        );
    }

    #[test]
    fn lift_applies_reclaims_all_lifted_leaves_on_drop() {
        let u_body = Kernel::x().mul(&Kernel::y()).add(&Kernel::constant(777.5));
        let named = u_body.by_ref();
        let mut arena = crate::ir::arena::ExprArena::new();
        let mut acc = arena.push_const(0.0);
        for i in 0..270u32 {
            let shifted = named.at([
                Kernel::x().add(&Kernel::constant(10_000.0 + i as f32)),
                Kernel::y(),
            ]);
            let node = arena.splice_term(shifted.term());
            acc = arena.push_binary(crate::ir::kind::OpKind::Add, acc, node);
        }
        drop(named);

        let (_new_root, lifted) = crate::ir::passes::lift_applies(&mut arena, acc);
        assert_eq!(lifted.len(), 270);
        let keys: Vec<KernelKey> = lifted.iter().map(|l| l.leaf.key()).collect();
        for &key in &keys {
            assert!(
                KernelStore::resolve(key).is_some(),
                "lifted leaf {key:?} must stay resident while arena/lifted own it"
            );
        }

        drop(lifted);
        drop(arena);
        for &key in &keys {
            assert!(
                KernelStore::resolve(key).is_none(),
                "lifted leaf {key:?} must be reclaimed once all owners drop"
            );
        }
    }
}
