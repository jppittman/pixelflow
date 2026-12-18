//! The content-addressed store a [`Ref`](crate::expr::ExprData::Ref) names
//! into.
//!
//! Process-global, the way [`BufferIdentity::mint`](crate::arena::BufferIdentity::mint)
//! is process-unique: a [`KernelKey`] means the same kernel everywhere in one
//! program, and nothing outside a program can hold one. Interning is
//! idempotent — the same content interns to the same key and is stored once —
//! so `by_ref` on a kernel a thousand times costs one entry.
//!
//! **A collision never resolves to the wrong kernel.** [`KernelKey`] is a
//! 64-bit digest (see its docs for why it cannot be wider), so the store keeps
//! the full [`Canonical`] form beside each entry — shape bytes and link — and
//! compares it on every intern. Two different kernels landing on one key is a
//! programming-error-class event with no recovery worth writing — the two
//! kernels are both correct and one of them would silently become the other —
//! so it panics rather than returning an error nobody could act on.
//!
//! **Ownership and reclamation.** Live entries are held via [`Weak`] pointers
//! in the global index and kept alive by [`KernelPin`] handles owned by every
//! live [`Kernel`] and open [`ExprArena`](crate::arena::ExprArena) whose graph
//! names them (the same ownership discipline [`Kernel`] already uses for
//! carried discrete buffers). When the last referencing [`Kernel`],
//! [`ExprArena`](crate::arena::ExprArena), or [`KernelPin`] drops, its store
//! entry is reclaimed automatically without ever invalidating any live
//! reference. Bare [`KernelStore::intern`] calls that do not take a
//! [`KernelPin`] retain a bounded LRU of unpinned entries (default 256,
//! tunable at build time via `PF_KERNEL_STORE_UNPINNED_CAPACITY`).
//!
//! **This module is the `std` feature**, and that is the whole of what the
//! feature buys: a global map needs a lock, `core` has none, and a
//! hand-rolled spinlock is a synchronisation primitive the workspace has no
//! other use for. So under `no_std` there is no store — and therefore no
//! [`Kernel::by_ref`](crate::kernel::Kernel::by_ref), and therefore no way to
//! mint a `Ref` at all. The language is the same minus the ability to *name*
//! a kernel: composition still splices, which is what it did everywhere
//! before a name existed.

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::num::NonZeroUsize;
use std::sync::{Arc, Mutex, OnceLock, Weak};

use crate::dag::Rooted;
use crate::expr::ExprData;
use crate::kernel::{Kernel, KernelHeapMeasure};
use crate::key::{Canonical, KernelKey};

/// Residency and cumulative activity snapshot of [`KernelStore`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StoreStats {
    /// Live entries currently retained by the store.
    pub resident: usize,
    /// Resident entries currently held only by the bounded unpinned LRU.
    pub unpinned_resident: usize,
    /// Maximum entries kept in the bounded unpinned LRU.
    pub unpinned_capacity: usize,
    /// Total `intern` / `intern_pinned` calls (hits + admissions).
    pub interns: u64,
    /// Intern calls that matched an already-resident entry.
    pub hits: u64,
    /// Entries reclaimed after their callers dropped them.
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
    /// The canonical form the key digests — shape bytes *and* link. Kept so
    /// a lookup can *verify* rather than trust the digest.
    canonical: Canonical,
    /// The whole value — arena, root, and the tabulations it carries — so a
    /// reference expands to everything the referent was, not to its graph
    /// alone.
    kernel: Kernel,
}

impl Drop for Interned {
    fn drop(&mut self) {
        // Remove the dead weak entry under the lock, then release the lock
        // before Rust drops `self.canonical` and `self.kernel` so nested
        // `KernelPin` drops inside `self.kernel` never re-enter the lock.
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

/// Strong ownership handle keeping an interned kernel resident in [`KernelStore`].
///
/// Cloning a pin is an atomic reference-count increment. Dropping the last pin
/// for a key reclaims its store entry automatically.
#[derive(Clone)]
pub struct KernelPin(Arc<Interned>);

impl KernelPin {
    /// The key kept alive by this pin.
    #[must_use]
    pub fn key(&self) -> KernelKey {
        self.0.key
    }
}

struct UnpinnedLru {
    entries: HashMap<KernelKey, (u64, KernelPin)>,
    capacity: NonZeroUsize,
    clock: u64,
}

impl UnpinnedLru {
    fn new(capacity: NonZeroUsize) -> Self {
        Self {
            entries: HashMap::new(),
            capacity,
            clock: 0,
        }
    }

    fn touch(&mut self, key: KernelKey, pin: KernelPin) -> Option<KernelPin> {
        self.clock = self
            .clock
            .checked_add(1)
            .expect("KernelStore unpinned clock exhausted");
        if let Some((last_use, existing)) = self.entries.get_mut(&key) {
            *last_use = self.clock;
            let previous = std::mem::replace(existing, pin);
            return Some(previous);
        }
        let evicted = (self.entries.len() == self.capacity.get()).then(|| {
            let oldest = self
                .entries
                .values()
                .map(|(t, _)| *t)
                .min()
                .expect("full unpinned LRU must have an entry");
            self.entries
                .extract_if(|_, (t, _)| *t == oldest)
                .next()
                .expect("missing oldest unpinned KernelStore entry")
                .1
                .1
        });
        self.entries.insert(key, (self.clock, pin));
        evicted
    }
}

struct StoreState {
    entries: HashMap<KernelKey, Weak<Interned>>,
    unpinned: UnpinnedLru,
    interns: u64,
    hits: u64,
    reclaimed: u64,
}

static STORE: OnceLock<Mutex<StoreState>> = OnceLock::new();

fn store() -> &'static Mutex<StoreState> {
    STORE.get_or_init(|| {
        let capacity = option_env!("PF_KERNEL_STORE_UNPINNED_CAPACITY")
            .unwrap_or("256")
            .parse()
            .expect("PF_KERNEL_STORE_UNPINNED_CAPACITY must be a positive integer");
        Mutex::new(StoreState {
            entries: HashMap::new(),
            unpinned: UnpinnedLru::new(capacity),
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
    /// Intern `kernel`, returning the key that names it and a [`KernelPin`]
    /// that keeps the entry resident without consuming the unpinned LRU.
    ///
    /// Idempotent: interning the same content twice yields the same key and
    /// shares one resident entry.
    ///
    /// # Panics
    ///
    /// Panics if a *different* live kernel is already interned under this key —
    /// a digest collision, which would otherwise silently rename one kernel
    /// to the other.
    #[must_use]
    pub fn intern_pinned(kernel: &Kernel) -> (KernelKey, KernelPin) {
        let form = kernel.term().canonical();
        let key = KernelKey::of_canonical(&form);
        let pin = intern_with(key, form, kernel);
        (key, pin)
    }

    /// Intern `kernel`, returning the key that names it.
    ///
    /// Callers that do not hold a [`Kernel`] or [`KernelPin`] are kept alive
    /// through the bounded unpinned LRU. Prefer [`Self::intern_pinned`] in
    /// long-running code paths that only need the entry for a bounded scope.
    ///
    /// # Panics
    ///
    /// Panics if a *different* live kernel is already interned under this key.
    #[must_use]
    pub fn intern(kernel: &Kernel) -> KernelKey {
        let (key, pin) = Self::intern_pinned(kernel);
        let evicted = {
            let mut guard = store().lock().expect("KernelStore: lock poisoned");
            guard.unpinned.touch(key, pin)
        };
        // Drop any evicted pin outside the global lock.
        drop(evicted);
        key
    }

    /// Acquire a strong [`KernelPin`] for `key` if it is currently resident.
    #[must_use]
    pub fn pin(key: KernelKey) -> Option<KernelPin> {
        let store = STORE.get()?;
        let guard = store.lock().expect("KernelStore: lock poisoned");
        guard
            .entries
            .get(&key)
            .and_then(Weak::upgrade)
            .map(KernelPin)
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
        held.map(|entry| entry.kernel.clone())
    }

    /// Snapshot of current residency and cumulative interning activity.
    #[must_use]
    pub fn stats() -> StoreStats {
        let Some(store) = STORE.get() else {
            return StoreStats::default();
        };
        let (live, unpinned_resident, unpinned_capacity, interns, hits, reclaimed) = {
            let guard = store.lock().expect("KernelStore: lock poisoned");
            let live: Vec<Arc<Interned>> =
                guard.entries.values().filter_map(Weak::upgrade).collect();
            (
                live,
                guard.unpinned.entries.len(),
                guard.unpinned.capacity.get(),
                guard.interns,
                guard.hits,
                guard.reclaimed,
            )
        };
        let mut canonical_bytes = 0;
        let mut measure = KernelHeapMeasure::new();
        for entry in &live {
            canonical_bytes += entry.canonical.heap_bytes();
            measure.add(&entry.kernel);
        }
        let resident = live.len();
        drop(live);
        StoreStats {
            resident,
            unpinned_resident,
            unpinned_capacity,
            interns,
            hits,
            reclaimed,
            canonical_bytes,
            kernel_bytes: measure.kernel_bytes,
            buffer_bytes: measure.buffer_bytes,
        }
    }
}

/// One strong pin for every [`KernelKey`] `rooted` names directly.
///
/// # Panics
///
/// Panics if a key names no interned kernel: a graph is only finished from
/// an arena that owned every name in it, so a name with nothing behind it
/// here was built around the store, and a kernel that carried it would fail
/// at whichever later read happened to reach it.
pub(crate) fn collect_pins(rooted: &Rooted<ExprData>) -> Vec<KernelPin> {
    let mut keys = Vec::new();
    for node in rooted.iter() {
        if let ExprData::Ref(key) | ExprData::Apply(key) = *node
            && !keys.contains(&key)
        {
            keys.push(key);
        }
    }
    if keys.is_empty() {
        return Vec::new();
    }
    let pins: Vec<Option<KernelPin>> = {
        let guard = store().lock().expect("KernelStore: lock poisoned");
        keys.iter()
            .map(|key| {
                guard
                    .entries
                    .get(key)
                    .and_then(Weak::upgrade)
                    .map(KernelPin)
            })
            .collect()
    };
    // Panic outside the lock, so a refusal never poisons the store.
    keys.into_iter()
        .zip(pins)
        .map(|(key, pin)| {
            pin.unwrap_or_else(|| {
                panic!(
                    "Kernel: {key:?} names no interned kernel — the graph was finished \
                     with a name whose owner had already been dropped"
                )
            })
        })
        .collect()
}

/// Insert `kernel` under `key`, verifying that `key` does not already name
/// different live content.
///
/// Separate from [`KernelStore::intern_pinned`] so the collision path can be
/// reached by a test: forcing two canonical byte strings onto one key is not
/// something the digest will do on demand.
fn intern_with(key: KernelKey, form: Canonical, kernel: &Kernel) -> KernelPin {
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
                KernelPin(held)
            } else {
                let entry = Arc::new(Interned {
                    key,
                    canonical: form,
                    kernel: kernel.clone(),
                });
                slot.insert(Arc::downgrade(&entry));
                KernelPin(entry)
            }
        }
        Entry::Vacant(slot) => {
            let entry = Arc::new(Interned {
                key,
                canonical: form,
                kernel: kernel.clone(),
            });
            slot.insert(Arc::downgrade(&entry));
            KernelPin(entry)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::Kernel;

    #[test]
    fn interning_is_idempotent_and_resolves_to_the_content() {
        let k = Kernel::x().mul(&Kernel::y()).add(&Kernel::constant(7.5));
        let first = KernelStore::intern(&k);
        let again = KernelStore::intern(&k);
        assert_eq!(first, again, "the same content interns to one key");

        // A structurally identical kernel built separately is the same kernel.
        let twin = Kernel::x().mul(&Kernel::y()).add(&Kernel::constant(7.5));
        assert_eq!(KernelStore::intern(&twin), first);

        let got = KernelStore::resolve(first).expect("interned kernels resolve");
        assert!(got.root().subtree_eq(k.root()));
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
                "live by_ref kernel must pin its store entry"
            );
            let shifted = named.at(Kernel::x().add(&Kernel::constant(1.0)), Kernel::y());
            drop(named);
            assert!(
                KernelStore::resolve(expected_key).is_some(),
                "warped kernel referencing the key must keep it pinned"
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
        let u = crate::Uniform::new(42.0).kernel();
        let inner = Kernel::x().add(&u);
        let mid = inner.at(Kernel::x().mul(&Kernel::constant(2.0)), Kernel::y());
        let outer = mid.at(Kernel::x().add(&Kernel::constant(3.0)), Kernel::y());
        let keys: Vec<KernelKey> = outer
            .dag()
            .iter()
            .filter_map(|n| match *n {
                ExprData::Ref(k) | ExprData::Apply(k) => Some(k),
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
    fn unpinned_lru_evicts_bare_interns_without_evicting_live_kernels() {
        let u = crate::Uniform::new(99.0).kernel();
        let pinned_kernel = Kernel::x().add(&u).by_ref();
        let ExprData::Ref(pinned_key) = *pinned_kernel.root() else {
            panic!("by_ref must produce Ref");
        };

        // Churn past the default 256-entry unpinned LRU capacity.
        let mut bare_keys = Vec::new();
        for i in 0..300u32 {
            let k = Kernel::x().add(&Kernel::constant(100_000.0 + i as f32));
            bare_keys.push(KernelStore::intern(&k));
        }

        assert!(
            KernelStore::resolve(pinned_key).is_some(),
            "live pinned kernel must survive unpinned LRU churn"
        );
        assert!(
            KernelStore::resolve(bare_keys[0]).is_none(),
            "oldest bare intern should have been evicted by the unpinned LRU"
        );
        assert!(
            KernelStore::resolve(*bare_keys.last().unwrap()).is_some(),
            "most recent bare intern should remain resident"
        );
        assert!(KernelStore::stats().unpinned_resident <= KernelStore::stats().unpinned_capacity);

        drop(pinned_kernel);
        assert!(KernelStore::resolve(pinned_key).is_none());
    }

    #[test]
    fn expr_arena_pins_spliced_refs_after_source_kernel_drops() {
        let u = crate::Uniform::new(123.5).kernel();
        let body = Kernel::x().mul(&u).add(&Kernel::y());
        let key = body.term().key();

        let mut arena = crate::arena::ExprArena::new();
        let root = {
            let unit = body.by_ref();
            arena.splice_term(unit.term())
        };
        assert!(
            KernelStore::resolve(key).is_some(),
            "open ExprArena must keep spliced Ref pinned after source Kernel drops"
        );

        let cloned = arena.clone();
        arena.clear();
        assert!(
            KernelStore::resolve(key).is_some(),
            "cloned ExprArena must keep Ref pinned after original is cleared"
        );

        let rebuilt = Kernel::from_parts(cloned, root);
        assert!(
            KernelStore::resolve(key).is_some(),
            "Kernel built from ExprArena must retain pin after ExprArena drops"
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
    fn expr_arena_clear_releases_pinned_refs() {
        let u = crate::Uniform::new(456.25).kernel();
        let body = Kernel::x().add(&u);
        let key = body.term().key();

        let mut arena = crate::arena::ExprArena::new();
        {
            let unit = body.by_ref();
            let _ = arena.splice_term(unit.term());
        }
        assert!(KernelStore::resolve(key).is_some());
        arena.clear();
        assert!(
            KernelStore::resolve(key).is_none(),
            "clearing ExprArena must release its KernelPins"
        );
    }

    #[test]
    fn lift_applies_pins_leaves_in_arena_past_unpinned_lru_capacity() {
        let u_body = Kernel::x().mul(&Kernel::y()).add(&Kernel::constant(777.5));
        let named = u_body.by_ref();
        let mut arena = crate::arena::ExprArena::new();
        let mut acc = arena.push_const(0.0);
        // Exceed the default 256-entry unpinned LRU capacity to verify lifted
        // composites are pinned by the arena rather than the unpinned LRU.
        for i in 0..270u32 {
            let shifted = named.at(
                Kernel::x().add(&Kernel::constant(10_000.0 + i as f32)),
                Kernel::y(),
            );
            let node = arena.splice_term(shifted.term());
            acc = arena.push_binary(crate::kind::OpKind::Add, acc, node);
        }
        drop(named);

        let (_new_root, lifted) = crate::passes::lift_applies(&mut arena, acc);
        assert_eq!(lifted.len(), 270);
        let keys: Vec<KernelKey> = lifted.iter().map(|l| l.leaf).collect();
        for &key in &keys {
            assert!(
                KernelStore::resolve(key).is_some(),
                "lifted leaf {key:?} must stay pinned while arena is alive"
            );
        }

        drop(lifted);
        drop(arena);
        for &key in &keys {
            assert!(
                KernelStore::resolve(key).is_none(),
                "lifted leaf {key:?} must be reclaimed once arena drops"
            );
        }
    }
}
