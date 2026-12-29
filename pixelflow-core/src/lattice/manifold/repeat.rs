//! A repeated scalar pass sees a stream of bindings. A complete pull
//! depends only on the slots in its own link and the declared lattice.
//! Keep the last two projections so alternating values can reuse both.
use super::{Arc, Codes, Directory, Manifold, Owner, std};
use crate::{IndexRange, Lattice};
use alloc::{boxed::Box, collections::VecDeque, sync::Weak, vec::Vec};
use std::sync::{Mutex, OnceLock};

/// A sequence of complete scalar tables. Keep this alongside the programs
/// whose results will feed future frames. A one-off collapse needs no history.
///
/// The application supplies a shared byte budget for the sequence. Each pass
/// depends only on its own linked slots. An unrelated frame change leaves its
/// snapshot valid. Eviction never changes a previously returned snapshot.
pub struct FrameHistory {
    budget: usize,
    history: Mutex<History>,
}

const BINDINGS: usize = 2;
// Bound lookup work for a stream of unrelated single-cell programs.
const MAX_ENTRIES: usize = 2048;
type Samples = Arc<OnceLock<Arc<Vec<f32>>>>;

struct Entry {
    program: Weak<Codes>,
    scalars: Box<[u32]>,
    tables: Box<[Arc<Vec<f32>>]>,
    samples: Samples,
    bytes: usize,
}

struct History {
    recent: VecDeque<Entry>,
    available: usize,
}

struct Binding<'a> {
    program: &'a Arc<Codes>,
    scalars: &'a [f32],
    owners: &'a [Owner],
}

impl Binding<'_> {
    fn inputs(&self) -> impl Iterator<Item = &Arc<Vec<f32>>> {
        self.owners.iter().flatten()
    }

    fn bytes(&self, len: usize) -> Option<usize> {
        let mut bytes = size_of::<Entry>()
            .checked_add(len.checked_mul(size_of::<f32>())?)?
            .checked_add(size_of_val(self.scalars))?;
        for table in self.inputs() {
            bytes = bytes
                .checked_add(size_of::<Arc<Vec<f32>>>())?
                .checked_add(table.capacity().checked_mul(size_of::<f32>())?)?;
        }
        Some(bytes)
    }

    fn matches(&self, entry: &Entry) -> bool {
        // Captures and slot positions are fixed by the program. A fresh
        // table may have identical contents, including signed zero bits.
        entry
            .scalars
            .iter()
            .copied()
            .eq(self.scalars.iter().map(|x| x.to_bits()))
            && self.inputs().count() == entry.tables.len()
            && self.inputs().zip(entry.tables.iter()).all(|(a, b)| {
                Arc::ptr_eq(a, b)
                    || a.len() == b.len()
                        && a.iter()
                            .zip(b.iter())
                            .all(|(x, y)| x.to_bits() == y.to_bits())
            })
    }
}

impl History {
    const fn new(bytes: usize) -> Self {
        Self {
            recent: VecDeque::new(),
            available: bytes,
        }
    }

    fn reserve(&mut self, bind: Binding<'_>, bytes: usize) -> Samples {
        let id = Arc::as_ptr(bind.program);
        let mut prior = 0;
        for i in (0..self.recent.len()).rev() {
            let entry = &self.recent[i];
            if entry.program.strong_count() == 0 {
                self.evict(i);
                continue;
            }
            // The weak handle prevents address reuse without extending
            // the lifetime of compiled code or its captured assets.
            if entry.program.as_ptr() != id {
                continue;
            }
            if bind.matches(entry) {
                let hit = self.recent.remove(i).expect("recent binding");
                let samples = Arc::clone(&hit.samples);
                self.recent.push_back(hit);
                return samples;
            }
            prior += 1;
            if prior == BINDINGS {
                self.evict(i);
            }
        }
        while bytes > self.available || self.recent.len() >= MAX_ENTRIES {
            self.evict(0);
        }
        let samples = Samples::default();
        self.available -= bytes;
        self.recent.push_back(Entry {
            program: Arc::downgrade(bind.program),
            scalars: bind.scalars.iter().map(|x| x.to_bits()).collect(),
            tables: bind.inputs().cloned().collect(),
            samples: Arc::clone(&samples),
            bytes,
        });
        samples
    }

    fn evict(&mut self, i: usize) {
        self.available += self.recent.remove(i).expect("recent binding").bytes;
    }
}

impl FrameHistory {
    /// Limit retained sample storage, including the input tables referenced
    /// by each result. A zero budget always computes on demand.
    #[must_use]
    pub const fn new(bytes: usize) -> Self {
        Self {
            budget: bytes,
            history: Mutex::new(History::new(bytes)),
        }
    }

    /// Collapse a bound program at its declared extent and origin zero.
    /// The result can go directly into [crate::DiscreteParam::snapshot].
    ///
    /// # Panics
    /// As with [Lattice::collapse], all arguments must be bound.
    #[must_use]
    pub fn snapshot(&self, program: &Manifold) -> Arc<Vec<f32>> {
        let [w, h] = program.extent.map(|n| n as usize);
        let len = w.checked_mul(h).expect("sample count overflow");
        let range = IndexRange::new(0, 0, w, h);
        let draw = || {
            let mut out = alloc::vec![0.; len];
            Lattice::from_buffer(range, &mut out).collapse(program);
            Arc::new(out)
        };
        let Some(bind) = program.binding() else {
            return draw();
        };
        let Some(bytes) = bind.bytes(len).filter(|&n| n <= self.budget) else {
            return draw();
        };
        let samples = self
            .history
            .lock()
            .expect("sample history poisoned")
            .reserve(bind, bytes);
        // Never hold the history lock while running worker jobs. Concurrent
        // readers see only a completed snapshot, even during eviction.
        Arc::clone(samples.get_or_init(draw))
    }
}

impl Manifold {
    fn binding(&self) -> Option<Binding<'_>> {
        // A linked pass with frame inputs can have an empty resident
        // directory. Only producer planes add dependencies outside it.
        if self
            .cache
            .as_ref()
            .is_some_and(|resident| resident.count() != 0)
            || self.cover.is_some()
        {
            return None;
        }
        let owners = match &self.directory {
            Directory::Inline { owners, .. } => &owners[..],
            Directory::Shared(tables) | Directory::Scheduled { tables, .. } => &tables.owners,
            Directory::Open | Directory::Pages(_) => return None,
        };
        Some(Binding {
            program: &self.codes,
            scalars: self.uniforms.values().ok()?,
            owners,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::super::{DiscreteParam, PlaneCache};
    use super::*;
    use crate::{Kernel, Lattice, Uniform};

    #[test]
    fn alternating_projections_reuse_even_fresh_tables() {
        let p = DiscreteParam::new([4, 1]);
        let u = Uniform::new(0.);
        let field = p.nearest().add(&u.kernel());
        let program = Lattice::new([4, 1])
            .compile_samples(&field)
            .with_cached_planes(&PlaneCache::default(), &[p]);
        let frame = |offset, last| {
            let mut block = program.block();
            block.set(u, offset).unwrap();
            let data = Arc::new(alloc::vec![1., 2., 3., last]);
            program
                .with_uniforms(&block)
                .with_inputs(&[p.snapshot(data)])
        };
        let history = FrameHistory::new(1024);
        let a = history.snapshot(&frame(0., 4.));
        assert_eq!(*a, [1., 2., 3., 4.]);
        assert_eq!(*history.snapshot(&frame(5., 4.)), [6., 7., 8., 9.]);
        assert!(Arc::ptr_eq(&a, &history.snapshot(&frame(0., 4.))));
        assert_eq!(*history.snapshot(&frame(0., 8.)), [1., 2., 3., 8.]);
        assert_eq!(*a, [1., 2., 3., 4.]);
    }

    #[test]
    fn signed_zero_is_distinct_in_each_kind_of_slot() {
        let p = DiscreteParam::new([4, 1]);
        let u = Uniform::new(1.);
        let program = Lattice::new([4, 1]).compile_samples(&p.nearest().add(&u.kernel()));
        let frame = |scalar, last| {
            let mut block = program.block();
            block.set(u, scalar).unwrap();
            let data = Arc::new(alloc::vec![1., 2., 3., last]);
            program
                .with_uniforms(&block)
                .with_inputs(&[p.snapshot(data)])
        };
        let a = frame(0., 0.);
        let bind = a.binding().unwrap();
        let bytes = bind.bytes(4).unwrap();
        let mut history = History::new(bytes);
        history.reserve(bind, bytes);
        let entry = &history.recent[0];
        assert!(!frame(-0., 0.).binding().unwrap().matches(entry));
        assert!(!frame(0., -0.).binding().unwrap().matches(entry));
    }

    #[test]
    fn distinct_programs_and_independent_streams_never_alias() {
        let grid = Lattice::new([4, 1]);
        let pass = grid.compile_samples(&Kernel::x());
        let other = grid.compile(&Kernel::x());
        let stream = FrameHistory::new(1024);
        let first = stream.snapshot(&pass);
        assert_eq!(*first, [0.5, 1.5, 2.5, 3.5]);
        assert_eq!(*stream.snapshot(&other), [0., 1., 2., 3.]);
        assert!(Arc::ptr_eq(&first, &stream.snapshot(&pass)));
        assert!(!Arc::ptr_eq(
            &first,
            &FrameHistory::new(1024).snapshot(&pass)
        ));
        let none = FrameHistory::new(0);
        assert!(!Arc::ptr_eq(&none.snapshot(&pass), &none.snapshot(&pass)));
    }

    #[test]
    fn dropping_history_releases_inputs_while_queued_output_survives() {
        let p = DiscreteParam::new([4, 1]);
        let program = Lattice::new([4, 1]).compile_samples(&p.nearest());
        let values = Arc::new(alloc::vec![7.; 4]);
        let weak = Arc::downgrade(&values);
        let history = FrameHistory::new(1024);
        let out = history.snapshot(&program.with_inputs(&[p.snapshot(values)]));
        assert!(weak.upgrade().is_some());
        drop(history);
        assert!(weak.upgrade().is_none());
        assert_eq!(*out, [7.; 4]);
    }

    #[test]
    fn concurrent_readers_share_one_complete_snapshot() {
        let pass = Lattice::new([4, 1]).compile_samples(&Kernel::x());
        let history = FrameHistory::new(1024);
        let start = std::sync::Barrier::new(4);
        std::thread::scope(|scope| {
            let threads = [(); 4].map(|_| {
                scope.spawn(|| {
                    start.wait();
                    history.snapshot(&pass)
                })
            });
            for h in threads {
                let out = h.join().unwrap();
                assert_eq!(*out, [0.5, 1.5, 2.5, 3.5]);
                assert!(Arc::ptr_eq(&out, &history.snapshot(&pass)));
            }
        });
    }

    #[test]
    fn eviction_charges_retained_storage_and_releases_dead_bindings() {
        let p = DiscreteParam::new([4, 1]);
        let program = Lattice::new([4, 1]).compile_samples(&p.nearest());
        let mut data = Vec::with_capacity(256);
        data.extend([1., 2., 3., 4.]);
        let data = Arc::new(data);
        let old = Arc::downgrade(&data);
        let a = program.with_inputs(&[p.snapshot(data)]);
        let bind = a.binding().unwrap();
        let bytes = bind.bytes(4).unwrap();
        assert!(bytes >= (256 + 4) * size_of::<f32>());
        let mut history = History::new(bytes);
        history.reserve(bind, bytes);
        drop(a);
        assert!(old.upgrade().is_some());
        let b = program.with_inputs(&[p.snapshot(Arc::new(alloc::vec![5.; 4]))]);
        let bind = b.binding().unwrap();
        let next_bytes = bind.bytes(4).unwrap();
        history.reserve(bind, next_bytes);
        assert!(old.upgrade().is_none());
        assert_eq!(history.available, bytes - next_bytes);

        let code = Arc::downgrade(&program.codes);
        drop(b);
        drop(program);
        assert!(code.upgrade().is_none());
        let other = Lattice::new([4, 1]).compile_samples(&Kernel::x());
        let bind = other.binding().unwrap();
        let needed = bind.bytes(4).unwrap();
        history.reserve(bind, needed);
        assert_eq!(history.available, bytes - needed);
        assert_eq!(history.recent.len(), 1);
    }
}
