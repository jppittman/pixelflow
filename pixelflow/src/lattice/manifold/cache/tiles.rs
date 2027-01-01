//! Storage that workers fill a tile at a time, with no owner and no waiting.
//!
//! A tile is cold, started or ready. Starting one is a hint to the others,
//! never exclusive ownership, so an abandoned tile stops nobody.
//!
//! ## Why a reader sees only finished tiles
//!
//! A filler stores a tile's samples `Relaxed` and then makes it ready with a
//! release. A reader that finds it ready with an acquire therefore sees every
//! sample. The reader that takes the [`Tiles::complete`] shortcut has the same
//! guarantee: each tile is subtracted from `missing` once, by a releasing
//! read-modify-write after it is ready, and an acquiring load of zero reads
//! from the end of that chain, so it synchronizes with all of them.
//!
//! Two workers that computed one tile store the same bits, and the second may
//! still be storing after the first made it ready. Every sample is atomic, so
//! that and a kernel gathering beside a tile being filled are both defined.
use super::super::Vec;
use crate::IndexRange;
use core::sync::atomic::{AtomicU8, AtomicU32, AtomicUsize, Ordering};

const COLD: u8 = 0;
const STARTED: u8 = 1;
const READY: u8 = 2;

/// Row-major samples of `extent`, cut into `tile`s from the origin.
pub(super) struct Tiles {
    extent: [usize; 2],
    tile: [usize; 2],
    samples: Vec<AtomicU32>,
    states: Vec<AtomicU8>,
    /// Samples wanted and not yet published.
    missing: AtomicUsize,
}

/// What a worker that needs a tile does about it.
pub(super) enum Claim {
    /// Nothing: it can be read.
    Ready,
    /// Compute it now.
    First,
    /// Compute whatever else is needed first, then this if it is still not ready.
    Started,
}

/// Samples to store at `at`, whose rows are `pitch` apart in `samples`.
pub(super) struct Patch<'a> {
    pub at: IndexRange,
    pub samples: &'a [f32],
    pub pitch: usize,
}

impl Tiles {
    /// Every tile is wanted and cold.
    #[cfg_attr(not(test), expect(dead_code, reason = "used by unit tests"))]
    pub(super) fn cold(extent: [usize; 2], tile: [usize; 2]) -> Self {
        Self::reserve(extent, tile, COLD)
    }

    /// Every tile is ready and zero until it is wanted.
    pub(super) fn blank(extent: [usize; 2], tile: [usize; 2]) -> Self {
        Self::reserve(extent, tile, READY)
    }

    fn reserve([w, h]: [usize; 2], [tw, th]: [usize; 2], state: u8) -> Self {
        let len = w.checked_mul(h).expect("tiled plane overflows usize");
        Self {
            extent: [w, h],
            tile: [tw, th],
            samples: (0..len).map(|_| AtomicU32::new(0)).collect(),
            states: (0..w.div_ceil(tw) * h.div_ceil(th))
                .map(|_| AtomicU8::new(state))
                .collect(),
            missing: AtomicUsize::new(if state == COLD { len } else { 0 }),
        }
    }

    pub(super) fn extent(&self) -> [usize; 2] {
        self.extent
    }

    pub(super) fn tile(&self) -> [usize; 2] {
        self.tile
    }

    pub(super) fn columns(&self) -> usize {
        self.extent[0].div_ceil(self.tile[0])
    }

    pub(super) fn count(&self) -> usize {
        self.states.len()
    }

    pub(super) fn len(&self) -> usize {
        self.samples.len()
    }

    /// Where the emitted code gathers from.
    pub(super) fn base(&self) -> usize {
        self.samples.as_ptr().expose_provenance()
    }

    pub(super) fn missing(&self) -> usize {
        self.missing.load(Ordering::Acquire)
    }

    /// Whether every tile this thread knows to be wanted can be read.
    pub(super) fn complete(&self) -> bool {
        self.missing() == 0
    }

    pub(super) fn ready(&self, index: usize) -> bool {
        self.states[index].load(Ordering::Acquire) == READY
    }

    pub(super) fn claim(&self, index: usize) -> Claim {
        if self.ready(index) {
            return Claim::Ready;
        }
        match self.states[index].compare_exchange(
            COLD,
            STARTED,
            Ordering::Acquire,
            Ordering::Acquire,
        ) {
            Ok(_) => Claim::First,
            Err(STARTED) => Claim::Started,
            Err(READY) => Claim::Ready,
            Err(_) => unreachable!("invalid tile state"),
        }
    }

    /// The samples `index` holds, clipped to the plane.
    pub(super) fn range(&self, index: usize) -> IndexRange {
        let [tw, th] = self.tile;
        let (col, row) = (index % self.columns(), index / self.columns());
        let [w, h] = self.extent;
        IndexRange::new(col * tw, row * th, tw, th).intersect(&IndexRange::new(0, 0, w, h))
    }

    /// Want `samples` more samples in a blank tile that no reader has been
    /// told of yet.
    pub(super) fn want(&self, index: usize, samples: usize) {
        self.missing.fetch_add(samples, Ordering::Relaxed);
        self.states[index].store(COLD, Ordering::Release);
    }

    /// Store a tile's samples and make it ready.
    pub(super) fn publish(&self, index: usize, patch: Patch<'_>) {
        if self.ready(index) {
            return;
        }
        let Patch { at, samples, pitch } = patch;
        for (row, line) in samples.chunks(pitch).take(at.rows()).enumerate() {
            let start = (at.y0() + row) * self.extent[0] + at.x0();
            for (cell, value) in self.samples[start..][..at.width()].iter().zip(line) {
                cell.store(value.to_bits(), Ordering::Relaxed);
            }
        }
        if self.states[index].swap(READY, Ordering::AcqRel) != READY {
            self.missing
                .fetch_sub(at.width() * at.rows(), Ordering::AcqRel);
        }
    }

    /// Copy the samples at `from`, row by row, into `out`.
    pub(super) fn copy(&self, from: IndexRange, out: &mut [f32]) {
        for (row, line) in out.chunks_exact_mut(from.width()).enumerate() {
            let start = (from.y0() + row) * self.extent[0] + from.x0();
            for (value, cell) in line.iter_mut().zip(&self.samples[start..]) {
                *value = f32::from_bits(cell.load(Ordering::Relaxed));
            }
        }
    }

    /// Every sample as it stands. A cold tile reads as zero.
    pub(super) fn values(&self) -> impl ExactSizeIterator<Item = f32> + '_ {
        self.samples
            .iter()
            .map(|word| f32::from_bits(word.load(Ordering::Relaxed)))
    }

    /// Announce every tile and compute none, as workers that stop here would.
    #[cfg(test)]
    pub(super) fn abandon(&self) {
        for state in &self.states {
            state
                .compare_exchange(COLD, STARTED, Ordering::Relaxed, Ordering::Relaxed)
                .unwrap_or_else(|state| state);
        }
    }
}
