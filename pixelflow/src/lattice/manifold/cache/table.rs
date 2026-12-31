//! A table of square kernels, each computed by the first reader that needs it.
use super::super::{Vec, std};
use super::{Arc, Claim, Kernel, Manifold, PIXEL_CENTER, Patch, PlaneRegion, Tiles};
use crate::lattice::EXACT_F32_INDEX;
use crate::{FastMathGuard, IndexRange};
use std::sync::{Mutex, MutexGuard};

/// Zero samples on every side of a slot, the reach of a bilinear tap at the
/// edge of its content.
const APRON: usize = 1;

/// Builds a slot's kernel. Whoever computes the slot calls it, so recording
/// one costs its author nothing.
type Recipe = Arc<dyn Fn() -> Kernel + Send + Sync>;

/// The slot nothing is recorded in. It is zero everywhere.
const BLANK: usize = 0;

/// Square kernels tabulated side by side, for a kernel that gathers from all
/// of them.
///
/// [`Self::insert`] records what belongs in the next free slot and computes
/// nothing. [`Self::fill`] computes the slots a reader names that are not
/// ready. Many threads may do either while others gather from the table. A
/// thread that needs a slot another has started computes it as well.
///
/// Slots are `side + 2` samples apart. Each holds `side × side` samples at
/// pixel centers inside a one-sample border of zeros. A slot is named by the
/// position of its first sample, `(x, y)`, in a grid that starts at the
/// table's corner. [`Self::blank`] names a slot that stays zero.
pub struct TileTable {
    side: usize,
    tiles: Tiles,
    // One entry per slot in use. An entry is empty once its slot is ready,
    // so finding none under the lock proves that the samples are visible.
    recipes: Mutex<Vec<Option<Recipe>>>,
}

impl TileTable {
    /// An empty table with `columns × rows` slots for kernels `side` samples
    /// across. The first slot is [`Self::blank`].
    ///
    /// # Panics
    ///
    /// Panics on an empty table, or on one of more than 2²⁴ samples. A
    /// kernel computes its gather indices in `f32`, and those are exact only
    /// up to there.
    #[must_use]
    pub fn new(side: usize, [columns, rows]: [usize; 2]) -> Self {
        assert!(side > 0 && columns > 0 && rows > 0, "empty tile table");
        let slot = side + 2 * APRON;
        let extent = [columns * slot, rows * slot];
        assert!(
            extent[0]
                .checked_mul(extent[1])
                .is_some_and(|len| len <= EXACT_F32_INDEX),
            "a tile table of {extent:?} samples exceeds the exactly \
             f32-indexable range (2^24)"
        );
        Self {
            side,
            tiles: Tiles::blank(extent, [slot; 2]),
            recipes: Mutex::new(alloc::vec![None]),
        }
    }

    /// Samples across and down, borders included.
    #[must_use]
    pub fn extent(&self) -> [usize; 2] {
        self.tiles.extent()
    }

    /// The slot that is zero everywhere.
    #[must_use]
    pub fn blank(&self) -> (f32, f32) {
        self.origin(BLANK)
    }

    /// Record that the kernel `recipe` builds belongs in the next free slot,
    /// and name the slot. `None` when the table is full.
    ///
    /// Several threads may call `recipe`, and it must build the same kernel
    /// for all of them.
    #[must_use]
    pub fn insert(
        &self,
        recipe: impl Fn() -> Kernel + Send + Sync + 'static,
    ) -> Option<(f32, f32)> {
        let mut recipes = self.recipes();
        let slot = recipes.len();
        if slot == self.tiles.count() {
            return None;
        }
        recipes.push(Some(Arc::new(recipe)));
        self.tiles.want(slot, self.side * self.side);
        Some(self.origin(slot))
    }

    /// Make the slots that `origins` name readable on this thread. Computes
    /// those that are not ready, compiling their kernels here, and never waits
    /// for a thread that is computing the same slot or the same program.
    ///
    /// # Panics
    ///
    /// Panics if an origin lies outside the table, or if a recorded kernel
    /// does not compile.
    pub fn fill(&self, origins: impl Iterator<Item = (f32, f32)> + Clone) {
        if self.tiles.complete() {
            return;
        }
        self.compute(origins.map(|origin| self.slot(origin)));
    }

    /// Append the slots among `origins` that are not ready to `missing`, each
    /// once. Computes nothing, so that several threads can [`fill`](Self::fill)
    /// different ones.
    ///
    /// # Panics
    ///
    /// Panics if an origin lies outside the table.
    pub fn missing(
        &self,
        origins: impl Iterator<Item = (f32, f32)>,
        missing: &mut Vec<(f32, f32)>,
    ) {
        if self.tiles.complete() {
            return;
        }
        missing.extend(origins.filter(|&origin| !self.tiles.ready(self.slot(origin))));
        missing.sort_unstable_by(|a, b| a.1.total_cmp(&b.1).then(a.0.total_cmp(&b.0)));
        missing.dedup();
    }

    /// Compute every recorded slot on this thread and copy the whole table,
    /// row by row.
    #[must_use]
    pub fn samples(&self) -> Vec<f32> {
        let used = self.recipes().len();
        self.compute(0..used);
        self.tiles.values().collect()
    }

    /// A table with twice the rows. Slots keep their names. Those that are
    /// ready are copied and the rest are recorded again. This table is left
    /// as it was, so whoever reads it carries on.
    ///
    /// # Panics
    ///
    /// Panics if the larger table would exceed the limit of [`Self::new`].
    #[must_use]
    pub fn grown(&self) -> Self {
        let rows = self.tiles.count() / self.tiles.columns();
        let larger = Self::new(self.side, [self.tiles.columns(), 2 * rows]);
        let recipes = self.recipes().clone();
        let mut samples = alloc::vec![0.; self.side * self.side];
        for (slot, recipe) in recipes.iter().enumerate() {
            larger.tiles.want(slot, samples.len());
            if recipe.is_none() {
                self.tiles.copy(self.content(slot), &mut samples);
                larger.tiles.publish(slot, self.patch(slot, &samples));
            }
        }
        *larger.recipes() = recipes;
        larger
    }

    /// Where the emitted code gathers from.
    pub(super) fn base(&self) -> usize {
        self.tiles.base()
    }

    fn recipes(&self) -> MutexGuard<'_, Vec<Option<Recipe>>> {
        self.recipes.lock().expect("tile table poisoned")
    }

    fn slot(&self, (x, y): (f32, f32)) -> usize {
        // Narrow division, since a frame asks for every cell it draws.
        let pitch = (self.side + 2 * APRON) as u32;
        let index = |x: f32| (x as u32 / pitch) as usize;
        index(y) * self.tiles.columns() + index(x)
    }

    fn origin(&self, slot: usize) -> (f32, f32) {
        let at = self.content(slot);
        (at.x0() as f32, at.y0() as f32)
    }

    fn content(&self, slot: usize) -> IndexRange {
        let at = self.tiles.range(slot);
        IndexRange::new(at.x0() + APRON, at.y0() + APRON, self.side, self.side)
    }

    fn patch<'a>(&self, slot: usize, samples: &'a [f32]) -> Patch<'a> {
        Patch {
            at: self.content(slot),
            samples,
            pitch: self.side,
        }
    }

    fn compute(&self, slots: impl Iterator<Item = usize> + Clone) {
        let mut started = false;
        for slot in slots.clone() {
            match self.tiles.claim(slot) {
                Claim::Ready => {}
                Claim::First => self.draw(slot),
                Claim::Started => started = true,
            }
        }
        if !started {
            return;
        }
        for slot in slots {
            if !self.tiles.ready(slot) {
                self.draw(slot);
            }
        }
    }

    fn draw(&self, slot: usize) {
        let recipe = self.recipes()[slot].clone();
        let Some(build) = recipe else {
            // Another worker finished it since the caller looked.
            return;
        };
        // SAFETY: the guard restores this thread's mode when it drops. Two
        // threads that compute one slot must treat subnormals alike.
        let _guard = unsafe { FastMathGuard::new() };
        let center = Kernel::constant(PIXEL_CENTER);
        let centered = build().at(Kernel::x().add(&center), Kernel::y().add(&center));
        let program = Manifold::compile(&centered, [self.side as u32; 2]);
        let mut samples = alloc::vec![0.; self.side * self.side];
        let region = PlaneRegion::from(IndexRange::new(0, 0, self.side, self.side));
        program.collapse_rows(region, &mut samples);
        self.tiles.publish(slot, self.patch(slot, &samples));
        let finished = self.recipes()[slot].take();
        // Freed here, after the lock, since a recipe can own large tables.
        drop(finished);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Lattice;

    const SIDE: usize = 18;

    /// A kernel whose samples differ from every other `k`'s, by sample.
    fn wave(k: usize) -> Kernel {
        Kernel::x()
            .add(&Kernel::y().mul(&Kernel::constant(100.)))
            .sqrt()
            .add(&Kernel::constant(k as f32))
    }

    fn baked(k: usize) -> Vec<f32> {
        Lattice::frame(SIDE, SIDE)
            .bake_pixels(&wave(k))
            .buffer()
            .to_vec()
    }

    /// The slot at `origin` with its border, as a reader sees it now.
    fn slot(table: &TileTable, (x, y): (f32, f32)) -> Vec<f32> {
        let mut out = alloc::vec![f32::NAN; (SIDE + 2) * (SIDE + 2)];
        let whole = IndexRange::new(x as usize - 1, y as usize - 1, SIDE + 2, SIDE + 2);
        table.tiles.copy(whole, &mut out);
        out
    }

    fn assert_slot_is(table: &TileTable, origin: (f32, f32), content: &[f32]) {
        for (i, value) in slot(table, origin).into_iter().enumerate() {
            let (x, y) = (i % (SIDE + 2), i / (SIDE + 2));
            let inside = (1..=SIDE).contains(&x) && (1..=SIDE).contains(&y);
            let expected = if inside {
                content[(y - 1) * SIDE + x - 1]
            } else {
                0.
            };
            assert_eq!(
                value.to_bits(),
                expected.to_bits(),
                "{origin:?} at {x}, {y}"
            );
        }
    }

    #[test]
    fn a_slot_is_computed_when_it_is_named_and_equals_the_bake() {
        let table = TileTable::new(SIDE, [2, 2]);
        let origins = [1, 2, 3].map(|k| table.insert(move || wave(k)).expect("room for three"));
        assert_eq!(
            table.insert(move || wave(4)),
            None,
            "the blank takes a slot"
        );
        table.fill([table.blank(), origins[1]].into_iter());
        assert_slot_is(&table, table.blank(), &[0.; SIDE * SIDE]);
        assert_slot_is(&table, origins[0], &[0.; SIDE * SIDE]);
        assert_slot_is(&table, origins[1], &baked(2));
        assert!(!table.tiles.complete());
        table.fill(origins.into_iter());
        for (k, origin) in origins.into_iter().enumerate() {
            assert_slot_is(&table, origin, &baked(k + 1));
        }
        assert!(table.tiles.complete());
        assert!(table.recipes().iter().all(Option::is_none));
    }

    #[test]
    fn a_slot_started_and_abandoned_is_computed_by_the_next_reader() {
        let table = TileTable::new(SIDE, [2, 2]);
        let origin = table.insert(move || wave(1)).expect("room");
        table.tiles.abandon();
        table.fill([origin].into_iter());
        assert_slot_is(&table, origin, &baked(1));
    }

    #[test]
    fn a_larger_table_copies_ready_slots_and_records_the_rest() {
        let table = TileTable::new(SIDE, [3, 1]);
        let ready = table.insert(move || wave(1)).expect("room");
        table.fill([ready].into_iter());
        let cold = table.insert(move || wave(2)).expect("room");
        table.tiles.abandon();
        let larger = table.grown();
        assert_eq!(larger.extent(), [table.extent()[0], 2 * table.extent()[1]]);
        assert_slot_is(&larger, ready, &baked(1));
        let next = larger.insert(move || wave(3)).expect("growth makes room");
        assert_eq!(
            table.insert(move || wave(4)),
            None,
            "the old table is still full"
        );
        larger.fill([cold, next].into_iter());
        assert_slot_is(&larger, cold, &baked(2));
        assert_slot_is(&larger, next, &baked(3));
        // A reader of the old table carries on by itself.
        assert_slot_is(&table, cold, &[0.; SIDE * SIDE]);
        table.fill([cold].into_iter());
        assert_slot_is(&table, cold, &baked(2));
    }

    #[test]
    fn readers_fill_while_another_thread_inserts() {
        const SLOTS: usize = 24;
        let table = TileTable::new(SIDE, [5, 5]);
        let expected: Vec<_> = (0..SLOTS).map(baked).collect();
        std::thread::scope(|scope| {
            let mut readers = Vec::new();
            for _ in 0..4 {
                let (tell, told) = std::sync::mpsc::channel();
                readers.push(tell);
                let (table, expected) = (&table, &expected);
                scope.spawn(move || {
                    let mut named = Vec::new();
                    for origin in told {
                        named.push(origin);
                        table.fill(named.iter().copied());
                        for (at, content) in named.iter().zip(expected) {
                            assert_slot_is(table, *at, content);
                        }
                    }
                });
            }
            for k in 0..SLOTS {
                let origin = table.insert(move || wave(k)).expect("room");
                for reader in &readers {
                    reader.send(origin).expect("a reader panicked");
                }
            }
        });
        assert!(table.tiles.complete());
    }
}
