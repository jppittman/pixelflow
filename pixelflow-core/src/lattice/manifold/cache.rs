//! Cached lattices are filled by collapsing their producer at the demanded
//! pixel-center origin. Workers publish complete tiles independently.
use super::super::materialize::domain::{Reader, readers};
use super::*;
use crate::IndexRange;
use core::sync::atomic::{AtomicU8, AtomicU32, AtomicUsize, Ordering};
use pixelflow_search::runtime::tiles::resident_step;

mod resident;
use pixelflow_search::egraph::decision::SearchModel;

const SIDE: usize = 16;

// Monotone for the lifetime of a plane. STARTED is a scheduling hint,
// never exclusive ownership. Any reader can finish an abandoned tile.
const COLD: u8 = 0;
const STARTED: u8 = 1;
const READY: u8 = 2;

pub(super) struct Plane {
    extent: [u32; 2],
    source: Manifold,
    tile: [usize; 2],
    edges: Edges,
    pixels: Vec<AtomicU32>,
    states: Vec<AtomicU8>,
    count: AtomicUsize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Source {
    Rows,
    Bounded,
    Extracted,
}

#[derive(Clone, Copy)]
enum Edges {
    /// Each edge shape has its own entry.
    Partial,
    /// The producer extends the domain. Only publish requested cells.
    Padded,
}

/// The ordinary lattice shapes for a plane of `grid` samples. A full
/// tile comes first, then each partial tile the grid's edges leave.
/// A linked full tile that fits the plane can also cover its edges.
///
/// One statement of the tiling, read by the cache and by whatever compiles a
/// producer ahead of time, so the two cannot disagree about which code a
/// plane asks for.
#[must_use]
pub fn producer_shapes(grid: [u32; 2]) -> Vec<[u32; 2]> {
    let step = Plane::step(grid);
    let mut shapes = alloc::vec![step];
    for x in [step[0], grid[0] % step[0]] {
        for y in [step[1], grid[1] % step[1]] {
            if x != 0 && y != 0 && [x, y] != step {
                shapes.push([x, y]);
            }
        }
    }
    shapes
}

impl Plane {
    pub(super) fn step(grid: [u32; 2]) -> [u32; 2] {
        grid.map(|n| resident_step(n, SIDE as u32))
    }

    fn new(body: &Kernel, grid: [u32; 2], source: Source) -> Self {
        let (compile, linked): (RegionCompiler, _) = match source {
            Source::Rows => (jit_cache::compile, None),
            Source::Bounded => (
                jit_cache::compile,
                jit_cache::linked_tile(body, [SIDE as u32; 2]),
            ),
            Source::Extracted => (jit_cache::compile_extracted, None),
        };
        let (shapes, edges) = match linked {
            Some(tile) => (alloc::vec![tile], Edges::Padded),
            None => (producer_shapes(grid), Edges::Partial),
        };
        let mut shapes = shapes.into_iter();
        let step = shapes.next().expect("a plane has a whole tile");
        let [w, h] = grid.map(|n| n as usize);
        let [tw, th] = step.map(|n| n as usize);
        Self {
            extent: grid,
            source: Manifold::regions_with(body, step, shapes, compile),
            tile: [tw, th],
            edges,
            pixels: (0..w * h).map(|_| AtomicU32::new(0)).collect(),
            states: (0..w.div_ceil(tw) * h.div_ceil(th))
                .map(|_| AtomicU8::new(COLD))
                .collect(),
            count: AtomicUsize::new(0),
        }
    }
    fn full(&self) -> bool {
        self.count.load(Ordering::Acquire) == self.pixels.len()
    }

    fn fill(&self, rect: IndexRange, mut defer: impl FnMut(usize)) {
        let [w, h] = self.extent.map(|n| n as usize);
        let [tw, th] = self.tile;
        let rect = rect.intersect(&IndexRange::new(0, 0, w, h));
        if rect.is_empty() {
            return;
        }
        for row in rect.y0() / th..(rect.y0() + rect.rows()).div_ceil(th) {
            for col in rect.x0() / tw..(rect.x0() + rect.width()).div_ceil(tw) {
                let index = row * w.div_ceil(tw) + col;
                let state = &self.states[index];
                if state.load(Ordering::Acquire) == READY {
                    continue;
                }
                match state.compare_exchange(COLD, STARTED, Ordering::Acquire, Ordering::Acquire) {
                    Ok(_) => self.compute(index),
                    Err(STARTED) => defer(index),
                    Err(READY) => {}
                    Err(_) => unreachable!("invalid tile state"),
                }
            }
        }
    }

    fn finish(&self, index: usize) {
        if self.states[index].load(Ordering::Acquire) != READY {
            self.compute(index);
        }
    }

    fn compute(&self, index: usize) {
        let [w, h] = self.extent.map(|n| n as usize);
        let [tw, th] = self.tile;
        let cols = w.div_ceil(tw);
        let (col, row) = (index % cols, index / cols);
        let state = &self.states[index];
        let (x, y) = (col * tw, row * th);
        let width = tw.min(w - x);
        let rows = th.min(h - y);
        let (rw, rh) = match self.edges {
            Edges::Padded => (tw, th),
            Edges::Partial => (width, rows),
        };
        let region = PlaneRegion {
            width: rw,
            rows: rh,
            origin: [x as f32 + PIXEL_CENTER, y as f32 + PIXEL_CENTER],
            pixel_row: None,
        };
        let mut scratch = [0.; SIDE * SIDE];
        self.source.collapse_rows(region, &mut scratch, rw);
        if state.load(Ordering::Acquire) == READY {
            return;
        }
        // Concurrent misses evaluate the same closed program at the
        // same origin. They can repeat identical stores. Even masked
        // JIT lanes can gather a cold word, so every store is atomic.
        for dy in 0..rows {
            let base = (y + dy) * w + x;
            let start = dy * rw;
            for dx in 0..width {
                self.pixels[base + dx].store(scratch[start + dx].to_bits(), Ordering::Relaxed);
            }
        }
        // Publish only after all rows. The count's acquire/release
        // chain carries every tile's writes to the full-plane shortcut.
        if state.swap(READY, Ordering::AcqRel) != READY {
            self.count.fetch_add(width * rows, Ordering::AcqRel);
        }
    }
}

struct Input {
    plane: Arc<Plane>,
    reader: Reader,
}

impl Input {
    fn needed(&self, values: &[f32]) -> bool {
        self.reader.gates.iter().all(|g| g.admits(values))
    }
}

/// Storage lifetime shared by the variants of a compiled scene.
#[derive(Default, Clone)]
pub struct PlaneCache(Arc<[Binding]>);

#[derive(Clone)]
struct Binding {
    param: DiscreteParam,
    plane: Arc<Plane>,
}

impl PlaneCache {
    #[cfg(test)]
    fn new(recipes: &[(DiscreteParam, Kernel, [u32; 2])]) -> Self {
        Self::build(recipes, Source::Rows, None)
    }

    pub(crate) fn planned(
        recipes: &[(DiscreteParam, Kernel, [u32; 2])],
        bounded: bool,
        reuse: Option<&SearchModel>,
    ) -> Self {
        let source = if bounded {
            Source::Bounded
        } else {
            Source::Rows
        };
        Self::build(recipes, source, reuse)
    }

    pub(super) fn extracted(recipes: &[(DiscreteParam, Kernel, [u32; 2])]) -> Self {
        Self::build(recipes, Source::Extracted, None)
    }

    fn build(
        recipes: &[(DiscreteParam, Kernel, [u32; 2])],
        source: Source,
        reuse: Option<&SearchModel>,
    ) -> Self {
        Self(
            recipes
                .iter()
                .map(|(p, k, g)| {
                    assert_eq!(p.extent, *g, "plane and destination extents differ");
                    assert!(
                        k.link_signature()
                            .expanded
                            .uniforms
                            .iter()
                            .all(|d| d.default.is_some()),
                        "a cached producer must have all its arguments bound"
                    );
                    Binding {
                        param: *p,
                        plane: match reuse {
                            Some(model) => resident::obtain(k, *g, source, model),
                            None => Arc::new(Plane::new(k, *g, source)),
                        },
                    }
                })
                .collect(),
        )
    }

    /// Share common producers while keeping variant-specific inputs local.
    #[must_use]
    pub fn sharing(self, common: &Self) -> Self {
        Self(common.0.iter().chain(self.0.iter()).cloned().collect())
    }

    /// Planes with at least one published tile.
    #[must_use]
    pub fn resident(&self) -> usize {
        self.0
            .iter()
            .filter(|p| p.plane.count.load(Ordering::Acquire) > 0)
            .count()
    }
    /// Published and reserved scalar sample counts across all producers.
    #[must_use]
    pub fn samples(&self) -> (usize, usize) {
        self.0.iter().fold((0, 0), |(used, total), p| {
            (
                used + p.plane.count.load(Ordering::Acquire),
                total + p.plane.pixels.len(),
            )
        })
    }
    /// Supply complete tables to a backend that copies them at link time.
    #[must_use]
    pub fn capture(&self, field: &Kernel) -> Kernel {
        self.capture_with(field, |count, fill| {
            if count == 1 {
                fill(0);
                return;
            }
            let workers = std::thread::available_parallelism()
                .expect("capture worker count")
                .get()
                .min(count);
            std::thread::scope(|scope| {
                let run = |i| (i..count).step_by(workers).for_each(fill);
                for i in 1..workers {
                    scope.spawn(move || run(i));
                }
                run(0);
            });
        })
    }

    pub(super) fn capture_with(
        &self,
        field: &Kernel,
        dispatch: impl FnOnce(usize, &(dyn Fn(usize) + Sync)),
    ) -> Kernel {
        let mut result = field.clone();
        let linked = field.linked();
        let needed: Vec<_> = self
            .0
            .iter()
            .filter(|p| linked.buffers().iter().any(|d| p.param.matches(d)))
            .collect();
        // Only full-table consumers need a barrier here. Row rendering
        // continues to publish individual tiles on demand.
        let pending: Vec<_> = needed.iter().copied().filter(|p| !p.plane.full()).collect();
        if !pending.is_empty() {
            dispatch(pending.len(), &|index| {
                let p = pending[index];
                let [w, h] = p.param.extent.map(|n| n as usize);
                p.plane
                    .fill(IndexRange::new(0, 0, w, h), |i| p.plane.finish(i));
            });
            // Publication precedes the accounting increment on a racing worker.
            assert!(
                pending.iter().all(|p| p
                    .plane
                    .states
                    .iter()
                    .all(|s| s.load(Ordering::Acquire) == READY)),
                "incomplete GPU capture"
            );
        }
        for p in needed {
            result = p.param.capture(
                result,
                p.plane
                    .pixels
                    .iter()
                    .map(|word| f32::from_bits(word.load(Ordering::Relaxed)))
                    .collect(),
            );
        }
        result
    }
}

pub(super) struct Resident {
    inputs: Vec<Input>,
    bases: Vec<usize>,
}

impl Resident {
    pub(super) fn bases(&self, values: &[f32], region: PlaneRegion) -> *const *const f32 {
        if let Some(first) = self
            .inputs
            .iter()
            .position(|p| !p.plane.full() && p.needed(values))
        {
            self.populate(first, values, region);
        }
        self.bases.as_ptr().cast()
    }

    #[inline(never)]
    fn populate(&self, first: usize, values: &[f32], region: PlaneRegion) {
        // Continue across planes before rechecking overlapping requests.
        // A full batch drains in encounter order so the oldest tile gets
        // checked first. No allocation, waiting or repeated projection.
        const BATCH: usize = 64;
        let mut pending = [None; BATCH];
        let mut len = 0;
        for input in &self.inputs[first..] {
            let plane = input.plane.as_ref();
            if plane.full() || !input.needed(values) {
                continue;
            }
            let extent = plane.extent.map(|n| n as usize);
            input.reader.window.visit(region, values, extent, |rect| {
                plane.fill(rect, |index| {
                    pending[len] = Some((plane, index));
                    len += 1;
                    if len == BATCH {
                        for (p, i) in pending.iter().flatten() {
                            p.finish(*i);
                        }
                        len = 0;
                    }
                });
            });
        }
        for (p, i) in pending[..len].iter().flatten() {
            p.finish(*i);
        }
    }
}

impl Manifold {
    /// Attach selected producers before taking snapshots. Each worker asks
    /// for the image of its own region under the final program's reads.
    #[must_use]
    pub fn with_cache(mut self, cache: &PlaneCache) -> Self {
        if self.codes.parameters == 0 {
            return self;
        }
        if cache.0.is_empty() {
            return self;
        }
        assert!(
            matches!(self.directory, Directory::Open) && self.cache.is_none(),
            "inputs already bound"
        );
        let keys: Vec<_> = cache.0.iter().map(|p| p.param.id).collect();
        let mut demand = readers(&self.codes.kernel, self.uniforms(), &keys);
        let mut inputs = Vec::new();
        let mut bases: Vec<_> = self.codes.captured.iter().map(|p| p.unwrap_or(0)).collect();
        for (slot, d) in self.codes.slots.iter().enumerate() {
            if self.codes.captured[slot].is_some() {
                continue;
            }
            let plane = cache
                .0
                .iter()
                .find(|p| p.param.matches(d))
                .map(|binding| &binding.plane)
                .expect("missing cache producer");
            bases[slot] = plane.pixels.as_ptr().expose_provenance();
            inputs.push(Input {
                plane: plane.clone(),
                reader: demand.remove(&d.id).expect("cache input has no reader"),
            });
        }
        self.cache = Some(Arc::new(Resident { inputs, bases }));
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capture_fills_only_referenced_planes_and_preserves_their_slots() {
        let grid = [37, 43];
        let [x, y, unused] = [(); 3].map(|_| DiscreteParam::new(grid));
        let cache = PlaneCache::new(&[
            (y, Kernel::y(), grid),
            (unused, Kernel::constant(-1.), grid),
            (x, Kernel::x(), grid),
        ]);
        let field = x.nearest().sub(&y.nearest());
        for _ in 0..2 {
            let captured = cache.capture(&field);
            assert_eq!(cache.samples(), (2 * 37 * 43, 3 * 37 * 43));
            let m = Manifold::compile(&captured, [1, 1]);
            assert_eq!(m.eval_at(36.5, 42.5), -6.);
            assert_eq!(m.eval_at(20.5, 0.5), 20.);
        }
    }

    #[test]
    fn abandoned_starts_finish_in_bounded_batches_including_the_tail() {
        // Simulate every other producer being descheduled after announcing
        // work. This region needs more than one batch and includes short edges.
        let grid = [137, 139];
        let p = DiscreteParam::new(grid);
        let cache = PlaneCache::new(&[(p, Kernel::x().add(&Kernel::y()), grid)]);
        for tile in &cache.0[0].plane.states {
            tile.store(STARTED, Ordering::Relaxed);
        }
        let program = Manifold::compile(&p.nearest(), grid).with_cache(&cache);
        let mut out = alloc::vec![0.; 137 * 139];
        program.collapse_rows(PlaneRegion::rows(137, 0, 139), &mut out, 137);
        assert_eq!(cache.samples(), (out.len(), out.len()));
        for (i, &value) in out.iter().enumerate() {
            assert_eq!(value, (i % 137 + i / 137 + 1) as f32);
        }
    }

    #[test]
    fn padded_edge_keeps_its_global_coordinates_and_its_own_cells() {
        let grid = [19, 23];
        let body = Kernel::x().add(&Kernel::y().mul(&Kernel::constant(64.)));
        let mut plane = Plane::new(&body, grid, Source::Rows);
        assert_eq!(plane.tile, [16, 16]);
        plane.edges = Edges::Padded;
        let request = |rect| plane.fill(rect, |_| panic!("single owner of each tile"));
        request(IndexRange::new(18, 22, 1, 1));
        // Only the lower right 3 by 7 cells were requested. The producer
        // also evaluated padding, which has no destination.
        assert_eq!(plane.count.load(Ordering::Acquire), 3 * 7);
        let check = |complete: bool| {
            for (i, cell) in plane.pixels.iter().enumerate() {
                let (x, y) = (i % 19, i / 19);
                let expected = if complete || (x >= 16 && y >= 16) {
                    x as f32 + 0.5 + (y as f32 + 0.5) * 64.
                } else {
                    0.
                };
                assert_eq!(cell.load(Ordering::Relaxed), expected.to_bits(), "{x}, {y}");
            }
        };
        check(false);
        request(IndexRange::new(0, 0, 19, 23));
        assert!(plane.full());
        check(true);
    }

    #[test]
    fn a_busy_tile_leaves_other_tiles_available() {
        let grid = [32, 16];
        let plane = Plane::new(&Kernel::x(), grid, Source::Rows);
        plane.states[0].store(STARTED, Ordering::Relaxed);
        let mut deferred = None;
        plane.fill(IndexRange::new(0, 0, 32, 16), |i| {
            assert!(deferred.replace(i).is_none());
        });
        assert_eq!(deferred, Some(0));
        assert_eq!(plane.states[1].load(Ordering::Acquire), READY);
        assert_eq!(plane.count.load(Ordering::Acquire), 256);
        plane.finish(0);
        plane.finish(0);
        assert!(plane.full());
    }

    #[test]
    fn overlapping_workers_publish_one_copy_of_each_tail_tile() {
        let grid = [37, 43];
        let source = Kernel::x().add(&Kernel::y().mul(&Kernel::constant(100.)));
        let p = DiscreteParam::new(grid);
        let cache = PlaneCache::new(&[(p, source, grid)]);
        let program = Manifold::compile_regions(&p.nearest(), [37, 8], []).with_cache(&cache);
        std::thread::scope(|scope| {
            for top in [35, 35, 34, 33] {
                let program = &program;
                scope.spawn(move || {
                    let mut out = [0.; 37 * 8];
                    program.collapse_rows(PlaneRegion::rows(37, top, 8), &mut out, 37);
                    for (i, value) in out.into_iter().enumerate() {
                        let expected = (i % 37) as f32 + 0.5 + 100. * ((top + i / 37) as f32 + 0.5);
                        assert_eq!(value, expected);
                    }
                });
            }
        });
        assert_eq!(cache.samples(), (37 * 11, 37 * 43));
    }

    #[test]
    fn bilinear_reads_cross_tile_boundaries_and_clamp_offscreen() {
        let grid = [64; 2];
        let p = DiscreteParam::new(grid);
        let cache = PlaneCache::new(&[(p, Kernel::x().add(&Kernel::y()), grid)]);
        let read = p.bilinear().at(
            Kernel::x().sub(&Kernel::constant(0.5)),
            Kernel::y().sub(&Kernel::constant(0.5)),
        );
        let program = Manifold::compile(&read, [1; 2]).with_cache(&cache);
        assert_eq!(program.eval_at(16., 16.), 32.);
        assert_eq!(cache.samples(), (32 * 32, 64 * 64));
        assert_eq!(program.eval_at(-20., 90.), 64.);
        assert_eq!(cache.samples(), (32 * 32 + 16 * 16, 64 * 64));
    }

    #[test]
    fn reuse_validates_every_capture_bit_and_keeps_slots_local() {
        let grid = [8, 8];
        let input = DiscreteParam::new(grid);
        let first = DiscreteParam::new(grid);
        let next = DiscreteParam::new(grid);
        let body = |word: u32| {
            let mut pixels = alloc::vec![0.;64];
            // Absent from the sparse rejection digest.
            pixels[1] = f32::from_bits(word);
            input.capture(input.nearest(), Arc::from(pixels))
        };
        let make = |slot, word, model| {
            PlaneCache::planned(
                &[(slot, body(word), grid)],
                false,
                Some(&SearchModel {
                    calls: model,
                    ..SearchModel::default()
                }),
            )
        };
        let base = SearchModel::production().calls;
        let original = make(first, 0, base);
        let shared = make(next, 0, base);
        let same = |cache: &PlaneCache| Arc::ptr_eq(&original.0[0].plane, &cache.0[0].plane);
        assert!(same(&shared));
        assert!(!same(&make(next, (-0f32).to_bits(), base)));
        let n1 = make(first, 0x7fc0_0001, base);
        let n2 = make(next, 0x7fc0_0002, base);
        let n3 = make(next, 0x7fc0_0001, base);
        assert!(!Arc::ptr_eq(&n1.0[0].plane, &n2.0[0].plane));
        assert!(Arc::ptr_eq(&n1.0[0].plane, &n3.0[0].plane));
        let mut overpriced = base;
        overpriced.reuse.compare_bytes = u32::MAX;
        assert!(!same(&make(next, 0, overpriced)));
        let out = Manifold::compile(&next.nearest(), grid).with_cache(&shared);
        assert_eq!(out.eval_at(1.5, 0.5).to_bits(), 0);
        assert_eq!(original.samples(), (64, 64));
    }

    #[test]
    fn cached_planes_are_weak_and_distinguish_uniform_defaults_and_domains() {
        let grid = [8, 8];
        let p = DiscreteParam::new(grid);
        let make = |default: f32, source| {
            let expr = Kernel::x().add(&crate::Uniform::new(default).kernel());
            PlaneCache::build(&[(p, expr, grid)], source, Some(SearchModel::production()))
        };
        let prior = {
            let a = make(0., Source::Rows);
            let b = make(-0., Source::Rows);
            let c = make(0., Source::Bounded);
            let d = make(0., Source::Rows);
            assert!(!Arc::ptr_eq(&a.0[0].plane, &b.0[0].plane));
            assert!(!Arc::ptr_eq(&a.0[0].plane, &c.0[0].plane));
            assert!(Arc::ptr_eq(&a.0[0].plane, &d.0[0].plane));
            Arc::downgrade(&a.0[0].plane)
        };
        assert!(prior.upgrade().is_none());
    }
}
