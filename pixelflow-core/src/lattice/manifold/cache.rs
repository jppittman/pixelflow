//! Cached lattices are filled by collapsing their producer at the demanded
//! pixel-center origin. Workers publish complete tiles independently.
use super::super::materialize::domain::{Reader, readers};
use super::*;
use crate::IndexRange;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use pixelflow_search::runtime::tiles::resident_step;

const SIDE: usize = 16;

struct Plane {
    param: DiscreteParam,
    source: Manifold,
    tile: [usize; 2],
    pixels: Vec<AtomicU32>,
    ready: Vec<AtomicBool>,
    count: AtomicUsize,
}

impl Plane {
    fn new(param: DiscreteParam, body: &Kernel, grid: [u32; 2]) -> Self {
        let step = grid.map(|n| resident_step(n, SIDE as u32));
        let [w, h] = grid.map(|n| n as usize);
        let [tw, th] = step.map(|n| n as usize);
        let mut shapes = Vec::new();
        for x in [step[0], grid[0] % step[0]] {
            for y in [step[1], grid[1] % step[1]] {
                if x != 0 && y != 0 && [x, y] != step {
                    shapes.push([x, y]);
                }
            }
        }
        Self {
            param,
            source: Manifold::compile_regions(body, step, shapes),
            tile: [tw, th],
            pixels: (0..w * h).map(|_| AtomicU32::new(0)).collect(),
            ready: (0..w.div_ceil(tw) * h.div_ceil(th))
                .map(|_| AtomicBool::new(false))
                .collect(),
            count: AtomicUsize::new(0),
        }
    }
    fn full(&self) -> bool {
        self.count.load(Ordering::Acquire) == self.pixels.len()
    }

    fn fill(&self, rect: IndexRange) {
        let [w, h] = self.param.extent.map(|n| n as usize);
        let [tw, th] = self.tile;
        let rect = rect.intersect(&IndexRange::new(0, 0, w, h));
        if rect.is_empty() {
            return;
        }
        for row in rect.y0() / th..(rect.y0() + rect.rows()).div_ceil(th) {
            for col in rect.x0() / tw..(rect.x0() + rect.width()).div_ceil(tw) {
                let index = row * w.div_ceil(tw) + col;
                let ready = &self.ready[index];
                if ready.load(Ordering::Acquire) {
                    continue;
                }
                let (x, y) = (col * tw, row * th);
                let width = tw.min(w - x);
                let rows = th.min(h - y);
                let region = PlaneRegion {
                    width,
                    rows,
                    origin: [x as f32 + PIXEL_CENTER, y as f32 + PIXEL_CENTER],
                    pixel_row: None,
                };
                let mut scratch = [0.; SIDE * SIDE];
                self.source.collapse_rows(region, &mut scratch, width);
                if ready.load(Ordering::Acquire) {
                    continue;
                }
                // Concurrent misses evaluate the same closed program at the
                // same origin. They can repeat identical stores. Even masked
                // JIT lanes can gather a cold word, so every store is atomic.
                for dy in 0..rows {
                    let base = (y + dy) * w + x;
                    for dx in 0..width {
                        self.pixels[base + dx]
                            .store(scratch[dy * width + dx].to_bits(), Ordering::Relaxed);
                    }
                }
                // Publish only after all rows. The count's acquire/release
                // chain carries every tile's writes to the full-plane shortcut.
                if !ready.swap(true, Ordering::AcqRel) {
                    self.count.fetch_add(width * rows, Ordering::AcqRel);
                }
            }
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
pub struct PlaneCache(Arc<[Arc<Plane>]>);

impl PlaneCache {
    pub(crate) fn new(recipes: &[(DiscreteParam, Kernel, [u32; 2])]) -> Self {
        Self(
            recipes
                .iter()
                .map(|(p, k, g)| Arc::new(Plane::new(*p, k, *g)))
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
            .filter(|p| p.count.load(Ordering::Acquire) > 0)
            .count()
    }
    /// Published and reserved scalar sample counts across all producers.
    #[must_use]
    pub fn samples(&self) -> (usize, usize) {
        self.0.iter().fold((0, 0), |(used, total), p| {
            (
                used + p.count.load(Ordering::Acquire),
                total + p.pixels.len(),
            )
        })
    }
    /// Supply complete tables to a backend that copies them at link time.
    #[must_use]
    pub fn capture(&self, field: &Kernel) -> Kernel {
        let mut result = field.clone();
        let linked = field.linked();
        for p in self.0.iter() {
            if linked.buffers().iter().any(|d| p.param.matches(d)) {
                let [w, h] = p.param.extent.map(|n| n as usize);
                p.fill(IndexRange::new(0, 0, w, h));
                result = p.param.capture(
                    result,
                    p.pixels
                        .iter()
                        .map(|word| f32::from_bits(word.load(Ordering::Relaxed)))
                        .collect(),
                );
            }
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
        for input in &self.inputs {
            let plane = &input.plane;
            if plane.full() || !input.needed(values) {
                continue;
            }
            let extent = plane.param.extent.map(|n| n as usize);
            input
                .reader
                .window
                .visit(region, values, extent, |rect| plane.fill(rect));
        }
        self.bases.as_ptr().cast()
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
}
