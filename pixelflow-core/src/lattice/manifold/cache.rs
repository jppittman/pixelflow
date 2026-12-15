//! Cached lattices are filled by collapsing their producer at the demanded
//! pixel-center origin. A lease covers all JIT reads, including masked lanes.
use super::super::materialize::domain::{Reader, readers};
use super::*;
use crate::IndexRange;
use pixelflow_search::runtime::tiles::resident_step;
use std::sync::{RwLockReadGuard, RwLockWriteGuard};

struct Plane {
    param: DiscreteParam,
    source: Manifold,
    tile: [usize; 2],
    pixels: Vec<f32>,
    ready: Vec<bool>,
    count: usize,
}

impl Plane {
    fn new(param: DiscreteParam, body: &Kernel, grid: [u32; 2]) -> Self {
        const TARGET: u32 = 16;
        let step = grid.map(|n| resident_step(n, TARGET));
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
            pixels: alloc::vec![0.;w*h],
            ready: alloc::vec![false;w.div_ceil(tw)*h.div_ceil(th)],
            count: 0,
        }
    }
    fn full(&self) -> bool {
        self.count == self.pixels.len()
    }

    fn fill(&mut self, rect: IndexRange) {
        let [w, h] = self.param.extent.map(|n| n as usize);
        let [tw, th] = self.tile;
        let rect = rect.intersect(&IndexRange::new(0, 0, w, h));
        if rect.is_empty() {
            return;
        }
        for row in rect.y0() / th..(rect.y0() + rect.rows()).div_ceil(th) {
            for col in rect.x0() / tw..(rect.x0() + rect.width()).div_ceil(tw) {
                let index = row * w.div_ceil(tw) + col;
                if self.ready[index] {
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
                self.source
                    .collapse_rows(region, &mut self.pixels[y * w + x..], w);
                self.ready[index] = true;
                self.count += width * rows;
            }
        }
    }
}

struct Input {
    slot: usize,
    plane: usize,
    reader: Reader,
}

impl Input {
    fn needed(&self, values: &[f32]) -> bool {
        self.reader.gates.iter().all(|g| g.admits(values))
    }
}

struct View {
    inputs: Vec<Input>,
    bases: Vec<usize>,
}

#[derive(Default)]
struct Storage {
    planes: Vec<Plane>,
    views: Vec<View>,
}

impl Storage {
    fn publish(&mut self) {
        for view in &mut self.views {
            for input in &view.inputs {
                view.bases[input.slot] =
                    self.planes[input.plane].pixels.as_ptr().expose_provenance();
            }
        }
    }
}

/// Storage lifetime shared by the variants of a compiled scene.
#[derive(Default, Clone)]
pub struct PlaneCache(Arc<RwLock<Storage>>);

impl PlaneCache {
    pub(crate) fn new(recipes: &[(DiscreteParam, Kernel, [u32; 2])]) -> Self {
        let planes = recipes
            .iter()
            .map(|(p, k, g)| Plane::new(*p, k, *g))
            .collect();
        Self(Arc::new(RwLock::new(Storage {
            planes,
            views: Vec::new(),
        })))
    }
    /// Join a fresh set of producers to a compiled scene before linking its view.
    #[must_use]
    pub fn sharing(self, common: &Self) -> Self {
        let extra = Arc::try_unwrap(self.0)
            .unwrap_or_else(|_| panic!("cache already shared"))
            .into_inner()
            .expect("poisoned cache");
        assert!(extra.views.is_empty(), "cannot move linked producers");
        common
            .0
            .write()
            .expect("poisoned cache")
            .planes
            .extend(extra.planes);
        common.clone()
    }
    /// Planes with at least one published tile.
    #[must_use]
    pub fn resident(&self) -> usize {
        self.0
            .read()
            .expect("poisoned cache")
            .planes
            .iter()
            .filter(|p| p.count > 0)
            .count()
    }
    /// Published and reserved scalar sample counts across all producers.
    #[must_use]
    pub fn samples(&self) -> (usize, usize) {
        self.0
            .read()
            .expect("poisoned cache")
            .planes
            .iter()
            .fold((0, 0), |(used, total), p| {
                (used + p.count, total + p.pixels.len())
            })
    }
    /// Supply complete tables to a backend that copies them at link time.
    #[must_use]
    pub fn capture(&self, field: &Kernel) -> Kernel {
        let mut state = self.0.write().expect("poisoned cache");
        let mut result = field.clone();
        let linked = field.linked();
        for p in &mut state.planes {
            if linked.buffers().iter().any(|d| p.param.matches(d)) {
                let [w, h] = p.param.extent.map(|n| n as usize);
                p.fill(IndexRange::new(0, 0, w, h));
                result = p.param.capture(result, Arc::from(&p.pixels[..]));
            }
        }
        state.publish();
        result
    }
}

pub(super) struct Resident {
    cache: PlaneCache,
    view: usize,
}

pub(super) struct Lease<'a>(RwLockReadGuard<'a, Storage>, usize);
impl Lease<'_> {
    pub(super) fn bases(&self) -> *const *const f32 {
        self.0.views[self.1].bases.as_ptr().cast()
    }
}

impl Resident {
    pub(super) fn lease(&self, values: &[f32], region: PlaneRegion) -> Lease<'_> {
        let state = self.cache.0.read().expect("poisoned cache");
        if state.views[self.view]
            .inputs
            .iter()
            .all(|p| state.planes[p.plane].full() || !p.needed(values))
        {
            return Lease(state, self.view);
        }
        drop(state);
        let mut state = self.cache.0.write().expect("poisoned cache");
        let Storage { planes, views } = &mut *state;
        for input in &mut views[self.view].inputs {
            let plane = &mut planes[input.plane];
            if plane.full() || !input.needed(values) {
                continue;
            }
            let extent = plane.param.extent.map(|n| n as usize);
            input
                .reader
                .window
                .visit(region, values, extent, |rect| plane.fill(rect));
        }
        state.publish();
        Lease(RwLockWriteGuard::downgrade(state), self.view)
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
        let mut state = cache.0.write().expect("poisoned cache");
        if state.planes.is_empty() {
            return self;
        }
        assert!(
            matches!(self.directory, Directory::Open) && self.cache.is_none(),
            "inputs already bound"
        );
        let keys: Vec<_> = state.planes.iter().map(|p| p.param.id).collect();
        let mut demand = readers(&self.codes.kernel, self.uniforms(), &keys);
        let mut inputs = Vec::new();
        for (slot, d) in self.codes.slots.iter().enumerate() {
            if self.codes.captured[slot].is_some() {
                continue;
            }
            let plane = state
                .planes
                .iter()
                .position(|p| p.param.matches(d))
                .expect("missing cache producer");
            inputs.push(Input {
                slot,
                plane,
                reader: demand.remove(&d.id).expect("cache input has no reader"),
            });
        }
        let bases = self.codes.captured.iter().map(|p| p.unwrap_or(0)).collect();
        let view = state.views.len();
        state.views.push(View { inputs, bases });
        state.publish();
        self.cache = Some(Arc::new(Resident {
            cache: cache.clone(),
            view,
        }));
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
