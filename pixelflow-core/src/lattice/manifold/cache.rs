//! Cached lattices are filled by collapsing their producer at the demanded
//! pixel-center origin. Workers publish complete tiles independently.
use super::super::materialize::domain::{Reader, readers};
use super::*;
use crate::IndexRange;
use core::sync::atomic::{AtomicU8, AtomicU32, AtomicUsize, Ordering};
use pixelflow_search::runtime::tiles::resident_step;

mod layout;
pub(crate) use layout::ProgramLayout;
mod resident;

/// A platform producer may share a physical plane with other platform
/// schedules. An explicit policy shares only inside its own frame plan,
/// including its guarded variant. Two equal tables can have different
/// live scheduling callbacks, so their coefficients cannot key this cache.
#[derive(Clone, Copy)]
pub(crate) enum Reuse<'a> {
    Platform(&'a SearchModel),
    Scheduled(&'a Arc<SearchModel>),
}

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
pub(crate) enum Source {
    Rows,
    Bounded,
    Extracted,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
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

/// A producer and the physical grid required by its reader.
struct Producer<'a> {
    body: &'a Kernel,
    grid: [u32; 2],
    source: Source,
}

impl Plane {
    pub(super) fn step(grid: [u32; 2]) -> [u32; 2] {
        grid.map(|n| resident_step(n, SIDE as u32))
    }

    #[cfg(test)]
    fn new(body: &Kernel, grid: [u32; 2], source: Source) -> Self {
        Self::compile(
            Producer { body, grid, source },
            None,
            &jit_cache::FrameImages::new(None),
        )
    }

    fn compile(
        Producer { body, grid, source }: Producer<'_>,
        schedule: Option<&Arc<SearchModel>>,
        images: &jit_cache::FrameImages<'_>,
    ) -> Self {
        let padded = match source {
            Source::Bounded => images.padded(
                body,
                grid,
                pixelflow_codegen::jit_cache::Padding {
                    limit: [SIDE as u32; 2],
                    step: Self::step(grid),
                },
            ),
            Source::Rows | Source::Extracted => None,
        };
        let (shapes, edges) = match &padded {
            Some((tile, _)) => (alloc::vec![*tile], Edges::Padded),
            None => (producer_shapes(grid), Edges::Partial),
        };
        let mut shapes = shapes.into_iter();
        let step = shapes.next().expect("a plane has a whole tile");
        let mut program =
            Manifold::regions_with(body, step, shapes, |kernel, shape| match source {
                Source::Extracted => {
                    assert!(
                        schedule.is_none(),
                        "pre-extracted plane has no scheduling choice"
                    );
                    images.extracted(kernel, shape)
                }
                Source::Rows | Source::Bounded => {
                    if let Some((tile, entry)) = &padded {
                        assert_eq!(*tile, shape.extent(), "padded image extent");
                        Ok(jit_cache::Linked {
                            kernel: entry.kernel.clone(),
                            buffers: entry.buffers.clone(),
                            uniforms: entry.uniforms.clone(),
                        })
                    } else {
                        images.rows(kernel, shape)
                    }
                }
            });
        Arc::get_mut(&mut program.codes)
            .expect("fresh plane entries")
            .retain_policy(schedule.cloned());
        Self::reserved(program, grid, edges)
    }
    fn reserved(program: Manifold, grid: [u32; 2], edges: Edges) -> Self {
        let [tw, th] = program.extent().map(|n| n as usize);
        let [w, h] = grid.map(|n| n as usize);
        Self {
            extent: grid,
            source: program,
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
            pixel_origin: None,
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

#[derive(Clone)]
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
        Self::build(recipes, Source::Bounded, None)
    }

    /// Planes for local reconstruction recipes, which extend the edge of
    /// their domain and so can share a linked tile.
    pub(crate) fn planned(
        recipes: &[(DiscreteParam, Kernel, [u32; 2])],
        source: Source,
        reuse: Option<Reuse<'_>>,
    ) -> Self {
        Self::build(recipes, source, reuse)
    }

    pub(super) fn extracted(recipes: &[(DiscreteParam, Kernel, [u32; 2])]) -> Self {
        Self::build(recipes, Source::Extracted, None)
    }

    fn build(
        recipes: &[(DiscreteParam, Kernel, [u32; 2])],
        source: Source,
        reuse: Option<Reuse<'_>>,
    ) -> Self {
        let images = jit_cache::FrameImages::new(match reuse {
            Some(Reuse::Scheduled(owner)) => Some(owner.as_ref()),
            None | Some(Reuse::Platform(_)) => None,
        });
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
                            Some(model) => resident::obtain(k, *g, source, model, &images),
                            None => Arc::new(Plane::compile(
                                Producer {
                                    body: k,
                                    grid: *g,
                                    source,
                                },
                                None,
                                &images,
                            )),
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

    /// Producer entries in plane order, including the shapes of edge tiles.
    pub fn resident_entries(&self) -> impl Iterator<Item = &CompiledKernel> {
        self.0
            .iter()
            .flat_map(|p| p.plane.source.resident_entries())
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
    // Cached and captured pointers. Only frame parameters have empty slots.
    bases: Vec<Option<usize>>,
}

// A plane's identity includes only the page parameters read by its source.
// The reference allocations stay live. Keep one additional working set for
// the active schedule, including any X/Y projections shared across pages.
#[derive(Default)]
pub(super) struct PageCache {
    active: alloc::collections::BTreeMap<(usize, Vec<u32>), Arc<Plane>>,
}

/// A scheduled page and its bindings for the three coordinate parameters.
pub(super) struct PageBinding {
    pub(super) entry: Manifold,
    pub(super) camera: [(crate::Uniform, f32); 3],
}

impl PageCache {
    pub(super) fn bind(
        &mut self,
        previous: &Self,
        binding: PageBinding,
        frame: &[DiscreteParam],
    ) -> Manifold {
        let PageBinding {
            entry: mut base,
            camera,
        } = binding;
        let Some(template) = base.cache.take() else {
            assert!(frame.is_empty());
            return base;
        };
        let mut readers = template.inputs.iter();
        let page = base.install(frame, |_| {
            let input = readers.next().expect("missing page reader");
            let plane = &input.plane;
            let source = &plane.source;
            let mut key = Vec::new();
            let mut fixed = true;
            for (u, v) in camera {
                if source.uniforms().iter().any(|decl| decl.id == u.identity()) {
                    key.push(v.to_bits());
                    fixed &= u.decl().default.map(f32::to_bits) == Some(v.to_bits());
                }
            }
            let bound = if fixed {
                plane.clone()
            } else {
                let id = (Arc::as_ptr(plane) as usize, key);
                let prior = previous.active.get(&id);
                self.active
                    .entry(id)
                    .or_insert_with(|| {
                        if let Some(p) = prior {
                            return Arc::clone(p);
                        }
                        let mut block = source.block();
                        for (u, v) in camera {
                            if source.uniforms().iter().any(|decl| decl.id == u.identity()) {
                                block.set(u, v).expect("bind projected coordinate");
                            }
                        }
                        Arc::new(Plane::reserved(
                            source.with_uniforms(&block),
                            plane.extent,
                            plane.edges,
                        ))
                    })
                    .clone()
            };
            Input {
                plane: bound,
                reader: input.reader.clone(),
            }
        });
        assert!(readers.next().is_none(), "extra page reader");
        page
    }
}

impl Resident {
    pub(super) fn fixed(&self) -> &[Option<usize>] {
        &self.bases
    }

    pub(super) fn count(&self) -> usize {
        self.inputs.len()
    }

    pub(super) fn prepare(&self, values: &[f32], region: PlaneRegion) {
        if let Some(first) = self
            .inputs
            .iter()
            .position(|p| !p.plane.full() && p.needed(values))
        {
            self.populate(first, values, region);
        }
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
    /// Published spatial samples and the capacity of the selected planes.
    /// Shared planes are counted once within this page. A joined frame
    /// reports its first page, the same one used by [`Self::plane_entries`].
    #[must_use]
    pub fn resident_samples(&self) -> (usize, usize) {
        let Some(cache) = &self.cache else {
            return (0, 0);
        };
        let mut result = (0, 0);
        for (i, p) in cache.inputs.iter().enumerate() {
            if !cache.inputs[..i]
                .iter()
                .any(|q| Arc::ptr_eq(&q.plane, &p.plane))
            {
                result.0 += p.plane.count.load(Ordering::Acquire);
                result.1 += p.plane.pixels.len();
            }
        }
        result
    }

    /// Resident producer code in input slot order. This remains available
    /// after the cache handle has been dropped.
    pub fn plane_entries(&self) -> impl Iterator<Item = &CompiledKernel> {
        self.cache
            .iter()
            .flat_map(|r| r.inputs.iter())
            .flat_map(|p| p.plane.source.resident_entries())
    }

    /// Attach selected producers before taking snapshots. Each worker asks
    /// for the image of its own region under the final program's reads.
    #[must_use]
    pub fn with_cache(self, cache: &PlaneCache) -> Self {
        if self.codes.parameters == 0 || cache.0.is_empty() {
            return self;
        }
        self.with_cached_planes(cache, &[])
    }

    /// Attach static planes while reserving the named inputs for each
    /// frame's snapshots. Only the cache owns the static backing stores.
    ///
    /// # Panics
    /// Rejects a missing producer, an unknown or duplicate frame parameter,
    /// or an already bound program.
    #[must_use]
    pub(crate) fn with_cached_planes(self, cache: &PlaneCache, frame: &[DiscreteParam]) -> Self {
        if self.codes.parameters == 0 {
            assert!(frame.is_empty(), "frame input on a closed program");
            return self;
        }
        assert!(
            matches!(self.directory, Directory::Open) && self.cache.is_none(),
            "inputs already bound"
        );
        let keys: Vec<_> = cache.0.iter().map(|p| p.param.id).collect();
        let mut demand = readers(self.codes.source.kernel(), self.uniforms(), &keys);
        // The residual may also read application tables alongside its index
        // factors. Both get a new snapshot when the frame is bound.
        let mut slots = frame.to_vec();
        slots.extend(
            self.open_inputs()
                .filter(|d| !keys.contains(&d.id) && !frame.iter().any(|p| p.matches(d)))
                .map(|d| DiscreteParam::for_declaration(*d)),
        );
        self.install(&slots, |d| {
            let plane = cache
                .0
                .iter()
                .find(|p| p.param.matches(d))
                .map(|binding| &binding.plane)
                .expect("missing cache producer");
            Input {
                plane: plane.clone(),
                reader: demand.remove(&d.id).expect("cache input has no reader"),
            }
        })
    }

    fn install(
        mut self,
        frame: &[DiscreteParam],
        mut lookup: impl FnMut(&BufferDecl) -> Input,
    ) -> Self {
        let mut inputs = Vec::new();
        let mut bases = self.codes.captured.clone();
        for (slot, d) in self.codes.slots.iter().enumerate() {
            if bases[slot].is_some() || frame.iter().any(|p| p.matches(d)) {
                continue;
            }
            let input = lookup(d);
            assert_eq!(
                input.plane.extent,
                [d.width, d.height],
                "plane shape disagreement"
            );
            bases[slot] = Some(input.plane.pixels.as_ptr().expose_provenance());
            inputs.push(input);
        }
        assert_eq!(
            inputs.len() + frame.len(),
            self.codes.parameters,
            "unknown or duplicate frame input"
        );
        if frame.is_empty() {
            // Reuse one directory for the entire lifetime of a static cache.
            self.directory = Directory::Shared(Arc::new(Tables {
                bases: core::mem::take(&mut bases)
                    .into_iter()
                    .map(|p| p.expect("unbound cached input"))
                    .collect(),
                owners: Vec::new(),
            }));
        }
        self.cache = Some(Arc::new(Resident { inputs, bases }));
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equal_camera_defaults_do_not_alias_distinct_projection_slots() {
        let policy = Arc::new(SearchModel::default());
        let grid = [16, 1];
        let cache = |shift: crate::Uniform| {
            let recipe = (
                DiscreteParam::new(grid),
                Kernel::x().add(&shift.kernel()),
                grid,
            );
            PlaneCache::planned(&[recipe], Source::Rows, Some(Reuse::Scheduled(&policy)))
        };
        let a = crate::Uniform::new(0.);
        let b = crate::Uniform::new(0.);
        let first = cache(a);
        let alias = cache(a);
        let other = cache(b);
        assert!(Arc::ptr_eq(&first.0[0].plane, &alias.0[0].plane));
        assert!(!Arc::ptr_eq(&first.0[0].plane, &other.0[0].plane));
    }

    #[test]
    fn pages_reuse_only_their_projected_coordinates_and_keep_old_frames_alive() {
        use crate::Uniform;
        let grid = [65, 3];
        let x = DiscreteParam::new([65, 1]);
        let y = DiscreteParam::new([1, 3]);
        let camera = [0., 0., 1.].map(Uniform::new);
        let [dx, dy, scale] = camera.map(Uniform::kernel);
        let cache = PlaneCache::new(&[
            (x, Kernel::x().add(&dx).mul(&scale), x.extent()),
            (y, Kernel::y().add(&dy).mul(&scale), y.extent()),
        ]);
        let field = x.nearest().add(&y.nearest());
        let images = jit_cache::FrameImages::new(None);
        let program =
            Manifold::regions_with(&field, [64, 1], [[1, 1]], |k, shape| images.rows(k, shape))
                .with_cache(&cache);
        let mut current = PageCache::default();
        let mut bind = |extent: [u32; 2], z: f32| {
            let mut fresh = PageCache::default();
            let mut frames = Vec::new();
            for j in (0..extent[1]).step_by(3) {
                for i in (0..extent[0]).step_by(65) {
                    let values = [i as f32, j as f32, z];
                    let mut page = fresh.bind(
                        &current,
                        PageBinding {
                            entry: program.clone(),
                            camera: core::array::from_fn(|k| (camera[k], values[k])),
                        },
                        &[],
                    );
                    page.extent = [(extent[0] - i).min(grid[0]), (extent[1] - j).min(grid[1])];
                    page.cover = Some(spans::Cover::Points);
                    frames.push(page);
                }
            }
            let additional = fresh.active.len();
            current = fresh;
            (Manifold::join_pages(extent, grid, frames), additional)
        };
        let (one, _) = bind(grid, 1.);
        let render = |m: &Manifold, z: f32| {
            let [w, h] = m.extent.map(|v| v as usize);
            let pitch = w + 5;
            let mut pixels = alloc::vec![-1.;h*pitch];
            for start in (0..h).step_by(2).rev() {
                m.collapse_rows(
                    PlaneRegion::rows(w, start, 2.min(h - start)),
                    &mut pixels[start * pitch..],
                    pitch,
                );
            }
            for (j, row) in pixels.chunks_exact(pitch).enumerate() {
                for (i, &v) in row[..w].iter().enumerate() {
                    assert_eq!(v, (i + j + 1) as f32 * z, "pixel {i},{j}");
                }
                assert!(row[w..].iter().all(|&v| v == -1.));
            }
        };
        render(&one, 1.);
        assert_eq!(one.resident_samples(), (68, 68));
        let (two, allocated) = bind([128, 5], 1.);
        assert_eq!(allocated, 2, "one extra X and one extra Y projection");
        assert_eq!(two.resident_samples(), (68, 68));
        let (later, allocated) = bind([131, 7], 2.);
        assert_eq!(allocated, 6, "three X projections and three Y projections");
        assert_eq!(later.resident_samples(), (0, 68));
        render(&later, 2.);
        render(&two, 1.);
        render(&one, 1.);
    }

    #[test]
    fn resident_planes_coexist_with_frame_arguments_and_survive_rebinding() {
        let grid = [5, 3];
        let [cached, live] = [(); 2].map(|_| DiscreteParam::new(grid));
        let source = Kernel::constant(7.);
        let cache = PlaneCache::new(&[(cached, source, grid)]);
        let field = cached.nearest().add(&live.nearest());
        let open = Manifold::compile(&field, grid).with_cache(&cache);
        assert_eq!(cache.resident(), 0);
        let first = open.with_inputs(&[live.snapshot(Arc::new(alloc::vec![2.;15]))]);
        let second = open.with_inputs(&[live.snapshot(Arc::new(alloc::vec![8.;15]))]);
        assert_eq!(cache.resident(), 0);
        assert_eq!(second.eval_at(3., 1.), 15.);
        assert_eq!(cache.resident(), 1);
        drop(open);
        drop(cache);
        assert_eq!(first.eval_at(0., 0.), 9.);
    }

    #[test]
    #[should_panic(expected = "missing discrete arguments")]
    fn an_open_frame_slot_can_never_reach_the_jit() {
        let grid = [4, 4];
        let [cached, live] = [(); 2].map(|_| DiscreteParam::new(grid));
        let cache = PlaneCache::new(&[(cached, Kernel::x(), grid)]);
        let field = cached.nearest().add(&live.nearest());
        let open = Manifold::compile(&field, grid).with_cached_planes(&cache, &[live]);
        let _sample = open.eval_at(1., 1.);
    }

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
        let mut plane = Plane::new(&body, grid, Source::Bounded);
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
        let plane = Plane::new(&Kernel::x(), grid, Source::Bounded);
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
    fn explicit_planes_share_within_a_plan_and_isolate_competing_plans() {
        let grid = [16, 16];
        let slot = DiscreteParam::new(grid);
        let recipe = [(slot, Kernel::x().add(&Kernel::y()), grid)];
        let events = Arc::new(AtomicUsize::new(0));
        let seen = Arc::clone(&events);
        let model = Arc::new(SearchModel::default().observe(move |_| {
            seen.fetch_add(1, Ordering::Relaxed);
        }));
        let first = PlaneCache::planned(&recipe, Source::Bounded, Some(Reuse::Platform(&model)));
        let second = PlaneCache::planned(&recipe, Source::Bounded, Some(Reuse::Scheduled(&model)));
        assert!(!Arc::ptr_eq(&first.0[0].plane, &second.0[0].plane));
        assert!(events.swap(0, Ordering::Relaxed) > 0);
        let again = PlaneCache::planned(&recipe, Source::Bounded, Some(Reuse::Scheduled(&model)));
        assert!(Arc::ptr_eq(&second.0[0].plane, &again.0[0].plane));
        let other = Arc::new(model.as_ref().clone());
        let last = PlaneCache::planned(&recipe, Source::Bounded, Some(Reuse::Scheduled(&other)));
        assert!(!Arc::ptr_eq(&second.0[0].plane, &last.0[0].plane));
        let program = Manifold::compile(&slot.nearest(), grid).with_cache(&second);
        assert_eq!(program.plane_entries().count(), 1);
        assert!(core::ptr::eq(
            program.plane_entries().next().unwrap(),
            second.resident_entries().next().unwrap(),
        ));
        assert_eq!(program.eval_at(0.5, 0.5), 1.);
        assert_eq!(last.resident(), 0);
        assert_eq!(again.resident(), 1);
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
            PlaneCache::build(
                &[(slot, body(word), grid)],
                Source::Rows,
                Some(Reuse::Platform(&SearchModel {
                    calls: model,
                    ..SearchModel::default()
                })),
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
            PlaneCache::build(
                &[(p, expr, grid)],
                source,
                Some(Reuse::Platform(SearchModel::production())),
            )
        };
        let prior = {
            let a = make(0., Source::Bounded);
            let b = make(-0., Source::Bounded);
            let c = make(0., Source::Extracted);
            let d = make(0., Source::Bounded);
            assert!(!Arc::ptr_eq(&a.0[0].plane, &b.0[0].plane));
            assert!(!Arc::ptr_eq(&a.0[0].plane, &c.0[0].plane));
            assert!(Arc::ptr_eq(&a.0[0].plane, &d.0[0].plane));
            Arc::downgrade(&a.0[0].plane)
        };
        assert!(prior.upgrade().is_none());
    }
}
