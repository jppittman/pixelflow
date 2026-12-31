//! Closed row programs are callable at any pixel origin. A final partial
//! interval may use points or repeat an in-bounds full span. Both write
//! exclusively inside the current worker's rows. No padded reads.
use super::{
    archive::{Archive, Loader},
    *,
};
use crate::{
    Uniform,
    lattice::materialize::{Frequencies, Tables as Producers},
};
use pixelflow_ir::operations::{FoldSchedule, LinkedRows, RowTotals};
use pixelflow_search::egraph::decision::image::band;

// A transport block in pixels, independent of the backend's vector width.
const WIDTH: u32 = 64;
const SPAN: [u32; 2] = [WIDTH, 1];
const POINT: [u32; 2] = [1, 1];

/// One selected expression and the producers it reads, in frame ABI order.
pub struct SpanSource<'a> {
    /// Selected field with physical reads in place.
    pub residual: &'a Kernel,
    /// Slot order shared by the residual and its producers.
    pub params: &'a [Uniform],
    /// Spatial sources selected for this field.
    pub cache: &'a PlaneCache,
    /// Non-spatial producers selected for this field.
    pub tables: &'a Producers,
}

/// The viewport partition and the coordinate slots that locate its pages.
pub struct PageGrid {
    /// Extent of the destination in pixels.
    pub extent: [u32; 2],
    /// Reference page extent in pixels.
    pub size: [u32; 2],
    /// The page origin and scale in the producer ABI.
    pub camera: [Uniform; 3],
}

impl Archive {
    /// Seal the selected residual, spatial and index producers, and the
    /// schedule expression in the same ABI. Both tail covers read these slots.
    ///
    /// # Errors
    /// Returns an error for unsupported bounds and unresolved arguments.
    pub fn frame_spans(
        &mut self,
        source: SpanSource<'_>,
        model: &SearchModel,
        extent: [u32; 2],
    ) -> Result<(), alloc::string::String> {
        let SpanSource {
            residual: k,
            params,
            cache,
            tables,
        } = source;
        let summary = pixelflow_search::runtime::tiles::scheduled_operations(k.term(), |decl| {
            params.iter().any(|p| p.identity() == decl.id)
        });
        let symbolic = summary
            .symbolic(FoldSchedule::Inline)
            .map_err(|e| alloc::format!("unsupported schedule bounds: {e:?}"))?;
        let priced = symbolic
            .contract(model.costs.costs())
            .map_err(|e| alloc::format!("unrepresentable row costs: {e:?}"))?;
        let mut prices = Vec::new();
        priced
            .write(params, |v| prices.extend(v.to_le_bytes()))
            .map_err(|e| alloc::format!("unlinked bound: {e:?}"))?;
        let images = jit_cache::FrameImages::new(Some(model));
        let program =
            Manifold::regions_with(k, SPAN, [POINT], |term, shape| images.rows(term, shape));
        let program = tables.attach(program, cache);
        tables.store(&program, params, self);
        for w in model.bands.cover.row() {
            self.bits(w);
        }
        self.word(symbolic.parameters().len());
        for id in symbolic.parameters() {
            self.word(
                params
                    .iter()
                    .position(|p| p.identity() == *id)
                    .expect("validated count slot"),
            );
        }
        // Unbound trips start at zero only in this accumulator. The compiler still prices their work.
        // Include the mixed width/height term in the saved accumulator.
        let initial = summary
            .matrix(|h| h.known_range().map_or(0, |range| range.len()))
            .contract(model.costs.costs())
            .map_err(|e| alloc::format!("initial price failed: {e:?}"))?;
        let mut seed = Difference::new(
            initial,
            model.bands.cover,
            program.codes.resident[1].1.as_bytes().len(),
        );
        let cover = seed.update(extent);
        self.word(usize::from(extent[0] >= WIDTH));
        self.word(match cover {
            Cover::Overlap => 1,
            Cover::Points => 0,
        });
        for v in [
            seed.point,
            seed.span,
            seed.previous[0].into(),
            seed.previous[1].into(),
            seed.costs[0],
            seed.costs[1],
        ] {
            self.data.extend(v.to_le_bytes());
        }
        self.data.extend(prices);
        Ok(())
    }
}

/// Immutable linked text plus the last parameter binding and the partially
/// evaluated cost difference. Each returned manifold owns its schedule.
pub struct SpanPlan {
    tables: Producers,
    active: cache::PageCache,
    program: Manifold,
    weights: band::Weights,
    coefficients: LinkedRows,
    slots: Vec<(usize, CountSlot)>,
    last: Vec<u32>,
    difference: Difference,
    cover: Cover,
    wide: bool,
}
type CountSlot = pixelflow_ir::arena::UniformIdentity;

impl Loader<'_> {
    /// Recover the schedule expression and executable entries together.
    /// The loader's trusted build contract covers their slot order.
    #[must_use]
    pub fn spans(&mut self, params: &[Uniform]) -> SpanPlan {
        // SAFETY: the trusted build writes this matched producer/residual
        // record before the schedule expression and the two native entries.
        let (program, mut tables) = unsafe { Producers::load(self, params) };
        tables.share_outputs();
        let codes = &program.codes;
        assert!(codes.tile.is_none() && codes.strip.is_none());
        assert!(
            codes
                .resident
                .iter()
                .map(|(s, _)| s.extent())
                .eq([SPAN, POINT]),
            "bad linked span entries"
        );
        let weights = band::Weights::from_row(core::array::from_fn(|_| self.bits()));
        let slots = (0..self.word())
            .map(|_| {
                let i = self.word();
                (i, params[i].identity())
            })
            .collect();
        let wide = self.word() != 0;
        let cover = match self.word() {
            0 => Cover::Points,
            1 => Cover::Overlap,
            _ => panic!("invalid cover"),
        };
        let mut next = || {
            let words: [u32; 4] = core::array::from_fn(|_| self.bits());
            words
                .into_iter()
                .rev()
                .fold(0u128, |n, w| n << 32 | u128::from(w))
        };
        let difference = Difference {
            point: next(),
            span: next(),
            previous: [(); 2].map(|_| u64::try_from(next()).expect("visit count")),
            costs: [next(), next()],
        };
        let coefficients = LinkedRows::read(next, params);
        SpanPlan {
            tables,
            active: cache::PageCache::default(),
            program,
            weights,
            slots,
            coefficients,
            last: Vec::new(),
            difference,
            cover,
            wide,
        }
    }
}

// Cancel all whole spans from both covers. On the final r columns,
// compare H*r*point + the extra active bytes against H*span.
struct Difference {
    point: u128,
    span: u128,
    previous: [u64; 2],
    costs: [u128; 2],
}
impl Difference {
    fn new(units: RowTotals, weights: band::Weights, point_bytes: usize) -> Self {
        let cost = |shape| {
            let arithmetic = Frequencies::rows(LatticeShape::new(shape))
                .contract(units)
                .expect("span cost overflow");
            arithmetic
                .checked_add(weights.dot(band::Inputs { calls: 1, bytes: 0 }))
                .expect("span invocation overflow")
        };
        let extra = weights.dot(band::Inputs {
            calls: 0,
            bytes: point_bytes as u128,
        });
        Self {
            point: cost(POINT),
            span: cost(SPAN),
            previous: [0, 0],
            costs: [extra, 0],
        }
    }
    fn update(&mut self, [w, h]: [u32; 2]) -> Cover {
        let visits = Self::visits([w, h]);
        for (i, unit) in [self.point, self.span].into_iter().enumerate() {
            Change {
                previous: self.previous[i].into(),
                current: visits[i].into(),
            }
            .apply(&mut self.costs[i], unit);
        }
        self.previous = visits;
        if w >= WIDTH && !w.is_multiple_of(WIDTH) && self.costs[1] <= self.costs[0] {
            Cover::Overlap
        } else {
            Cover::Points
        }
    }
    fn visits([w, h]: [u32; 2]) -> [u64; 2] {
        [u64::from(h) * u64::from(w % WIDTH), u64::from(h)]
    }
    fn reprice(&mut self, next: &Self) {
        Change {
            previous: self.point,
            current: next.point,
        }
        .apply(&mut self.costs[0], self.previous[0].into());
        Change {
            previous: self.span,
            current: next.span,
        }
        .apply(&mut self.costs[1], self.previous[1].into());
        self.point = next.point;
        self.span = next.span;
    }
}
// One factor in visits × price changed. Keep the direction separate
// from the magnitude to preserve the full unsigned price range.
struct Change {
    previous: u128,
    current: u128,
}
impl Change {
    fn apply(self, total: &mut u128, unit: u128) {
        let Self {
            previous: old,
            current: new,
        } = self;
        if old == new {
            return;
        }
        let delta = old
            .abs_diff(new)
            .checked_mul(unit)
            .expect("resize delta overflow");
        *total = if new > old {
            total.checked_add(delta)
        } else {
            total.checked_sub(delta)
        }
        .expect("resize score out of range");
    }
}
impl SpanPlan {
    /// Update only the dimension-dependent terms. Changing a bound
    /// invalidates the corresponding contraction, never the native text.
    ///
    /// # Errors
    /// Returns an error for invalid extents or loop arguments.
    pub fn schedule(
        &mut self,
        extent: [u32; 2],
        args: &[f32],
    ) -> Result<Manifold, alloc::string::String> {
        if extent.contains(&0) {
            return Err("empty viewport".into());
        }
        let changed = self.last.len() != self.slots.len() || {
            self.slots
                .iter()
                .zip(&self.last)
                .any(|(&(i, _), &bits)| args.get(i).map(|v| v.to_bits()) != Some(bits))
        };
        if changed {
            let values = self
                .coefficients
                .bind(|id| {
                    self.slots
                        .iter()
                        .find(|(_, u)| *u == id)
                        .and_then(|(i, _)| args.get(*i).copied())
                })
                .map_err(|e| alloc::format!("invalid schedule parameter: {e:?}"))?;
            let prices = Difference::new(
                values,
                self.weights,
                self.program.codes.resident[1].1.as_bytes().len(),
            );
            self.difference.reprice(&prices);
            self.last = self.slots.iter().map(|(i, _)| args[*i].to_bits()).collect();
        }
        let wide = extent[0] >= WIDTH;
        if changed || self.wide != wide || self.difference.previous != Difference::visits(extent) {
            self.wide = wide;
            self.cover = self.difference.update(extent);
        }
        Ok(Manifold {
            extent,
            cover: Some(self.cover),
            ..self.program.clone()
        })
    }
    /// Bind the selected producer slots once per page. All pages come from
    /// the same residual, including pages whose edges only partly survive.
    ///
    /// # Errors
    /// Returns an error for invalid counts or empty geometry.
    pub fn pages(
        &mut self,
        grid: PageGrid,
        args: &[f32],
        coordinates: impl Fn([u32; 2]) -> [f32; 3],
    ) -> Result<Vec<(Manifold, Producers, [f32; 3])>, alloc::string::String> {
        let PageGrid {
            extent,
            size,
            camera,
        } = grid;
        if extent.contains(&0) || size.contains(&0) {
            return Err("empty page lattice".into());
        }
        let mut pages = Vec::new();
        let mut active = cache::PageCache::default();
        // The same residual consumes both scheduled indices and user inputs.
        // Projecting the camera must leave every frame slot open.
        let frame: Vec<_> = self
            .program
            .open_inputs()
            .copied()
            .map(DiscreteParam::for_declaration)
            .collect();
        for y in (0..extent[1]).step_by(size[1] as usize) {
            for x in (0..extent[0]).step_by(size[0] as usize) {
                let shape = [(extent[0] - x).min(size[0]), (extent[1] - y).min(size[1])];
                let entry = self.schedule(shape, args)?;
                let values = coordinates([x, y]);
                let binding = cache::PageBinding {
                    entry,
                    camera: core::array::from_fn(|i| (camera[i], values[i])),
                };
                let page = active.bind(&self.active, binding, &frame);
                pages.push((page, self.tables.clone(), values));
            }
        }
        self.active = active;
        Ok(pages)
    }

    /// Bound arguments must remain fixed for this schedule.
    pub fn count_slots(&self) -> impl Iterator<Item = usize> + '_ {
        self.slots.iter().map(|(i, _)| *i)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Cover {
    Points,
    Overlap,
}
/// A previously checked writable rectangle of a worker's output.
pub(super) struct Destination {
    pub(super) region: PlaneRegion,
    pub(super) out: *mut f32,
    pub(super) stride: usize,
}

impl Cover {
    /// The caller has checked the entire output rectangle.
    pub(super) unsafe fn execute(self, m: &Manifold, destination: Destination) {
        let Destination {
            region,
            out,
            stride: pitch,
        } = destination;
        let [x0, y0] = region
            .pixel_origin
            .expect("resizable program requires pixel coordinates");
        let tables = m.directory.bases();
        let uniforms = m.uniforms.values().expect("missing span arguments");
        let width = region.width;
        let span = WIDTH as usize;
        let end = width / span * span;
        for y in 0..region.rows {
            let call = |x: usize, idx: usize| {
                let origin = [
                    (x0 + x) as f32 + PIXEL_CENTER,
                    (y0 + y) as f32 + PIXEL_CENTER,
                ];
                let ctx = CallContext {
                    tables,
                    uniforms: uniforms.as_ptr(),
                    origin: origin.as_ptr(),
                };
                // SAFETY: loader checked both ABIs. Whole and overlapping
                // spans end inside this row. The singleton writes one word.
                unsafe {
                    m.codes.resident[idx]
                        .1
                        .call_tables(ctx, out.add(y * pitch + x), pitch)
                }
            };
            for x in (0..end).step_by(span) {
                call(x, 0);
            }
            if end == width {
                continue;
            }
            if self == Self::Overlap && width >= span {
                call(width - span, 0);
            } else {
                for x in end..width {
                    call(x, 1);
                }
            }
        }
    }
}

pub(super) struct Pages {
    size: [u32; 2],
    frames: Vec<Manifold>,
}
impl Manifold {
    /// Join already-bound, immutable pages without copying rendered pixels.
    /// The frame owns all table snapshots for the lifetime of a submission.
    ///
    /// # Panics
    /// Every page must have the expected extent and row-major position.
    #[must_use]
    pub fn join_pages(extent: [u32; 2], size: [u32; 2], mut frames: Vec<Self>) -> Self {
        assert!(!size.contains(&0) && !extent.contains(&0));
        let cols = extent[0].div_ceil(size[0]) as usize;
        assert_eq!(
            frames.len(),
            cols.checked_mul(extent[1].div_ceil(size[1]) as usize)
                .expect("page count overflow")
        );
        for (i, page) in frames.iter().enumerate() {
            let x = (i % cols) as u32 * size[0];
            let y = (i / cols) as u32 * size[1];
            assert_eq!(
                page.extent,
                [(extent[0] - x).min(size[0]), (extent[1] - y).min(size[1])]
            );
            assert!(page.cover.is_some() && !matches!(page.directory, Directory::Pages(_)));
        }
        if frames.len() == 1 {
            return frames.pop().expect("one page");
        }
        // Keep the reference page's code and cache together for plane_entries
        // and resident_samples. Drawing reads each page's own directory.
        let first = frames[0].clone();
        Self {
            extent,
            directory: Directory::Pages(Arc::new(Pages { size, frames })),
            ..first
        }
    }
}
impl Pages {
    pub(super) unsafe fn draw(&self, extent: [u32; 2], destination: Destination) {
        let Destination {
            region,
            out,
            stride,
        } = destination;
        let [x, y] = region.pixel_origin.expect("page origin");
        let [w, h] = extent.map(|n| n as usize);
        let [sx, sy] = self.size.map(|n| n as usize);
        let right = x.checked_add(region.width).expect("page column overflow");
        let bottom = y.checked_add(region.rows).expect("page row overflow");
        assert!(right <= w && bottom <= h, "outside scheduled frame");
        for j in y / sy..bottom.div_ceil(sy) {
            let y0 = y.max(j * sy);
            let rows = bottom.min((j + 1) * sy) - y0;
            for i in x / sx..right.div_ceil(sx) {
                let x0 = x.max(i * sx);
                let width = right.min((i + 1) * sx) - x0;
                let page = &self.frames[j * w.div_ceil(sx) + i];
                let local = PlaneRegion::pixels(x0 - i * sx, y0 - j * sy, width, rows);
                // SAFETY: caller checked the full band. The clipped rectangle
                // fits the output and its local program's cache coordinates.
                unsafe {
                    page.collapse(local, out.add((y0 - y) * stride + (x0 - x)), stride);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resizing_linked_pages_keeps_frame_tables_open() {
        let mut model = SearchModel::default();
        model.calls.reuse.bytes = 1;
        let size = [65, 1];
        let input = DiscreteParam::new(size);
        let field = input.nearest();
        let mut archive = Archive::default();
        archive.set_inputs(&[input]);
        archive
            .frame_spans(
                SpanSource {
                    residual: &field,
                    params: &[],
                    cache: &PlaneCache::default(),
                    tables: &Producers::default(),
                },
                &model,
                size,
            )
            .unwrap();
        let layout = archive.take_layout();
        let (data, text) = archive.finish();
        assert!(Loader::tables(&data).is_empty());
        let entries = core::cell::RefCell::new([SPAN, POINT].into_iter());
        let entry = |i: usize, n: usize| {
            assert_eq!(n, 1);
            let shape = entries.borrow_mut().next().unwrap();
            let row = jit_cache::FrameImages::new(Some(&model))
                .rows(&field, LatticeShape::new(shape))
                .unwrap()
                .kernel;
            assert_eq!(row.as_bytes(), &text[i]);
            Arc::try_unwrap(row).unwrap_or_else(|_| panic!("test entry still shared"))
        };
        let linked = DiscreteParam::new(size);
        // SAFETY: the resolver checks both entries against the original bytes.
        let mut loader = unsafe { Loader::new(&layout, &[], &entry) }.with_inputs(&[linked]);
        let mut plan = loader.spans(&[]);
        loader.finish();
        let mut draw = |width, value| {
            let extent = [width, 1];
            let camera = [(); 3].map(|_| Uniform::new(0.));
            let grid = PageGrid {
                extent,
                size,
                camera,
            };
            let args = [linked.snapshot(Arc::new(alloc::vec![value; 65]))];
            let pages = plan
                .pages(grid, &[], |_| [0.; 3])
                .unwrap()
                .into_iter()
                .map(|(m, mut tables, _)| m.with_inputs(&tables.bind_with_inputs(&[], &m, &args)))
                .collect();
            Manifold::join_pages(extent, size, pages)
        };
        let old = draw(68, 4.);
        let new = draw(130, 9.);
        for (frame, expected) in [(new, 9.), (old, 4.)] {
            let width = frame.extent()[0] as usize;
            let mut samples = alloc::vec![0.; width];
            frame.collapse_rows(PlaneRegion::rows(width, 0, 1), &mut samples, width);
            assert_eq!(samples, alloc::vec![expected; width]);
        }
    }

    #[test]
    fn incremental_prices_match_full_scores_across_changed_counts_and_sizes() {
        for bytes in [0, 1, 1000] {
            let weights = band::Weights { calls: 3, bytes };
            let mut running = Difference::new([0; 4], weights, 4096);
            for n in [0u128, 17, 10, 0, 38] {
                let rows = [5, n, n * 3, n * n];
                running.reprice(&Difference::new(rows, weights, 4096));
                for w in (1..194).chain([960, 1280, u32::MAX, 1, 65, 126, 2]) {
                    for h in [1, 8, 550, 1] {
                        let choice = running.update([w, h]);
                        let mut rebuilt = Difference::new(rows, weights, 4096);
                        let point_cost = u128::from(w % WIDTH) * u128::from(h) * rebuilt.point
                            + 4096 * u128::from(bytes);
                        let overlap_cost = u128::from(h) * rebuilt.span;
                        assert_eq!(running.costs, [point_cost, overlap_cost]);
                        assert_eq!(choice, rebuilt.update([w, h]));
                        if w < WIDTH || w.is_multiple_of(WIDTH) {
                            assert_eq!(choice, Cover::Points);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn both_tail_choices_compete_at_the_same_size() {
        let mut points = Difference::new([0, 0, 0, 10], band::Weights { calls: 1, bytes: 0 }, 1024);
        let mut overlap =
            Difference::new([0, 0, 0, 10], band::Weights { calls: 1, bytes: 1 }, 1024);
        assert_eq!(points.update([65, 1]), Cover::Points);
        assert_eq!(overlap.update([65, 1]), Cover::Overlap);
        assert_eq!(overlap.update([65, 2]), Cover::Points);
    }
}
