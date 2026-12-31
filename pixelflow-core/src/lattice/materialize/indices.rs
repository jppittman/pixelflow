//! Compile and bind the discrete producers selected by schedule extraction.
use super::Decisions;
use super::domain;
use crate::Kernel;
use crate::{
    Manifold, PlaneRegion, Uniform, UniformBlock,
    lattice::manifold::{DiscreteArgument, DiscreteParam, ProgramLayout},
};
use alloc::{sync::Arc, vec, vec::Vec};

// A schedule can be archived or handed to a device without ever sampling
// these tables. Keep the validated size on the plan and allocate on demand.
#[derive(Clone)]
struct Storage {
    len: usize,
    words: Option<Arc<Vec<f32>>>,
}

impl Storage {
    fn new([width, height]: [u32; 2]) -> Self {
        assert!(width > 0 && height > 0, "empty table grid");
        let len = (width as usize)
            .checked_mul(height as usize)
            .expect("table grid overflow");
        core::alloc::Layout::array::<f32>(len).expect("table storage overflow");
        Self { len, words: None }
    }

    fn buffer(&mut self) -> &mut Arc<Vec<f32>> {
        self.words
            .get_or_insert_with(|| Arc::new(vec![0.; self.len]))
    }
}

// Profiling reads this switch once per process, outside the table loop.
extern crate std;
static TRACE: std::sync::LazyLock<bool> =
    std::sync::LazyLock::new(|| match std::env::var("PF_COORDINATE_TRACE") {
        Ok(v) if v == "1" => true,
        Err(std::env::VarError::NotPresent) => false,
        v => panic!("expected PF_COORDINATE_TRACE=1 or unset, got {v:?}"),
    });

mod resident;
use pixelflow_search::runtime::tiles::CellSpans;

/// Shape is independent of frame inputs. The last successful key belongs
/// to this layout and follows its immutable snapshot through rebinding.
#[derive(Clone)]
struct Update {
    spans: CellSpans,
    last: Vec<u32>,
}
impl Update {
    fn new(spans: CellSpans) -> Self {
        Self {
            spans,
            last: Vec::new(),
        }
    }
    fn changed(&self, args: &[(usize, Uniform)], values: &[f32]) -> bool {
        !self
            .last
            .iter()
            .copied()
            .eq(args.iter().map(|&(i, _)| values[i].to_bits()))
    }
    fn fill(
        &mut self,
        code: &Manifold,
        samples: &mut Arc<Vec<f32>>,
        key: impl Iterator<Item = u32>,
    ) {
        let width = code.extent()[0] as usize;
        assert_eq!(
            samples.len(),
            width * self.spans.rows().len(),
            "update grid mismatch"
        );
        let data = Arc::make_mut(samples);
        for (y, &(x, end)) in self.spans.rows().iter().enumerate() {
            if x == end {
                continue;
            }
            let start = y * width + x as usize;
            let count = (end - x) as usize;
            code.collapse_rows(
                PlaneRegion::at_index(count, 1, x as usize, y),
                &mut data[start..start + count],
                count,
            );
        }
        self.last.clear();
        self.last.extend(key);
    }
}
// The latest immutable snapshot belongs to the selected producer, not a
// frame size. A different binding keeps the old allocation alive for readers.
#[derive(Default)]
struct Snapshot {
    key: Vec<u32>,
    words: Option<Arc<Vec<f32>>>,
}

#[derive(Clone)]
struct Producer {
    shared: Option<Arc<std::sync::Mutex<Snapshot>>>,
    update: Option<Update>,
    resident: Option<resident::Window>,
    code: Manifold,
    block: UniformBlock,
    args: Vec<(usize, Uniform)>,
    input: DiscreteParam,
    gates: Vec<domain::Gate>,
    samples: Storage,
    ready: bool,
}

/// Immutable snapshots of the index tables are shared by all bands of a frame.
#[derive(Default, Clone)]
pub struct Tables(Vec<Producer>);

/// Physical binding and demand layout for comparing compiled frame variants.
/// This records the wiring alongside the code. Compare the emitted entries
/// and the scene's specialization guard separately.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TableLayout {
    updates: Vec<Option<CellSpans>>,
    windows: Vec<Option<resident::Layout>>,
    residual: ProgramLayout,
    producers: Vec<(ProgramLayout, Vec<domain::Gate>)>,
}

impl Tables {
    /// Describe one variant without filling its planes or binding a frame.
    /// Identities are relative to the supplied scene arguments and the
    /// table order, so separate compilations can be compared directly.
    ///
    /// # Panics
    /// A residual with unaccounted input slots or a mismatched table
    /// parameter list does not describe a compiled frame variant.
    #[must_use]
    pub fn layout(&self, program: &Manifold, params: &[Uniform]) -> TableLayout {
        let inputs: Vec<_> = self.0.iter().map(|p| p.input).collect();
        let residual = program.program_layout(params, &inputs);
        let producers = self
            .0
            .iter()
            .map(|p| {
                for &(slot, u) in &p.args {
                    assert_eq!(
                        params[slot].identity(),
                        u.identity(),
                        "index binding changed"
                    );
                }
                (p.code.program_layout(params, &[]), p.gates.clone())
            })
            .collect();
        TableLayout {
            updates: self
                .0
                .iter()
                .map(|p| p.update.as_ref().map(|u| u.spans.clone()))
                .collect(),
            windows: self
                .0
                .iter()
                .map(|p| p.resident.as_ref().map(|w| w.layout(params)))
                .collect(),
            residual,
            producers,
        }
    }

    /// Compile one entry per distinct index factor of a closed field.
    ///
    /// # Panics
    /// Fails if an index would escape its loop, substitution fails to
    /// recover the original term, or a producer has no reader.
    #[must_use]
    pub fn compile(residual: &Kernel, decisions: &Decisions, params: &[Uniform]) -> Self {
        let images = pixelflow_codegen::jit_cache::FrameImages::new(None);
        decisions.tables(residual, params, |k, shape| images.extracted(k, shape))
    }

    /// Compile only the selected index factors under the policy captured
    /// at frame extraction. No further search changes the proven expression.
    ///
    /// # Panics
    /// Fails on an invalid producer ABI or code generation failure.
    #[must_use]
    pub fn compile_with_search(
        residual: &Kernel,
        decisions: &Decisions,
        params: &[Uniform],
    ) -> Self {
        let images = pixelflow_codegen::jit_cache::FrameImages::new(Some(&decisions.model));
        decisions.tables(residual, params, |k, shape| images.extracted(k, shape))
    }
}

impl Decisions {
    // Evaluate only reachable, closed captures. The scalar producer is a
    // build tool. The linked residual owns its bytes, never the producer.
    pub(super) fn bake(mut self, mut residual: Kernel) -> (Kernel, Self) {
        if self.baked.is_empty() && self.updates.is_empty() {
            return (residual, self);
        }
        let images = pixelflow_codegen::jit_cache::FrameImages::new(Some(&self.model));
        // SAFETY: match the arithmetic mode of the ordinary table binder.
        let _guard = unsafe { crate::FastMathGuard::new() };
        let capture = |kernel: &Kernel, recipe: pixelflow_search::runtime::tiles::BakedCells| {
            let decl = recipe.decl;
            let body = &recipe.producer;
            assert!(
                body.uniforms().is_empty() && body.buffers().is_empty(),
                "open AOT cell capture"
            );
            let width = decl.width as usize;
            let height = decl.height as usize;
            let mut data = vec![
                0.;
                width
                    .checked_mul(height)
                    .expect("cell capture size overflow")
            ];
            let compile = |k: &Kernel, shape| images.extracted(k, shape);
            if let Some(rows) = &recipe.rows {
                assert_eq!(rows.len(), height, "cell support height mismatch");
                let code = Manifold::regions_with(body, [1, 1], [], compile);
                for (y, &(start, end)) in rows.iter().enumerate() {
                    assert!(end <= decl.width && start <= end, "invalid cell support");
                    for x in start..end {
                        data[y * width + x as usize] = code.eval_at(x as f32, y as f32);
                    }
                }
            } else {
                let code = Manifold::regions_with(body, [decl.width, decl.height], [], compile);
                code.collapse_rows(PlaneRegion::at_index(width, height, 0, 0), &mut data, width);
            }
            if *TRACE {
                std::eprintln!(
                    "AOT_CELLS {:?} grid={width}x{height} samples={} bytes={}",
                    decl.id,
                    recipe.samples(),
                    size_of_val(data.as_slice())
                );
            }
            kernel.with_buffer_data(decl.id, data.into())
        };
        for recipe in self.baked.drain(..) {
            residual = capture(&residual, recipe);
        }
        for (decl, producer) in &mut self.indices {
            if let Some(update) = self.updates.get_mut(&decl.id) {
                for recipe in update.captures.drain(..) {
                    *producer = capture(producer, recipe);
                }
            }
        }
        (residual, self)
    }

    fn tables(
        &self,
        residual: &Kernel,
        params: &[Uniform],
        compile: impl Fn(
            &Kernel,
            pixelflow_ir::LatticeShape,
        ) -> Result<
            pixelflow_codegen::jit_cache::Linked,
            pixelflow_codegen::CompileError,
        >,
    ) -> Tables {
        let decisions = self;
        if decisions.indices.is_empty() {
            return Tables::default();
        }
        let factors = decisions.indices.clone();
        let decls: Vec<_> = params.iter().map(|u| u.decl()).collect();
        let keys: Vec<_> = factors.iter().map(|(input, _)| input.id).collect();
        let mut readers = domain::readers(residual, &decls, &keys);
        let mut families = resident::Families::default();
        let programs = factors
            .into_iter()
            .map(|(decl, body)| {
                let input = DiscreteParam::for_declaration(decl);
                let grid = input.extent();
                // This exact arithmetic is the term validated at the cut.
                // Independently optimizing each port can give two readers
                // different rounded values for the same hash or threshold.
                let resident = decisions.persistent.get(&decl.id).map(|h| {
                    families.prepare(h, params, |k| {
                        Manifold::regions_with(k, [1, 1], [], &compile)
                    })
                });
                let edges = [[grid[0], 1], [1, 1]];
                let update = decisions.updates.get(&decl.id).map(|u| {
                    assert!(
                        u.captures.is_empty() && resident.is_none(),
                        "unfinished or conflicting update"
                    );
                    Update::new(u.spans.clone())
                });
                let regions = if resident.is_some() { &edges[..] } else { &[] };
                let spans = update
                    .iter()
                    .flat_map(|u| u.spans.rows())
                    .filter_map(|&(x, end)| (end > x).then_some([end - x, 1]));
                let code = Manifold::regions_with(
                    &body,
                    grid,
                    regions.iter().copied().chain(spans),
                    &compile,
                );
                let args = params
                    .iter()
                    .copied()
                    .enumerate()
                    .filter(|(_, u)| code.uniforms().contains(&u.decl()))
                    .collect();
                let reader = readers
                    .remove(&decl.id)
                    .expect("index factor has no reader");
                Producer {
                    resident,
                    update,
                    block: code.block(),
                    code,
                    args,
                    input,
                    gates: reader.gates,
                    ready: false,
                    shared: None,
                    samples: Storage::new(grid),
                }
            })
            .collect();
        Tables(programs)
    }
}

impl Tables {
    #[cfg(test)]
    pub(crate) fn producer_programs(&self) -> impl Iterator<Item = &Manifold> {
        self.0.iter().map(|p| &p.code)
    }

    /// All prepared producer entries in table order.
    pub fn resident_entries(
        &self,
    ) -> impl Iterator<Item = &pixelflow_codegen::emit::CompiledKernel> {
        self.0.iter().flat_map(|p| {
            p.code.resident_entries().chain(
                p.resident
                    .iter()
                    .flat_map(|w| w.origins.iter().flat_map(|o| o.code.resident_entries())),
            )
        })
    }

    /// Attach this schedule's frame inputs alongside lazily cached planes.
    ///
    /// # Panics
    /// Requires the open program built for this schedule's residual.
    #[must_use]
    pub fn attach(&self, code: Manifold, cache: &crate::lattice::manifold::PlaneCache) -> Manifold {
        if self.0.is_empty() {
            return code.with_cache(cache);
        }
        let inputs: Vec<_> = self.0.iter().map(|p| p.input).collect();
        code.with_cached_planes(cache, &inputs)
    }

    /// Whether a frame argument is consumed by any index producer.
    #[must_use]
    pub fn reads(&self, arg: Uniform) -> bool {
        self.0.iter().any(|p| p.args.iter().any(|(_, u)| *u == arg))
    }

    /// Counts of entries and scalar elements across all producers.
    #[must_use]
    pub fn size(&self) -> (usize, usize) {
        (self.0.len(), self.0.iter().map(|p| p.samples.len).sum())
    }

    /// Keep the last value of each ordinary table across bindings and
    /// across page schedules. Moving windows have their own origin key.
    pub(crate) fn share_outputs(&mut self) {
        for p in &mut self.0 {
            if p.resident.is_none() {
                p.shared = Some(Arc::default());
            }
        }
    }

    /// Supply the residual's live arguments alongside its projected tables.
    /// A variant may discard an argument used by another variant.
    ///
    /// # Panics
    /// Fails if a producer rejects its arguments. The residual checks for
    /// missing or duplicate snapshots when applying the returned bindings.
    #[must_use]
    pub fn bind_with_inputs(
        &mut self,
        values: &[f32],
        residual: &Manifold,
        inputs: &[DiscreteArgument],
    ) -> Vec<DiscreteArgument> {
        let mut bound = self.bind(values);
        bound.extend(residual.project_inputs(inputs));
        bound
    }

    /// Fill each demanded table once. Earlier frames keep their snapshots.
    ///
    /// # Panics
    /// Fails if a producer rejects one of its declared frame arguments.
    #[must_use]
    pub fn bind(&mut self, values: &[f32]) -> Vec<DiscreteArgument> {
        self.bind_at(values, PlaneRegion::ordinal)
    }

    /// The first axis of a projected table always samples integer ordinals.
    /// Only the second axis inherits the consumer's spatial sampling origin.
    pub(crate) fn bind_at(
        &mut self,
        values: &[f32],
        region: fn(usize, usize) -> PlaneRegion,
    ) -> Vec<DiscreteArgument> {
        if self.0.is_empty() {
            return Vec::new();
        }
        // SAFETY: gate comparisons and producers must see the same
        // subnormal inputs as the threads that draw. Restore the binding thread's
        // floating-point mode before returning the immutable snapshot.
        let _guard = unsafe { crate::FastMathGuard::new() };
        let trace = *TRACE;
        if trace {
            std::eprintln!("TABLE_BIND {}", self.0.len());
        }
        let mut history = resident::History::before(self, region);
        self.0
            .iter_mut()
            .enumerate()
            .map(|(i, p)| {
                if (!p.ready || !p.args.is_empty()) && p.gates.iter().all(|g| g.admits(values)) {
                    if p.ready
                        && let Some(u) = &p.update
                        && !u.changed(&p.args, values)
                    {
                        if trace {
                            std::eprintln!("UPDATE_HIT {:?}", p.input.declaration().id);
                        }
                        return p.input.snapshot(p.samples.buffer().clone());
                    }
                    let share = p.shared.clone();
                    let mut guard = share.as_ref().map(|s| s.lock().expect("poisoned producer"));
                    if let Some(ref cached) = guard
                        && let Some(words) = &cached.words
                        && cached
                            .key
                            .iter()
                            .copied()
                            .eq(p.args.iter().map(|&(i, _)| values[i].to_bits()))
                    {
                        if trace {
                            std::eprintln!("TABLE_HIT {i}");
                        }
                        return p.input.snapshot(words.clone());
                    }
                    p.ready = false;
                    for &(slot, arg) in &p.args {
                        p.block.set(arg, values[slot]).expect("bind index input");
                    }
                    let [width, height] = p.input.extent().map(|v| v as usize);
                    let refreshed = if let Some(u) = &mut p.update {
                        u.fill(
                            &p.code.with_uniforms(&p.block),
                            p.samples.buffer(),
                            p.args.iter().map(|&(slot, _)| values[slot].to_bits()),
                        );
                        if trace {
                            std::eprintln!(
                                "UPDATE_FILL {:?} samples={} inputs={}",
                                p.input.declaration().id,
                                u.spans.samples(),
                                p.args.len()
                            );
                        }
                        true
                    } else {
                        history.fill(i, p, values)
                    };
                    if refreshed && trace {
                        std::eprintln!(
                            "TABLE_FILL {:?} {} {} {}",
                            p.input.declaration().id,
                            width,
                            height,
                            p.args.len()
                        );
                    }
                    if let Some(ref mut cached) = guard {
                        cached.key.clear();
                        cached
                            .key
                            .extend(p.args.iter().map(|&(i, _)| values[i].to_bits()));
                        cached.words = Some(p.samples.buffer().clone());
                    }
                    p.ready = true;
                }
                p.input.snapshot(p.samples.buffer().clone())
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use super::super::{Domains, Plan, SearchModel};

    fn schedule(
        field: &Kernel,
        extent: [u32; 2],
        params: &[Uniform],
        model: &SearchModel,
    ) -> (Kernel, Decisions) {
        Plan::frame(
            field,
            crate::lattice::materialize::Frame {
                extent,
                varying: params,
                sampling: None,
                frames: core::num::NonZeroU32::MIN,
                model,
                domains: Domains::WithIndices,
            },
        )
        .unwrap()
        .0
    }

    fn plan_for(field: &Kernel, extent: [u32; 2], params: &[Uniform]) -> (Tables, Kernel) {
        let (k, d) = schedule(field, extent, params, &SearchModel::default());
        (Tables::compile(&k, &d, params), k)
    }

    fn term(index: &Kernel, u: &Kernel) -> Kernel {
        let a = index.add(u);
        let b = a.mul(&a).add(&a);
        b.mul(&b)
    }

    fn distance(index: &Kernel, u: &Kernel) -> Kernel {
        let delta = Kernel::x().sub(&term(index, u));
        delta.mul(&delta).add(&Kernel::y())
    }

    #[test]
    fn frame_layout_uses_argument_positions_and_gate_limits_instead_of_ids() {
        let layout = |arg_slot: usize, threshold, n| {
            let shape = [64, 12];
            let params = [Uniform::new(0.), Uniform::new(0.)];
            let arg = params[arg_slot].kernel();
            let active = params[1 - arg_slot]
                .kernel()
                .gt(&Kernel::constant(threshold));
            let field = active.select(Kernel::min_over(n, |i| distance(i, &arg)), 0.);
            let model = SearchModel::default();
            let (k, d) = schedule(&field, shape, &params, &model);
            let mut tables = Tables::compile_with_search(&k, &d, &params);
            assert_eq!(tables.size().0, 1);
            let program = tables.attach(
                Manifold::compile_pixel_bands_with_search(
                    &k,
                    crate::lattice::manifold::Bands {
                        extent: shape,
                        rows: 4,
                    },
                    &model,
                ),
                &d.prepare_shared_with_search(),
            );
            let first = tables.layout(&program, &params);
            let bound = program.with_inputs(&tables.bind(&[3., 2.]));
            assert_eq!(first, tables.layout(&bound, &params));
            first
        };
        let reference = layout(0, 1., 8);
        assert_eq!(reference, layout(0, 1., 8));
        assert_ne!(reference, layout(1, 1., 8));
        assert_ne!(reference, layout(0, 0., 8));
        assert_ne!(reference, layout(0, 1., 7));
    }

    #[test]
    fn frame_layout_compares_capture_contents_and_rebound_plane_inputs() {
        let shape = [8, 8];
        let layout = |value, default| {
            let slot = DiscreteParam::new(shape);
            let arg = Uniform::new(default);
            let input = slot.capture(slot.nearest(), Arc::from(vec![value; 64]));
            let program = Manifold::compile(&input.add(&arg.kernel()), shape);
            Tables::default().layout(&program, &[])
        };
        let original = layout(3., 0.);
        assert_eq!(original, layout(3., 0.));
        assert_ne!(original, layout(2., 0.));
        assert_ne!(original, layout(3., 1.));
    }

    #[test]
    fn defer_table_storage_until_binding_a_cloned_schedule() {
        let slot = DiscreteParam::new([7, 3]);
        let gain = Uniform::new(0.);
        let active = gain.kernel().gt(&Kernel::constant(0.));
        let field = active.select(slot.nearest(), 0.);
        let choices = Decisions {
            indices: vec![(slot.declaration(), Kernel::x().add(&gain.kernel()))],
            ..Decisions::default()
        };
        let plan = Tables::compile_with_search(&field, &choices, &[gain]);
        let mut raster = plan.clone();
        assert_eq!(plan.size(), (1, 21));
        assert!(raster.0[0].samples.words.is_none());
        let gated = raster.bind(&[-1.]);
        let first = raster.bind(&[1.]);
        let next = raster.bind(&[2.]);
        assert!(plan.0[0].samples.words.is_none());
        assert_eq!(raster.size(), plan.size());
        assert_eq!(gated[0].binding().1, &[0.; 21]);
        assert_eq!(first[0].binding().1[20], 7.);
        assert_eq!(next[0].binding().1[20], 8.);
    }

    #[test]
    fn rectangular_producer_rebinds_at_integer_lattice_points() {
        let slot = DiscreteParam::new([7, 3]);
        let arg = Uniform::new(0.);
        let y = Kernel::y().mul(&Kernel::constant(10.));
        let body = Kernel::x().add(&y).add(&arg.kernel());
        let read = slot.nearest();
        let choices = Decisions {
            indices: vec![(slot.declaration(), body)],
            ..Decisions::default()
        };
        let mut tables = Tables::compile_with_search(&read, &choices, &[arg]);
        assert_eq!(tables.size(), (1, 21));
        let first = tables.bind(&[-4.]);
        let next = tables.bind(&[2.]);
        for (buffer, offset) in [(&first, -4.), (&next, 2.)] {
            let (_, values) = buffer[0].binding();
            for (i, &value) in values.iter().enumerate() {
                assert_eq!(value, offset + (i % 7 + 10 * (i / 7)) as f32);
            }
        }
    }

    #[test]
    fn explicit_table_emission_uses_the_frame_policy_once() {
        use core::sync::atomic::{AtomicUsize, Ordering};
        let events = Arc::new(AtomicUsize::new(0));
        let seen = Arc::clone(&events);
        let model = SearchModel::default().observe(move |_| {
            seen.fetch_add(1, Ordering::Relaxed);
        });
        let arg = Uniform::new(0.);
        let field = Kernel::min_over(32, |i| distance(i, &arg.kernel()));
        let (residual, choices) = schedule(&field, [64, 12], &[arg], &model);
        assert_eq!(choices.indices.len(), 1);
        let ordinary = Tables::compile(&residual, &choices, &[arg]);
        assert_eq!(ordinary.resident_entries().count(), 1);
        events.store(0, Ordering::Relaxed);
        let mut tables = Tables::compile_with_search(&residual, &choices, &[arg]);
        assert_eq!(tables.resident_entries().count(), 1);
        assert!(
            events.swap(0, Ordering::Relaxed) > 0,
            "producer bypassed the explicit policy"
        );
        assert_eq!(tables.bind(&[0.])[0].binding().1[0], 0.);
        assert_eq!(tables.bind(&[1.])[0].binding().1[0], 4.);
        assert_eq!(
            events.load(Ordering::Relaxed),
            0,
            "binding must not compile"
        );
    }

    #[test]
    fn one_table_per_domain_and_snapshots_keep_integer_samples() {
        let arg = Uniform::new(0.);
        let u = arg.kernel();
        let a = Kernel::min_over(4, |i| distance(i, &u));
        let b = Kernel::sum_over(4, |i| distance(i, &u));
        let c = Kernel::min_over(7, |i| distance(i, &u));
        let input = a.add(&b).add(&c);
        let (mut plan, residual) = plan_for(&input, [64, 12], &[arg]);
        assert_eq!(plan.size(), (2, 11));
        let first = plan.bind(&[0.]);
        let second = plan.bind(&[1.]);
        for (tables, bias) in [(&first, 0.), (&second, 1.)] {
            for table in tables {
                let (_, entries) = table.binding();
                for (i, &val) in entries.iter().enumerate() {
                    let x = i as f32 + bias;
                    assert_eq!(val, (x * x + x) * (x * x + x));
                }
            }
        }
        assert!(residual.root().free_index().is_none());
        let code = Manifold::compile(&residual, [64, 12]).with_inputs(&first);
        let expected = Manifold::compile(&input, [64, 12]);
        for x in [0., 5., 31.] {
            assert_eq!(code.eval_at(x, 2.), expected.eval_at(x, 2.));
        }
    }

    #[test]
    fn a_hash_is_the_same_arithmetic_on_the_index_lattice() {
        let t = Uniform::new(98.27);
        let u = t.kernel();
        let hash = |i: &Kernel| {
            let key = i.mul(&Kernel::constant(7.31)).add(&u);
            let value = key
                .mul(&Kernel::constant(12.9898))
                .sin()
                .mul(&Kernel::constant(43758.547));
            value.sub(&value.floor()).mul(&Kernel::constant(360.))
        };
        let field = Kernel::min_over(40, |i| Kernel::x().sub(&hash(i)).abs().add(&Kernel::y()));
        let (mut tables, _) = plan_for(&field, [960, 540], &[t]);
        assert_eq!(tables.size(), (1, 40));
        let mut expected = [0f32; 40];
        let reference = Manifold::regions_with(&hash(&Kernel::x()), [40, 1], [], |k, s| {
            pixelflow_codegen::jit_cache::FrameImages::new(None).extracted(k, s)
        });
        reference.collapse_rows(PlaneRegion::at_index(40, 1, 0, 0), &mut expected, 40);
        let first = tables.bind(&[98.27]);
        assert_eq!(first[0].binding().1, &expected);
    }

    #[test]
    fn joint_cut_uses_one_centered_strip_or_a_live_rebind() {
        let t = Uniform::new(0.);
        let shape = [64, 32];
        let model = SearchModel::default();
        let mut costly = model.clone();
        costly.calls.materialize.read = 1_000_000;
        let input = Kernel::x().add(&Kernel::y().mul(&Kernel::constant(2.)));
        // Keep a nonprojectable reader beyond the cut in both programs.
        // The expensive part is a pure function of the same joint key.
        for live in [false, true] {
            let mut p = if live {
                input.add(&t.kernel())
            } else {
                input.clone()
            };
            for _ in 0..4 {
                p = p.sin();
            }
            let field = p.add(&Kernel::y().mul(&t.kernel()));
            let (k, d) = schedule(&field, shape, &[t], &model);
            let (direct, other) = schedule(&field, shape, &[t], &costly);
            assert!(other.indices.is_empty() && direct.buffer_data().next().is_none());
            let mut tables = Tables::compile(&k, &d, &[t]);
            if live {
                assert_eq!(tables.size(), (1, 126));
                for arg in [0., 0.25] {
                    let first = tables.bind(&[arg]);
                    let values = first[0].binding().1;
                    for i in [0, 1, 63, 64, 125] {
                        let expected = (i as f32 + 1.5 + arg).sin().sin().sin().sin();
                        assert!(
                            (values[i] - expected).abs() < 0.0001,
                            "{i} {} {expected}",
                            values[i]
                        );
                    }
                }
            } else {
                assert_eq!(tables.size(), (0, 0));
                let buffers = k.buffer_data().collect::<Vec<_>>();
                assert_eq!(buffers.len(), 1);
                assert_eq!(buffers[0].1.len(), 126);
            }
        }
    }

    #[test]
    fn static_strip_is_archived_once_before_a_same_key_tint() {
        use crate::lattice::manifold::{
            Bands,
            archive::{Archive, Loader},
        };
        let t = Uniform::new(0.);
        let shape = [64, 32];
        let key = Kernel::x().add(&Kernel::y().mul(&Kernel::constant(2.)));
        let mut p = key;
        for _ in 0..4 {
            p = p.sin();
        }
        let field = p.add(&t.kernel());
        let (k, d) = schedule(&field, shape, &[t], &SearchModel::default());
        let tables = Tables::compile_with_search(&k, &d, &[t]);
        assert_eq!(tables.size(), (0, 0));
        let code = tables.attach(
            Manifold::compile_pixel_bands_with_search(
                &k,
                Bands {
                    extent: shape,
                    rows: 8,
                },
                &d.model,
            ),
            &d.prepare_shared_with_search(),
        );
        let mut archive = Archive::default();
        tables.store(&code, &[t], &mut archive);
        let _layout = archive.take_layout();
        let (data, text) = archive.finish();
        let strips = Loader::tables(&data);
        assert_eq!(strips.len(), 1);
        assert_eq!(strips[0].len(), 126);
        assert_eq!(text.len(), 1, "static producer leaked into the runtime");
        for tint in [0., 0.25] {
            let mut block = code.block();
            block.set(t, tint).unwrap();
            let frame = code.with_uniforms(&block);
            for y in [24, 0, 8, 16] {
                let mut out = [0.; 64 * 8];
                frame.collapse_rows(PlaneRegion::rows(64, y, 8), &mut out, 64);
                for (i, pixel) in out.iter().enumerate() {
                    let j = i % 64 + 2 * (y + i / 64);
                    assert_eq!(*pixel, strips[0][j] + tint);
                }
            }
        }
    }

    #[test]
    fn number_strided_fold_terms_densely_without_changing_their_values() {
        use pixelflow_ir::{Binder, Bound, ExprArena, Fold, Monoid, OpKind};
        let binder = Binder::from_slot(0).unwrap();
        for operator in [Monoid::SUM, Monoid::MIN, Monoid::MAX, Monoid::PRODUCT] {
            let mut a = ExprArena::new();
            let i = a.push_var(binder.var());
            let mut v = i;
            for _ in 0..3 {
                v = a.push_binary(OpKind::Mul, v, i);
            }
            let x = a.push_var(0);
            let y = a.push_var(1);
            let u = a.push_binary(OpKind::Sub, x, v);
            let body = a.push_binary(OpKind::Add, u, y);
            let r = a.push_reduce(
                Fold::strided(operator, binder, 3),
                Bound::Lit(2),
                Bound::Lit(14),
                body,
            );
            let field = Kernel::from_parts(a, r);
            let mut prices = SearchModel::default();
            prices.calls.materialize.read = 1;
            let (k, d) = schedule(&field, [64, 32], &[], &prices);
            let mut tables = Tables::compile(&k, &d, &[]);
            assert_eq!(tables.size(), (1, 4), "{operator:?}");
            assert_eq!(tables.bind(&[])[0].binding().1, &[16., 625., 4096., 14641.]);
        }
    }
    #[test]
    fn bind_both_pixel_index_factors_of_a_sum_on_the_original_frame_path() {
        let arg = Uniform::new(0.);
        let shape = [64, 32];
        let field = Kernel::over_values(
            pixelflow_ir::Monoid::SUM,
            &Kernel::constant(3.),
            &Kernel::constant(11.),
            |i| {
                let u = Kernel::x().add(i).add(&arg.kernel()).sin().sin().sin();
                let v = Kernel::y().sub(i).sin().sin().sin();
                u.mul(&v)
            },
        );
        let direct = Manifold::compile_output(&field, shape, "reference");
        let mut model = SearchModel::default();
        for expected in [2, 1] {
            let (residual, choices) = schedule(&field, shape, &[arg], &model);
            let mut tables = Tables::compile_with_search(&residual, &choices, &[arg]);
            assert_eq!(tables.size().0, expected);
            if expected == 2 {
                assert_eq!(tables.size().1, 8 * (64 + 32));
            }
            let code = Manifold::compile_pixel_bands(&residual, shape, 8);
            for value in [0., 0.25] {
                let inputs = tables.bind(&[value]);
                let actual = code.with_inputs(&inputs);
                let mut block = actual.block();
                if actual.uniforms().contains(&arg.decl()) {
                    block.set(arg, value).unwrap();
                }
                let actual = actual.with_uniforms(&block);
                let mut block = direct.block();
                block.set(arg, value).unwrap();
                let reference = direct.with_uniforms(&block);
                let mut expected = [0.; 64 * 32];
                let mut observed = expected;
                reference.collapse_rows(PlaneRegion::rows(64, 0, 32), &mut expected, 64);
                for y in [24, 0, 16, 8] {
                    actual.collapse_rows(
                        PlaneRegion::rows(64, y, 8),
                        &mut observed[64 * y..][..64 * 8],
                        64,
                    );
                }
                for (got, want) in observed.into_iter().zip(expected) {
                    assert!((got - want).abs() < 1e-4, "{got} != {want}");
                }
            }
            model.calls.materialize.read = 1_000_000;
        }
    }

    #[test]
    fn a_small_fold_lifts_even_when_table_reads_are_expensive() {
        let field = Kernel::min_over(5, |i| distance(i, &Kernel::y()));
        let (mut tables, _) = plan_for(&field, [32, 4], &[]);
        assert_eq!(tables.size(), (1, 20));
        let samples = tables.bind(&[]);
        for (cell, &value) in samples[0].binding().1.iter().enumerate() {
            let a = (cell % 5) as f32 + (cell / 5) as f32 + 0.5;
            let b = a * a + a;
            assert_eq!(value, b * b);
        }
        let t = Uniform::new(0.);
        let moving = Kernel::min_over(8, |i| distance(i, &t.kernel()));
        let mut model = SearchModel::default();
        let selected = |m: &SearchModel| schedule(&moving, [64, 32], &[t], m).1.indices.len();
        assert_eq!(selected(&model), 1);
        model.calls.materialize.read = 1_000_000;
        assert_eq!(selected(&model), 1);
    }

    #[test]
    fn only_a_closed_argument_can_prove_the_table_extent() {
        let n = Uniform::new(18.);
        let t = Uniform::new(0.);
        let field = Kernel::over_values(
            pixelflow_ir::Monoid::MIN,
            &Kernel::constant(0.),
            &n.kernel(),
            |i| distance(i, &t.kernel()),
        );
        let sizes = |args: &[Uniform]| {
            let frames = core::num::NonZeroU32::MIN;
            let ((k, decisions), _) = Plan::frame(
                &field,
                crate::lattice::materialize::Frame {
                    extent: [64, 32],
                    varying: args,
                    sampling: Some(super::super::Automatic { frames }.into()),
                    frames,
                    model: &SearchModel::default(),
                    domains: Domains::WithIndices,
                },
            )
            .unwrap();
            Tables::compile(&k, &decisions, args).size()
        };
        assert_eq!(sizes(&[t]), (1, 18));
        assert_eq!(sizes(&[t, n]), (0, 0));
    }

    #[test]
    fn identical_specialized_recipes_keep_distinct_source_choices() {
        let live = Uniform::new(1.);
        let fold = |capture: Uniform| {
            Kernel::min_over(18, |i| distance(i, &capture.kernel().add(&live.kernel())))
        };
        let field = fold(Uniform::new(0.)).add(&fold(Uniform::new(0.)));
        let frames = core::num::NonZeroU32::MIN;
        let ((k, decisions), _) = Plan::frame(
            &field,
            crate::lattice::materialize::Frame {
                extent: [64, 32],
                varying: &[live],
                sampling: Some(super::super::Automatic { frames }.into()),
                frames,
                model: &SearchModel::default(),
                domains: Domains::WithIndices,
            },
        )
        .unwrap();
        let mut plan = Tables::compile(&k, &decisions, &[live]);
        assert_eq!(plan.size(), (1, 18));
        assert_eq!(plan.bind(&[2.])[0].binding().1[0], 36.);
    }

    #[test]
    fn a_contradiction_cannot_taint_an_index_with_pixel_variance() {
        let t = Uniform::new(0.);
        let p = Kernel::x().gt(&Kernel::constant(12.));
        let q = Kernel::y().lt(&Kernel::constant(8.));
        let impossible = p
            .and(&q)
            .and(&p.select(Kernel::constant(0.).gt(&Kernel::constant(1.)), &q));
        let field = Kernel::min_over(8, |i| {
            distance(i, &impossible.select(Kernel::x(), t.kernel()))
        });
        let (mut tables, _) = plan_for(&field, [64, 12], &[t]);
        assert_eq!(tables.size(), (1, 8));
        assert_eq!(tables.bind(&[2.])[0].binding().1[0], 36.);
    }

    #[test]
    fn a_mixed_guard_can_exclude_every_pixel_or_keep_the_whole_table() {
        let t = Uniform::new(0.);
        let active = t.kernel().gt(&Kernel::constant(0.));
        let left = Kernel::x().lt(&Kernel::constant(7.));
        let body = Kernel::min_over(8, |i| distance(i, &t.kernel()));
        let (mut tables, _) = plan_for(&active.and(&left).select(&body, 0.), [64, 12], &[t]);
        let first = tables.bind(&[2.]);
        assert_eq!(first[0].binding().1[0], 36.);
        let idle = tables.bind(&[-1.]);
        assert_eq!(first[0].binding().1.as_ptr(), idle[0].binding().1.as_ptr());
        let (mut either, _) = plan_for(&active.or(&left).select(&body, 0.), [64, 12], &[t]);
        assert_eq!(either.bind(&[-2.])[0].binding().1[0], 4.);
    }

    #[test]
    fn subnormal_guard_uses_the_consumer_float_mode() {
        let u = Uniform::new(0.);
        let reduction = Kernel::min_over(4, |i| distance(i, &Kernel::constant(2.)));
        let field = u.kernel().lt(&Kernel::constant(0.)).select(0., reduction);
        let (mut tables, residual) = plan_for(&field, [32, 4], &[u]);
        assert_eq!(tables.size(), (1, 4));
        let tiny = core::hint::black_box(-f32::from_bits(1));
        let args = tables.bind(&[tiny]);
        let inline = Manifold::compile(&field, [32, 4]);
        let indexed = Manifold::compile(&residual, [32, 4]).with_inputs(&args);
        let at = |m: &Manifold| {
            let mut block = m.block();
            block.set(u, tiny).expect("bind guard");
            m.with_uniforms(&block).eval_at(0., 0.)
        };
        // SAFETY: match raster evaluation and restore this test thread's mode.
        let _guard = unsafe { crate::FastMathGuard::new() };
        assert_eq!(at(&indexed), at(&inline));
    }

    #[test]
    fn repeated_predicates_cancel_and_unknown_ones_keep_demand() {
        let t = Uniform::new(0.);
        let s = Uniform::new(0.);
        let p = t.kernel().gt(&Kernel::constant(0.));
        let q = s.kernel().lt(&Kernel::constant(1.));
        let guard = p.and(&q).or(&p.and(&q.select(&q, &p)));
        let factor = Kernel::min_over(8, |i| distance(i, &t.kernel()));
        let (mut plan, _) = plan_for(&guard.select(&factor, 0.), [64, 32], &[t, s]);
        assert_eq!(plan.size(), (1, 8));
        let first = plan.bind(&[2., 3.]);
        assert_eq!(first[0].binding().1[0], 36.);
        let skipped = plan.bind(&[-1., 2.]);
        assert_eq!(
            first[0].binding().1.as_ptr(),
            skipped[0].binding().1.as_ptr()
        );
        let unknown = t.kernel().sin().lt(&Kernel::constant(0.));
        let (mut other, _) = plan_for(&p.or(&unknown).select(&factor, 0.), [64, 32], &[t]);
        assert_eq!(other.bind(&[-2.])[0].binding().1[0], 4.);
    }

    #[test]
    fn guard_can_only_skip_a_producer_when_all_readers_are_excluded() {
        let input = Uniform::new(0.);
        let guard = input.kernel().lt(&Kernel::constant(0.));
        let k = Kernel::min_over(8, |i| distance(i, &input.kernel()));
        let guarded = guard.select(&k, 0.);
        let (mut plan, _) = plan_for(&guarded, [32, 4], &[input]);
        assert_eq!(plan.size(), (1, 8));
        let first = plan.bind(&[-2.]);
        assert_eq!(first[0].binding().1[0], 4.);
        let skipped = plan.bind(&[1.]);
        assert_eq!(
            first[0].binding().1.as_ptr(),
            skipped[0].binding().1.as_ptr()
        );
        let (mut shared, _) = plan_for(&guarded.add(&k), [32, 4], &[input]);
        assert_eq!(shared.bind(&[2.])[0].binding().1[0], 36.);
    }
}

mod archive;

#[cfg(test)]
#[test]
fn aot_cells_are_captures_without_runtime_producers() {
    use crate::lattice::manifold::archive::{Archive, Loader};
    use pixelflow_search::runtime::tiles::BakedCells;

    let param = DiscreteParam::new([3, 2]);
    let shift = Uniform::new(0.);
    let value = param
        .nearest()
        .at(Kernel::x().add(&shift.kernel()), Kernel::y())
        .linked();
    let producer = Kernel::x()
        .add(&Kernel::y().mul(&Kernel::constant(10.)))
        .add(&Kernel::constant(1.));
    for sparse in [false, true] {
        let choices = Decisions {
            baked: vec![BakedCells {
                decl: param.declaration(),
                producer: producer.clone(),
                rows: sparse.then(|| Arc::from([(0, 2), (1, 3)])),
            }],
            ..Default::default()
        };
        let (field, d) = choices.bake(value.clone());
        let mut tables = Tables::compile_with_search(&field, &d, &[shift]);
        assert_eq!(tables.size(), (0, 0));
        assert!(tables.bind(&[0.]).is_empty());
        assert!(tables.bind(&[1.]).is_empty());
        let program = tables.attach(
            Manifold::compile_pixel_bands_with_search(
                &field,
                crate::lattice::manifold::Bands {
                    extent: [3, 2],
                    rows: 2,
                },
                &d.model,
            ),
            &d.prepare_shared_with_search(),
        );
        let mut archive = Archive::default();
        tables.store(&program, &[shift], &mut archive);
        let _layout = archive.take_layout();
        let (data, text) = archive.finish();
        assert_eq!(text.len(), 1, "only the reader belongs in the linked code");
        let captures = Loader::tables(&data);
        assert_eq!(captures.len(), 1);
        let expected = if sparse {
            [1., 2., 0., 0., 12., 13.]
        } else {
            [1., 2., 3., 11., 12., 13.]
        };
        assert_eq!(captures[0].as_ref(), expected);
        for dx in [0usize, 1, 0] {
            let mut block = program.block();
            block.set(shift, dx as f32).unwrap();
            let mut out = [0.; 6];
            program
                .with_uniforms(&block)
                .collapse_rows(PlaneRegion::rows(3, 0, 2), &mut out, 3);
            for (i, y) in out.iter().enumerate() {
                assert_eq!(*y, expected[3 * (i / 3) + (i % 3 + dx).min(2)]);
            }
        }
    }
}

#[cfg(test)]
#[test]
fn updated_cells_keep_in_flight_frames_and_reuse_unchanged_growth() {
    use pixelflow_search::runtime::tiles::{BakedCells, CellUpdate};
    let shape = [5, 5];
    let slot = DiscreteParam::new(shape);
    let fixed = DiscreteParam::new(shape);
    let motion = Uniform::new(0.);
    let growth = Uniform::new(0.);
    let params = [motion, growth];
    let decl = slot.declaration();
    let spans = CellSpans::new(shape, Arc::from([(0, 0), (2, 3), (1, 4), (2, 3), (0, 0)]));
    let field = slot
        .nearest()
        .at(Kernel::x().add(&motion.kernel()), Kernel::y())
        .linked();
    let producer = fixed.nearest().add(&growth.kernel());
    let choices = Decisions {
        indices: vec![(decl, producer)],
        updates: alloc::collections::BTreeMap::from([(
            decl.id,
            CellUpdate {
                spans,
                captures: vec![BakedCells {
                    decl: fixed.declaration(),
                    producer: Kernel::x().add(&Kernel::constant(10.)),
                    rows: None,
                }],
            },
        )]),
        ..Default::default()
    };
    let (field, d) = choices.bake(field);
    let mut tables = Tables::compile_with_search(&field, &d, &params);
    let mut program = tables.attach(
        Manifold::compile_pixel_bands_with_search(
            &field,
            crate::lattice::manifold::Bands {
                extent: shape,
                rows: 5,
            },
            &d.model,
        ),
        &d.prepare_shared_with_search(),
    );
    let mut bind = |motion_value: f32, g: f32| {
        let input = tables.bind(&[motion_value, g]);
        let ptr = input[0].binding().1.as_ptr();
        program.set_inputs(&input);
        let mut block = program.block();
        block.set(motion, motion_value).unwrap();
        (program.with_uniforms(&block), ptr)
    };
    let (front, first) = bind(0., 1.);
    let (moved, same) = bind(1., 1.);
    assert_eq!(first, same, "translation refreshed growth");
    let (back, next) = bind(0., 2.);
    assert_ne!(first, next, "live snapshot overwritten");
    let (third, _) = bind(0., 3.);
    let (outside, _) = bind(99., 3.);
    // Read the older frames after subsequent bindings have dropped their
    // argument objects and changed both the table and the origin.
    for (frame, center) in [
        (third, 15.),
        (back, 14.),
        (front, 13.),
        (moved, 14.),
        (outside, 0.),
    ] {
        let mut out = [0.; 25];
        frame.collapse_rows(PlaneRegion::rows(5, 0, 5), &mut out, 5);
        assert_eq!(out[12], center);
        assert_eq!(out[0], 0.);
        assert_eq!(out[24], 0.);
    }
}
