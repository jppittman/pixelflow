//! # A manifold is a kernel bound to a lattice schedule
//!
//! Compilation links immutable discrete values once. Clones share code
//! and the table directory. Each collapse has its own origin and uniforms.
//! A resizable program covers the requested rectangle with resident spans.
//! Their loop shapes are private to the scheduler. A new window size never
//! becomes a new kernel or an additional frame argument.
//!
//! This is the shape every frame path in the tree already had — the cell
//! grid's four channel programs and its packed sibling were two copies of it
//! — with nothing above it: no colour, no channels, no pixel format. Those
//! live a layer up, in `pixelflow-graphics`, which composes a packed-pixel
//! kernel and compiles it here.
//!
//! ## Output planes
//!
//! A band is written straight into the caller's plane, whose rows are however
//! many elements apart the caller says: the code's stores address
//! `row · pitch + col`, so a destination at any stride is filled in place —
//! without a staging plane — and exactly `width` samples per row
//! are written, a row's final partial batch through a masked or lane-wise
//! store. The SIMD width is nowhere in this module.
//!
//! The store is a raw vector store, type-blind bit movement, so a kernel
//! whose root is int-domain (a packed pixel, a mask) collapses through
//! `Manifold::collapse_int_rows` into a `u32` plane exactly: no float
//! operation touches the value between the root and memory.

// The compiled code is executable memory, which is `std`'s business already;
// the table of shapes it is kept in needs a lock, which is `std`'s too.
use crate::ir::Traversal as _;
extern crate std;

mod cache;
pub use cache::producer_shapes;
mod record;
mod schedule;
mod term;
use super::EXACT_F32_INDEX;
use super::uniform::Link;
pub use super::uniform::UniformBlock;
use crate::search::egraph::decision::SearchModel;
use alloc::sync::Arc;
use alloc::vec::Vec;
pub use cache::{PlaneCache, TileTable};
pub(super) use cache::{Reuse, Source};
pub use record::RecordManifold;
use std::collections::HashMap;
use std::sync::RwLock;

use crate::codegen::{
    emit::{CallContext, CompiledKernel},
    jit_cache,
};
use crate::ir::arena::{BufferDecl, BufferIdentity, UniformDecl};
use crate::ir::bounds;
use crate::ir::{Bindings, Kernel};

pub use crate::ir::discrete::{DiscreteArgument, DiscreteParam};

// The JIT reads native addresses. Codes retains captured tables. For
// changing inputs keep the owners alongside the bases, in link order.
// Two inline entries cover the cell grid without allocating on submission.
type Owner = Option<Arc<Vec<f32>>>;
#[derive(Clone)]
struct Tables {
    bases: Vec<usize>,
    owners: Vec<Owner>,
}

#[derive(Clone)]
enum Directory {
    Open,
    Inline {
        bases: [usize; 2],
        owners: [Owner; 2],
    },
    Shared(Arc<Tables>),
    /// Only a closed directory can share immutable tables and a plan whose
    /// snapshots depend exclusively on this binding's scalar arguments.
    Scheduled {
        tables: Arc<Tables>,
        plan: Arc<schedule::Schedule>,
    },
}

impl Directory {
    fn bases(&self) -> *const *const f32 {
        let words: &[usize] = match self {
            Self::Open => panic!("missing discrete arguments"),
            Self::Inline { bases, .. } => bases,
            Self::Shared(tables) | Self::Scheduled { tables, .. } => &tables.bases,
        };
        words.as_ptr().cast()
    }

    fn writable(&mut self, count: usize) -> (&mut [usize], &mut [Owner]) {
        if matches!(self, Self::Open) {
            *self = if count <= 2 {
                Self::Inline {
                    bases: [0; 2],
                    owners: [None, None],
                }
            } else {
                Self::Shared(Arc::new(Tables {
                    bases: alloc::vec![0;count],
                    owners: alloc::vec![None;count],
                }))
            };
        }
        match self {
            Self::Open => unreachable!("directory was initialized above"),
            Self::Scheduled { .. } => panic!("a closed program has no discrete inputs"),
            Self::Inline { bases, owners } => (bases, owners),
            Self::Shared(tables) => {
                let t = Arc::make_mut(tables);
                (&mut t.bases, &mut t.owners)
            }
        }
    }
}

/// A rectangular extent to collapse: `width` samples across, `rows` rows down,
/// always evaluated on `[0..width, 0..rows]`.
///
/// Any coordinate shift (pixel centers `+ 0.5`, a band offset `y0`, a camera
/// pan) belongs in the [`Kernel`] itself via ordinary constants or [`Uniform`](crate::Uniform)s,
/// never as a hidden origin on the collapse.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlaneRegion {
    /// Samples per row.
    pub width: usize,
    /// Number of rows.
    pub rows: usize,
}

impl From<crate::IndexRange> for PlaneRegion {
    fn from(range: crate::IndexRange) -> Self {
        let (x, y, w, h) = (range.x0(), range.y0(), range.width(), range.rows());
        assert!(
            x == 0 && y == 0,
            "PlaneRegion: non-zero IndexRange origin ({x}, {y}); bind shifts as Uniforms"
        );
        assert!(
            w <= EXACT_F32_INDEX && h <= EXACT_F32_INDEX,
            "region exceeds exact sample index range"
        );
        Self::new(w, h)
    }
}

impl PlaneRegion {
    /// A region of `width × rows` samples on `[0..width, 0..rows]`.
    #[must_use]
    pub const fn new(width: usize, rows: usize) -> Self {
        Self { width, rows }
    }

    pub(crate) const fn ordinal(width: usize, rows: usize) -> Self {
        Self::new(width, rows)
    }
}

use super::PIXEL_CENTER;

mod cpu {
    use super::*;

    #[derive(Clone)]
    pub struct State {
        pub(super) codes: Arc<Codes>,
        pub(super) directory: Directory,
        pub(super) cache: Option<Arc<cache::Resident>>,
    }

    impl crate::lattice::backend::Storage for crate::Cpu {
        type State<T> = State;

        fn prepare_word(
            &self,
            kernel: &Kernel,
            extent: [u32; 2],
        ) -> Result<Manifold, alloc::boxed::Box<dyn core::error::Error>> {
            Ok(Manifold::spans(kernel, extent))
        }

        type Words = Vec<u32>;
        fn words(field: Manifold) -> Result<Vec<u32>, alloc::boxed::Box<dyn core::error::Error>> {
            let [width, height] = field.extent.map(|v| v as usize);
            let mut out = alloc::vec![0; width.checked_mul(height).ok_or("pixel count overflow")?];
            let range = crate::IndexRange::new(0, 0, width, height);
            crate::Lattice::from_buffer(range, &mut out).collapse(&field);
            Ok(out)
        }

        fn rebound<T>(state: &mut State) {
            if let Directory::Scheduled { plan, .. } = &mut state.directory {
                *plan = plan.rebound();
            }
        }
    }
}

/// A kernel compiled for a lattice. Packed fields use the default word output.
/// The backend owns the executable and its destination resources.
pub struct Manifold<B: crate::LatticeBackend = crate::Cpu, T = u32> {
    pub(crate) state: B::State<T>,
    pub(crate) extent: [u32; crate::lattice::AXES],
    pub(crate) uniforms: UniformBlock,
}

impl Clone for Manifold {
    fn clone(&self) -> Self {
        Self {
            state: self.state.clone(),
            extent: self.extent,
            uniforms: self.uniforms.clone(),
        }
    }
}

impl Manifold {
    /// The scheduler's preferred number of rows per CPU task.
    pub const DEFAULT_BAND_ROWS: u32 = jit_cache::DEFAULT_BAND_ROWS;

    fn factored(kernel: &Kernel, extent: [u32; 2], output: &str) -> Option<Self> {
        // Always attempt AC spatial factorization (cost-gated inside
        // `CutStages::try_compile` so trivial kernels produce `None` and
        // degenerate cleanly to the single residual with zero overhead).
        match crate::codegen::internal::factored::CutStages::try_compile(kernel, extent) {
            Ok(Some(cuts)) => {
                let sig = &kernel.link_signature().expanded;
                let link = jit_cache::Linked {
                    kernel: (),
                    buffers: sig.buffers.clone(),
                    uniforms: sig.uniforms.clone(),
                };
                return Some(SourceProgram(kernel.clone()).bind(
                    extent,
                    link,
                    CompiledForm::Factored(Box::new(cuts)),
                ));
            }
            Ok(None) => None,
            Err(error) => panic!("Manifold: CPU output `{output}` failed to compile: {error:?}"),
        }
    }

    pub(crate) fn spans(kernel: &Kernel, extent: [u32; 2]) -> Self {
        assert!(!extent.contains(&0), "empty lattice");
        let origin = [crate::ScheduleParam::new(0), crate::ScheduleParam::new(0)];
        let registry = crate::codegen::linker::LinkRegistry::global();
        let public = &kernel.link_signature().expanded;
        let axes = bounds::scheduled(public.uniforms.len());
        let entries = if let Some(entries) = registry.spans(kernel) {
            entries
        } else {
            assert!(
                !matches!(kernel.root().get(),crate::ir::ExprData::Ref(k) if k.import().is_some()),
                "import has no scheduled collapse entry"
            );
            if !kernel.is_extracted()
                && let Some(program) = Self::factored(kernel, extent, "lattice")
            {
                return program;
            }
            let linked = jit_cache::compile_span(kernel, origin).expect("span compilation failed");
            alloc::vec![(axes, linked.kernel)]
        };
        let mut link = jit_cache::explicit(kernel, ());
        link.uniforms.extend(origin.map(|p| p.decl()));
        link.uniforms.push(crate::ScheduleParam::new(1).decl());
        let mut program = Self::from_entries(kernel, extent, link, entries);
        let codes = Arc::get_mut(&mut program.state.codes).expect("new resident span");
        codes.make_resident();
        codes.spans = Some(Bindings::new(&codes.link.decls));
        program.uniforms = UniformBlock::for_kernel(kernel);
        program
    }

    /// Bind the dimensions of the next draw without touching code or captures.
    pub fn set_extent(
        &mut self,
        extent: [u32; 2],
    ) -> Result<(), alloc::boxed::Box<dyn core::error::Error>> {
        if self.state.codes.spans.is_none() && self.state.codes.cuts.is_none() {
            return Err("fixed region has no resizable schedule".into());
        }
        if extent.contains(&0)
            || extent
                .iter()
                .any(|&n| u64::from(n - 1) > crate::ir::Fold::EXACT_BOUND)
        {
            return Err("invalid lattice extent".into());
        }
        if extent != self.extent
            && let Directory::Scheduled { tables, .. } = &self.state.directory
        {
            // The finite projection only covers its original domain. The
            // resident sweep covers every other extent without new code.
            self.state.directory = Directory::Shared(Arc::clone(tables));
        }
        self.extent = extent;
        Ok(())
    }

    pub(crate) fn has_spans(&self) -> bool {
        self.state.codes.spans.is_some()
    }

    /// Bind one resident span. The caller supplies the absolute position
    /// within the destination, including any worker's starting offset.
    pub(crate) fn span_at(&self, x: usize, y: usize, count: usize) -> Self {
        let codes = &self.state.codes;
        let layout = codes.spans.as_ref().expect("span schedule");
        let public = self
            .uniforms
            .values()
            .unwrap_or_else(|open| panic!("Manifold: {open}"));
        let mut values = layout.clone();
        assert!((1..=bounds::SPAN_WORDS).contains(&count));
        assert!(
            [x, y]
                .into_iter()
                .all(|n| n as u64 <= crate::ir::Fold::EXACT_BOUND),
            "inexact lattice coordinate"
        );
        assert_eq!(codes.link.decls.len(), public.len() + 3);
        for (slot, value) in public
            .iter()
            .copied()
            .chain([x as f32, y as f32, count as f32])
            .enumerate()
        {
            values.set(slot, value).expect("invalid span argument");
        }
        Self {
            uniforms: UniformBlock {
                values,
                link: Arc::clone(&codes.link),
            },
            ..self.clone()
        }
    }

    pub(super) fn regions_with(
        kernel: &Kernel,
        extent: [u32; 2],
        regions: impl IntoIterator<Item = [u32; 2]>,
        mut compile: impl FnMut(
            &Kernel,
            bounds::Axes,
        ) -> Result<jit_cache::Linked, crate::codegen::CompileError>,
    ) -> Self {
        assert!(!extent.contains(&0), "empty resident extent");
        let shape = bounds::fixed(extent);
        let linked = compile(kernel, shape).expect("compile region");
        let mut program = Self::from_link(kernel, shape, linked);
        let codes = Arc::get_mut(&mut program.state.codes).expect("fresh region program");
        codes.make_resident();
        for size in regions {
            assert!(!size.contains(&0), "empty resident region");
            let shape = bounds::fixed(size);
            if codes.resident.iter().any(|(s, _)| *s == shape) {
                continue;
            }
            let entry = compile(kernel, shape).expect("compile edge region");
            codes.check_link(&entry);
            codes.resident.push((shape, entry.kernel));
        }
        program
    }

    fn from_link(kernel: &Kernel, shape: bounds::Axes, linked: jit_cache::Linked) -> Self {
        let link = jit_cache::Linked {
            kernel: (),
            buffers: linked.buffers,
            uniforms: linked.uniforms,
        };
        Self::from_entries(
            kernel,
            shape.extent(),
            link,
            alloc::vec![(shape, linked.kernel)],
        )
    }

    fn from_entries(
        kernel: &Kernel,
        extent: [u32; 2],
        linked: jit_cache::Linked<()>,
        compiled: Vec<(bounds::Axes, Arc<CompiledKernel>)>,
    ) -> Self {
        SourceProgram(kernel.clone()).bind(extent, linked, CompiledForm::Entries(compiled))
    }
}

enum CompiledForm {
    Entries(Vec<(bounds::Axes, Arc<CompiledKernel>)>),
    Factored(Box<crate::codegen::internal::factored::CutStages>),
}

impl SourceProgram {
    fn bind(self, extent: [u32; 2], linked: jit_cache::Linked<()>, form: CompiledForm) -> Manifold {
        let (compiled, cuts) = match form {
            CompiledForm::Entries(entries) => (entries, None),
            CompiledForm::Factored(cuts) => (Vec::new(), Some(*cuts)),
        };
        let source = self;

        let defaults = Bindings::new(&linked.uniforms);
        let values = source.captures();
        let mut captured = Vec::with_capacity(linked.buffers.len());
        for decl in &linked.buffers {
            assert!(decl.width > 0 && decl.height > 0, "empty discrete domain");
            assert!(
                buffer_len(decl) <= EXACT_F32_INDEX,
                "Lattice::compile: buffer of {} elements exceeds the \
                 exactly f32-indexable range (2^24); gathers would alias \
                 adjacent samples",
                buffer_len(decl)
            );
            if let Some(data) = values.get(&decl.id) {
                assert_eq!(
                    data.len(),
                    buffer_len(decl),
                    "invalid discrete table length"
                );
                captured.push(Some(data.as_ptr().expose_provenance()));
            } else {
                captured.push(None);
            }
        }
        let parameters = captured.iter().filter(|entry| entry.is_none()).count();
        let directory = if parameters == 0 {
            let bases = core::mem::take(&mut captured)
                .into_iter()
                .map(|p| p.expect("closed table"))
                .collect();
            Directory::Shared(Arc::new(Tables {
                bases,
                owners: Vec::new(),
            }))
        } else {
            Directory::Open
        };
        let slots: Arc<[BufferDecl]> = linked.buffers.into();
        let declared = source.0.uniforms();
        let link = Arc::new(Link::new(linked.uniforms.clone(), declared));
        Manifold {
            state: cpu::State {
                codes: Arc::new(Codes {
                    source,
                    slots,
                    captured,
                    parameters,
                    link: Arc::clone(&link),
                    spans: None,
                    resident: Vec::new(),
                    compiled: RwLock::new(ShapeCache {
                        schedule: None,
                        entries: compiled,
                        linearized: Vec::new(),
                    }),
                    cuts,
                }),
                directory,
                cache: None,
            },
            extent,
            uniforms: UniformBlock {
                values: defaults,
                link,
            },
        }
    }
}

impl<B: crate::LatticeBackend, T> Manifold<B, T> {
    /// The lattice extents this manifold was compiled for, `[x, y]`.
    #[must_use]
    pub fn extent(&self) -> [u32; crate::lattice::AXES] {
        self.extent
    }

    /// The kernel's arguments, in the order the block holds them.
    #[must_use]
    pub fn uniforms(&self) -> &[UniformDecl] {
        &self.uniforms.link.decls
    }

    /// The kernel's schedule-stage parameters (loop bounds fixed per plan).
    pub fn schedule_params(&self) -> impl Iterator<Item = &UniformDecl> {
        self.uniforms
            .link
            .decls
            .iter()
            .filter(|decl| decl.id.stage() == crate::ir::arena::BindingStage::Schedule)
    }

    /// Prepare a reusable block initialized from this manifold. Allocate
    /// writable values here so the first frame can update them in place.
    #[must_use]
    pub fn block(&self) -> UniformBlock {
        UniformBlock {
            values: self.uniforms.values.detached(),
            link: Arc::clone(&self.uniforms.link),
        }
    }

    /// Install a complete snapshot without compiling or copying device resources.
    ///
    /// # Panics
    /// Panics for an unrelated block or a missing argument.
    pub fn set_uniforms(&mut self, block: &UniformBlock) {
        assert!(
            Arc::ptr_eq(&block.link, &self.uniforms.link),
            "Manifold::with_uniforms: the block was laid out for a different program"
        );
        if let Err(open) = block.values() {
            panic!("Manifold::with_uniforms: {open}");
        }
        self.uniforms.values = block.values.clone();
        B::rebound::<T>(&mut self.state);
    }

    /// Bind a scheduler count to the resident program.
    pub fn set_schedule(
        &mut self,
        param: crate::ScheduleParam,
        count: u32,
    ) -> Result<(), crate::WrongArguments> {
        self.uniforms.set_schedule(param, count)?;
        B::rebound::<T>(&mut self.state);
        Ok(())
    }

    /// Update one linked argument by identity.
    pub fn set(
        &mut self,
        uniform: impl Into<crate::ir::arena::UniformIdentity>,
        value: f32,
    ) -> Result<(), crate::WrongArguments> {
        self.uniforms.set(uniform, value)?;
        B::rebound::<T>(&mut self.state);
        Ok(())
    }
}

impl Manifold {
    /// Bind schedule-stage parameters (such as loop trip counts) and return
    /// a manifold ready to accept frame uniforms / discrete inputs and collapse,
    /// without recompiling the program.
    ///
    /// # Panics
    ///
    /// Panics if any parameter is unknown to this manifold or any count exceeds
    /// the exact fold bound (`2²⁴`).
    #[must_use]
    pub fn with_schedule_params(&self, bindings: &[(crate::ir::ScheduleParam, u32)]) -> Self {
        let mut block = self.block();
        for &(param, count) in bindings {
            block
                .set_schedule(param, count)
                .unwrap_or_else(|err| panic!("Manifold::with_schedule_params: {err}"));
        }
        self.with_uniforms(&block)
    }

    #[cfg(test)]
    pub(crate) fn cut_counts(&self) -> Option<(usize, usize, usize)> {
        self.state.codes.cuts.as_ref().map(|c| c.cut_counts())
    }

    /// Only slots without a capture or a cache producer need frame snapshots.
    pub(crate) fn open_inputs(&self) -> impl Iterator<Item = &BufferDecl> {
        let fixed = self
            .state
            .cache
            .as_deref()
            .map_or(&self.state.codes.captured[..], cache::Resident::fixed);
        self.state
            .codes
            .slots
            .iter()
            .zip(fixed)
            .filter_map(|(decl, base)| base.is_none().then_some(decl))
    }

    /// Select the snapshots read by this pass from a shared frame.
    /// A channel or schedule variant can omit inputs read by its siblings.
    /// Binding still requires exactly one value per open parameter.
    pub(crate) fn project_inputs<'a>(
        &'a self,
        inputs: &'a [DiscreteArgument],
    ) -> impl Iterator<Item = DiscreteArgument> + 'a {
        inputs
            .iter()
            .filter(|arg| self.open_inputs().any(|slot| arg.param.matches(slot)))
            .cloned()
    }

    /// Apply discrete arguments and keep this program available for other calls.
    #[must_use]
    pub fn with_inputs(&self, values: &[DiscreteArgument]) -> Self {
        let mut frame = self.clone();
        frame.set_inputs(values);
        frame
    }

    /// Replace the changing discrete values, reusing the directory when
    /// uniquely held. A previous frame keeps its snapshot via copy-on-write.
    ///
    /// # Panics
    /// Each open parameter must receive exactly one value of its declared shape.
    pub fn set_inputs(&mut self, values: &[DiscreteArgument]) {
        let cached = self.state.cache.as_deref();
        let open = self.state.codes.parameters - cached.map_or(0, cache::Resident::count);
        if values.is_empty() {
            assert_eq!(open, 0, "missing discrete arguments");
            return;
        }
        assert_eq!(
            values.len(),
            open,
            "expected one value per discrete parameter"
        );
        let fixed = cached.map_or(&self.state.codes.captured[..], cache::Resident::fixed);
        // On a caught panic a partially updated directory must never be callable.
        let mut directory = core::mem::replace(&mut self.state.directory, Directory::Open);
        let (bases, owners) = directory.writable(self.state.codes.slots.len());
        for (slot, decl) in self.state.codes.slots.iter().enumerate() {
            if let Some(base) = fixed[slot] {
                bases[slot] = base;
                continue;
            }
            let arg = values
                .iter()
                .find(|v| v.param.matches(decl))
                .expect("missing discrete argument or wrong domain");
            assert_eq!(
                arg.samples.len(),
                buffer_len(decl),
                "invalid discrete argument length"
            );
            owners[slot] = Some(Arc::clone(&arg.samples));
            bases[slot] = arg.samples.as_ptr().expose_provenance();
        }
        self.state.directory = directory;
    }
}

/// Elements a declaration promises.
///
/// # Panics
///
/// Panics if the product overflows `usize`. A wrapped length would be SMALL,
/// so the linker would accept a correspondingly small buffer while the compiled
/// kernel still declared the true row width — and the gathers would read
/// billions of elements past the end through an entirely safe API.
fn buffer_len(decl: &BufferDecl) -> usize {
    (decl.width as usize)
        .checked_mul(decl.height as usize)
        .expect("Manifold: declared buffer length overflows usize")
}

/// The code a manifold's kernel compiles to, per shape it has been collapsed
/// at. The shape is what the code *is* — its loop bounds are the extent —
/// so a band of a new shape is a compile, through the global shape-keyed
/// cache, and a band of a shape seen before is a lookup that allocates
/// nothing. Shared between a [`Manifold`] and every [`Manifold`] made
/// from it, so a shape one frame compiled is the next frame's hit.
struct Codes {
    captured: Vec<Option<usize>>,
    parameters: usize,
    source: SourceProgram,
    /// The link every shape's code binds against — the same for all of
    /// them, since the link is a function of the kernel's structure alone,
    /// and checked to be when a new shape is compiled.
    slots: Arc<[BufferDecl]>,
    link: Arc<Link>,
    spans: Option<Bindings>,
    resident: Vec<(bounds::Axes, Arc<CompiledKernel>)>,
    compiled: RwLock<ShapeCache>,
    cuts: Option<crate::codegen::internal::factored::CutStages>,
}

struct SourceProgram(Kernel);
impl SourceProgram {
    fn kernel(&self) -> &Kernel {
        &self.0
    }
    fn captures(&self) -> HashMap<BufferIdentity, &Arc<[f32]>> {
        self.0.buffer_data().collect()
    }
}
struct ShapeCache {
    // A new shape must use the same policy as the prepared bands. This
    // ownership also distinguishes producer caches across model fits.
    schedule: Option<Arc<SearchModel>>,
    entries: Vec<(bounds::Axes, Arc<CompiledKernel>)>,
    linearized: Vec<(crate::codegen::internal::Linearize, Arc<CompiledKernel>)>,
}

impl Codes {
    fn check_link(&self, linked: &jit_cache::Linked) {
        assert!(
            linked.buffers[..] == self.slots[..] && linked.uniforms[..] == self.link.decls[..],
            "Manifold: a kernel's link changed with the shape it was compiled at"
        );
    }

    fn make_resident(&mut self) {
        let shapes = self.compiled.get_mut().expect("fresh shape cache poisoned");
        self.resident = core::mem::take(&mut shapes.entries);
    }

    #[cfg_attr(not(test), expect(dead_code, reason = "used by unit tests"))]
    fn retain_policy(&mut self, policy: Option<Arc<SearchModel>>) {
        let shapes = self.compiled.get_mut().expect("fresh shape cache poisoned");
        shapes.schedule = policy;
    }

    #[cfg_attr(not(test), expect(dead_code, reason = "used by unit tests"))]
    fn same_policy(&self, model: Option<&Arc<SearchModel>>) -> bool {
        let cache = self.compiled.read().expect("shape cache poisoned");
        match (&cache.schedule, model) {
            (None, None) => true,
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            _ => false,
        }
    }

    /// Run `f` on the code for `shape`, compiling it first on the first
    /// request for that shape.
    fn with<R>(&self, shape: bounds::Axes, f: impl FnOnce(&Arc<CompiledKernel>) -> R) -> R {
        if let Some((_, code)) = self.resident.iter().find(|(s, _)| *s == shape) {
            return f(code);
        }
        assert!(self.spans.is_none(), "scheduler requested an unlinked span");
        let policy = {
            let table = self.compiled.read().expect("Manifold: code table poisoned");
            if let Some((_, code)) = table.entries.iter().find(|(s, _)| *s == shape) {
                return f(code);
            }
            table.schedule.clone()
        };
        let linked = jit_cache::FrameImages::new(policy.as_deref())
            .rows(self.source.kernel(), shape)
            .expect("Manifold: kernel failed to compile at a band's shape");
        self.check_link(&linked);
        let mut table = self
            .compiled
            .write()
            .expect("Manifold: code table poisoned");
        // A concurrent compiler can have published this shape under the
        // same policy. Keep a single entry in this manifold.
        if !table.entries.iter().any(|(s, _)| *s == shape) {
            table.entries.push((shape, Arc::clone(&linked.kernel)));
        }
        f(&linked.kernel)
    }

    /// Run `f` on the contravariantly linearized 1D code for a dense `shape`,
    /// compiling and caching it on first use.
    fn with_linearized<R>(
        &self,
        shape: bounds::Axes,
        lin: crate::codegen::internal::Linearize,
        f: impl FnOnce(&Arc<CompiledKernel>) -> R,
    ) -> R {
        assert!(self.spans.is_none(), "scheduler requested an unlinked span");
        let policy = {
            let table = self.compiled.read().expect("Manifold: code table poisoned");
            if let Some((_, code)) = table.linearized.iter().find(|(k, _)| *k == lin) {
                return f(code);
            }
            table.schedule.clone()
        };
        let linked = crate::codegen::internal::FrameImagesInternal::compile_linearized(
            &jit_cache::FrameImages::new(policy.as_deref()),
            self.source.kernel(),
            shape,
            lin,
        )
        .expect("Manifold: linearized dense kernel failed to compile");
        self.check_link(&linked);
        let mut table = self
            .compiled
            .write()
            .expect("Manifold: code table poisoned");
        if !table.linearized.iter().any(|(k, _)| *k == lin) {
            table.linearized.push((lin, Arc::clone(&linked.kernel)));
        }
        f(&linked.kernel)
    }
}

impl Manifold {
    /// Code for the shapes prepared up front. A second agent can link these
    /// entries before it takes ownership of a real-time device.
    pub(crate) fn resident_entries(&self) -> impl Iterator<Item = &CompiledKernel> {
        self.state
            .codes
            .resident
            .iter()
            .map(|(_, code)| code.as_ref())
    }

    /// Use a prepared row prefix when it can cover a short device pull.
    /// A resident singleton guarantees every remainder can be covered.
    pub(crate) fn row_prefix(&self, width: usize) -> usize {
        if self.has_spans() {
            return width.min(bounds::SPAN_WORDS);
        }
        let mut best = 0;
        let mut singleton = false;
        for (shape, _) in &self.state.codes.resident {
            let [w, h] = shape.extent();
            if h == 1 && w as usize <= width {
                best = best.max(w as usize);
                singleton |= w == 1;
            }
        }
        if singleton {
            return best;
        }
        width
    }

    /// Take a snapshot of the scalar arguments for this frame.
    ///
    /// # Panics
    ///
    /// Panics if `block` was made by a different program: its offsets would
    /// be another kernel's, and the values would land in the wrong arguments
    /// with entirely plausible pixels. Panics if the block has an argument
    /// with no value ([`OpenArguments`](crate::OpenArguments)).
    #[must_use]
    pub fn with_uniforms(&self, block: &UniformBlock) -> Self {
        let mut bound = self.clone();
        bound.set_uniforms(block);
        bound
    }

    /// Evaluate this manifold at `(0, 0)` — a single-sample `1×1` collapse
    /// using its currently bound uniforms and discrete inputs.
    #[must_use]
    pub fn eval(&self) -> f32 {
        let mut out = [0.0f32];
        self.collapse_rows(PlaneRegion::new(1, 1), &mut out);
        out[0]
    }

    /// Collapse the region densely into `out`.
    pub(crate) fn collapse_rows(&self, region: PlaneRegion, out: &mut [f32]) {
        self.check("collapse_rows", region, out.len());
        // SAFETY: see `collapse`. `out` is an `f32` plane, which is what the
        // code writes, and `check` proved it holds the band.
        unsafe { self.collapse(region, out.as_mut_ptr()) }
    }

    /// [`Manifold::collapse_rows`] for a kernel whose root is int-domain:
    /// each lane already holds a bit pattern (a packed pixel, a mask), and the
    /// store is a raw vector store — type-blind bit movement — so writing
    /// through the ABI's `*mut f32` into a `u32` plane is exact.
    pub(crate) fn collapse_int_rows(&self, region: PlaneRegion, out: &mut [u32]) {
        self.check("collapse_int_rows", region, out.len());
        // SAFETY: see `collapse`. `u32` and `f32` share size and alignment,
        // and the store moves the root's bit pattern without interpreting it.
        unsafe { self.collapse(region, out.as_mut_ptr().cast::<f32>()) }
    }

    /// The guard that a destination of `out_len` elements can hold the dense band.
    fn check(&self, what: &str, region: PlaneRegion, out_len: usize) {
        let (width, rows) = (region.width, region.rows);
        assert!(width > 0 && rows > 0, "{what}: empty region {width}×{rows}");
        let needed = rows
            .checked_mul(width)
            .expect("collapse: band span overflows usize");
        assert!(
            out_len >= needed,
            "{what}: plane of {out_len} elements cannot hold {rows}×{width}"
        );
    }

    /// # Safety
    ///
    /// `out` must be writable for `rows * width` 4-byte elements — which
    /// [`Manifold::check`] asserted for the slice it came from.
    unsafe fn collapse(&self, region: PlaneRegion, out: *mut f32) {
        // SAFETY: same region and output as supplied by the caller.
        unsafe { self.collapse_at(region, [0, 0], out) }
    }

    pub(crate) fn write_region<T: crate::lattice::backend::Sample>(
        &self,
        range: crate::IndexRange,
        out: &mut [T],
    ) {
        let region = PlaneRegion::new(range.width(), range.rows());
        self.check("write_region", region, out.len());
        assert_eq!(size_of::<T>(), size_of::<f32>());
        assert_eq!(align_of::<T>(), align_of::<f32>());
        // SAFETY: Sample is internal and only implemented for f32 and u32.
        // The checked destination has one word per lattice point.
        unsafe { self.collapse_at(region, [range.x0(), range.y0()], out.as_mut_ptr().cast()) }
    }

    unsafe fn collapse_at(&self, region: PlaneRegion, origin: [usize; 2], out: *mut f32) {
        if origin == [0, 0]
            && !self.has_spans()
            && let Some(bound) = self.projected_on(region)
        {
            // SAFETY: the prepared residual fills this same checked region.
            unsafe { bound.collapse(region, out) };
            return;
        }
        if self.has_spans() && !Arc::ptr_eq(&self.uniforms.link, &self.state.codes.link) {
            // SAFETY: the caller validated this dense output region.
            let dst = unsafe { core::slice::from_raw_parts_mut(out, region.width * region.rows) };
            crate::Lattice::from_buffer(
                crate::IndexRange::new(origin[0], origin[1], region.width, region.rows),
                dst,
            )
            .collapse(self);
            return;
        }
        let uniforms = self
            .uniforms
            .values()
            .unwrap_or_else(|open| panic!("Manifold: {open}"));
        let tables = self.state.directory.bases();
        if let Some(cache) = &self.state.cache {
            cache.prepare(
                uniforms,
                crate::IndexRange::new(origin[0], origin[1], region.width, region.rows),
            );
        }
        if let Some(cuts) = &self.state.codes.cuts {
            // SAFETY: `tables` has one base pointer per `self.state.codes.slots`
            // entry, `uniforms` has one value per `self.state.codes.link.decls`
            // entry, and `check()` established `out` capacity for `region`
            // at `stride`.
            unsafe {
                cuts.collapse(
                    [region.width, region.rows],
                    origin,
                    crate::codegen::internal::factored::CallerBindings {
                        uniform_decls: &self.state.codes.link.decls,
                        uniform_values: uniforms,
                        buffer_decls: &self.state.codes.slots,
                        table_bases: tables,
                    },
                    crate::codegen::internal::factored::OutputPlane { ptr: out },
                );
            }
            return;
        }
        let shape = bounds::fixed([region.width as u32, region.rows as u32]);
        let context = CallContext {
            tables,
            uniforms: uniforms.as_ptr(),
        };
        if self.has_spans() {
            let [(_, code)] = self.state.codes.resident.as_slice() else {
                panic!("expected one scheduled body")
            };
            assert_eq!(region.rows, 1);
            assert_eq!(uniforms.last(), Some(&(region.width as f32)));
            // SAFETY: the bound width equals the checked destination length.
            unsafe { code.call_tables(context, out) };
            return;
        }
        // Dense 2D collapse with no resident pre-compiled entry can be
        // contravariantly linearized onto a 1D `[W * H, 1]` sweep with at most
        // 1 tail store instead of `H` per-row tail stores.
        if !self.has_spans()
            && !self.state.codes.resident.iter().any(|(s, _)| *s == shape)
            && let crate::codegen::internal::DensePlan::Linearize(lin) =
                crate::codegen::internal::dense_plan(
                    shape.extent(),
                    crate::codegen::internal::TailPadding::Exact,
                )
        {
            self.state.codes.with_linearized(shape, lin, |code| {
                // SAFETY: `out` is contiguous for `W * H == lin.len` elements.
                // The directory owners outlive the call and the link matches.
                unsafe { code.call_tables(context, out) }
            });
            return;
        }
        self.state.codes.with(shape, |code| {
            // SAFETY: the directory owners outlive the call. Each extent
            // matches the link and the caller checked output capacity.
            unsafe { code.call_tables(context, out) }
        });
    }

    /// Collapse a dense `region` into a freshly allocated buffer whose backing
    /// length is rounded up to a multiple of the active SIMD lane width so the
    /// sweep emits zero tail stores, then truncate back to `width * rows`.
    ///
    /// Returns `None` when 2D collapse is preferable (e.g. `width % L == 0` or
    /// wide rows where Y-LICM dominates), or when the manifold uses a scheduled
    /// projection, page layout, cover, resident shape, or closed linked source.
    pub(super) fn collapse_padded(&self, region: PlaneRegion) -> Option<Vec<f32>> {
        let (Ok(w), Ok(h)) = (u32::try_from(region.width), u32::try_from(region.rows)) else {
            return None;
        };
        if self.has_spans()
            || self.state.codes.cuts.is_some()
            || w == 0
            || h == 0
            || self.projected_on(region).is_some()
        {
            return None;
        }
        let shape = bounds::fixed([w, h]);
        if self.state.codes.resident.iter().any(|(s, _)| *s == shape) {
            return None;
        }
        let plan = crate::codegen::internal::dense_plan(
            [w, h],
            crate::codegen::internal::TailPadding::Pad,
        );
        if matches!(plan, crate::codegen::internal::DensePlan::Rows2D) {
            return None;
        }
        let uniforms = self
            .uniforms
            .values()
            .unwrap_or_else(|open| panic!("Manifold: {open}"));
        let tables = self.state.directory.bases();
        if let Some(cache) = &self.state.cache {
            cache.prepare(
                uniforms,
                crate::IndexRange::new(0, 0, region.width, region.rows),
            );
        }
        let context = CallContext {
            tables,
            uniforms: uniforms.as_ptr(),
        };
        let logical_len = region.width.checked_mul(region.rows)?;
        // SAFETY: restore caller's FP mode after the collapse.
        let _guard = unsafe { crate::FastMathGuard::new() };
        match plan {
            crate::codegen::internal::DensePlan::Rows2D => None,
            crate::codegen::internal::DensePlan::Pad1D(padded_len) => {
                let mut buffer = alloc::vec![0.0f32; padded_len as usize];
                self.state
                    .codes
                    .with(bounds::fixed([padded_len, 1]), |code| {
                        // SAFETY: `buffer` holds `padded_len` writable `f32`s.
                        unsafe { code.call_tables(context, buffer.as_mut_ptr()) }
                    });
                buffer.truncate(logical_len);
                Some(buffer)
            }
            crate::codegen::internal::DensePlan::Linearize(lin) => {
                let mut buffer = alloc::vec![0.0f32; lin.len as usize];
                self.state.codes.with_linearized(shape, lin, |code| {
                    // SAFETY: `buffer` holds `lin.len` writable `f32`s.
                    unsafe { code.call_tables(context, buffer.as_mut_ptr()) }
                });
                buffer.truncate(logical_len);
                Some(buffer)
            }
        }
    }
}

impl crate::Lattice {
    /// Serialize an extracted expression with its input signature. The
    /// destination dimensions are bound only when the program is scheduled.
    pub fn export(field: &Kernel, out: &mut Vec<u8>) {
        let slots = &field.link_signature().expanded;
        term::word(out, slots.key.len());
        out.extend_from_slice(&slots.key);
        let (arena, root) = term::extract(field, [bounds::SPAN_WORDS as u32, 1]);
        term::write(out, &arena, root);
    }

    /// Relink the extraction against this field's actual arguments.
    #[must_use]
    pub fn import(field: &Kernel, mut bytes: &[u8]) -> Kernel {
        let linked = term::bind(field, &mut bytes);
        assert!(bytes.is_empty(), "trailing bytes in an extraction");
        linked
    }
}

#[cfg(test)]
mod tests {
    use super::super::uniform::{ArityMismatch, UnknownUniform, WrongArguments};
    use super::*;
    use crate::ir::Uniform;
    use alloc::vec;

    /// `x * 100 + y` — every sample names the coordinate it was taken at, so a
    /// misplaced row or column is visible in the value rather than only in a
    /// difference.
    fn coordinate_kernel() -> Kernel {
        Kernel::x().mul(&Kernel::constant(100.0)).add(&Kernel::y())
    }

    #[test]
    fn resident_regions_use_the_common_collapse_without_dynamic_lookup() {
        use crate::DiscreteManifold;
        let table = DiscreteManifold::new((0..64).map(|n| n as f32).collect(), 32, 2);
        let offset = Uniform::new(0.);
        let field = table.kernel().add(&offset.kernel());
        let program = crate::Lattice::new([8, 2]).compile(&field);
        let mut block = program.block();
        block.set(offset, 0.5).unwrap();
        let bound = program.with_uniforms(&block);
        // Any fallback lookup must fail loudly rather than deadlock this test.
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = program.state.codes.compiled.write().unwrap();
            panic!("poison dynamic shape cache");
        }))
        .expect_err("test requires a poisoned shape cache");
        for (width, rows) in [(1, 1), (19, 1), (7, 2), (8, 2)] {
            let mut samples = [-1.; 66];
            bound.collapse_rows(
                PlaneRegion::new(width, rows),
                &mut samples[1..1 + width * rows],
            );
            assert_eq!(samples[0], -1.);
            assert_eq!(samples[1 + width * rows], -1.);
            for y in 0..rows {
                for x in 0..width {
                    assert_eq!(samples[1 + y * width + x], (y * 32 + x) as f32 + 0.5);
                }
            }
        }
    }

    fn expected(col: usize, row: usize) -> f32 {
        col as f32 * 100.0 + row as f32
    }

    #[test]
    fn a_band_collapses_its_rows_with_an_explicit_y_uniform() {
        let band_y = Uniform::new(0.0);
        let shifted = coordinate_kernel().at([Kernel::x(), Kernel::y().add(&band_y.kernel())]);
        let program = crate::Lattice::new([8, 8]).compile(&shifted);
        let (width, y0, rows) = (5, 4, 3);
        let mut block = program.block();
        block.set(band_y, y0 as f32).unwrap();
        let mut out = vec![0.0f32; rows * width];
        program
            .with_uniforms(&block)
            .collapse_rows(PlaneRegion::new(width, rows), &mut out);
        for row in 0..rows {
            for col in 0..width {
                let want = expected(col, y0 + row);
                assert!(
                    (out[row * width + col] - want).abs() < 1e-3,
                    "row {row} col {col}: {} != {want}",
                    out[row * width + col]
                );
            }
        }
    }

    #[test]
    fn independent_batches_keep_their_guards() {
        const SPLIT: usize = 16;
        let x = Kernel::x();
        let positive = coordinate_kernel();
        let negative = Kernel::y().sub(&x.mul(&Kernel::constant(100.)));
        let field = x
            .gt(&Kernel::constant(SPLIT as f32))
            .select(&positive, &negative);
        let frame = crate::Lattice::new([(SPLIT * 3) as u32, 9]).compile(&field);
        for width in 1..=SPLIT * 3 {
            let mut out = vec![-999.; width * 3 + 2];
            frame.collapse_rows(PlaneRegion::new(width, 3), &mut out[1..1 + width * 3]);
            assert_eq!(out[0], -999.);
            assert_eq!(out[width * 3 + 1], -999.);
            for (row, line) in out[1..1 + width * 3].chunks_exact(width).enumerate() {
                for (col, &value) in line.iter().enumerate() {
                    let want = if col <= SPLIT {
                        row as f32 - col as f32 * 100.
                    } else {
                        expected(col, row)
                    };
                    assert_eq!(value, want, "{width} columns, row {row} col {col}");
                }
            }
        }
    }

    /// All stripes use the same resident body, including the first draw.
    #[test]
    fn a_band_of_a_new_size_reuses_the_scheduled_body() {
        let band_y = Uniform::new(0.0);
        let shifted = coordinate_kernel().at([Kernel::x(), Kernel::y().add(&band_y.kernel())]);
        let program = crate::Lattice::new([16, 24]).compile(&shifted);
        let mut out = vec![0.0f32; 16 * 24];
        let mut block = program.block();
        for stripe in 0..3 {
            block.set(band_y, (stripe * 8) as f32).unwrap();
            program
                .with_uniforms(&block)
                .collapse_rows(PlaneRegion::new(16, 8), &mut out[stripe * 8 * 16..]);
        }
        for row in 0..24 {
            for col in 0..16 {
                let want = expected(col, row);
                assert!(
                    (out[row * 16 + col] - want).abs() < 1e-3,
                    "row {row} col {col}"
                );
            }
        }
        let shapes = program.state.codes.compiled.read().unwrap().entries.len();
        assert_eq!(
            shapes, 0,
            "drawing a stripe must not create a specialization"
        );
    }

    /// An int-domain root reaches memory as the bit pattern the kernel built,
    /// with no float operation in between — including through a row's final
    /// partial batch, which is why the width here is not a whole batch.
    #[test]
    fn an_int_domain_root_collapses_into_a_u32_plane_bit_exactly() {
        let kernel = Kernel::x()
            .trunc_to_int()
            .shl(8)
            .or(&Kernel::y().trunc_to_int())
            .into_kernel();
        let width = 17;
        let program = crate::Lattice::new([width as u32, 4]).compile(&kernel);
        let frame = &program;
        let mut out = vec![0u32; 2 * width];
        frame.collapse_int_rows(PlaneRegion::new(width, 2), &mut out);
        for row in 0..2u32 {
            for col in 0..width as u32 {
                assert_eq!(
                    out[row as usize * width + col as usize],
                    (col << 8) | row,
                    "row {row} col {col}"
                );
            }
        }
    }

    /// The parameter's domain and the traversal extent are independent.
    #[test]
    fn a_discrete_argument_collapses_its_samples() {
        let buffer = DiscreteParam::new([4, 3]);
        let (bw, bh) = (4u32, 3u32);
        let data: Vec<f32> = (0..bw * bh).map(|i| i as f32 * 0.25).collect();
        let kernel = buffer.nearest().at([Kernel::x(), Kernel::y()]);
        let program = crate::Lattice::new([bw, bh]).compile(&kernel);
        assert_eq!(
            program.state.codes.slots.len(),
            1,
            "the sampler's slot must survive to the compiled program"
        );
        let frame = program.with_inputs(&[buffer.snapshot(Arc::new(data.clone()))]);
        let (width, rows) = (bw as usize, bh as usize);
        let mut out = vec![0.0f32; rows * width];
        frame.collapse_rows(PlaneRegion::new(width, rows), &mut out);
        assert_eq!(out, data, "the collapse did not read the bound buffer");
    }

    #[test]
    #[should_panic(expected = "missing discrete arguments")]
    fn a_declared_slot_with_no_buffer_is_refused() {
        let buffer = DiscreteParam::new([4, 4]);
        let kernel = buffer.nearest().at([Kernel::x(), Kernel::y()]);
        let program = crate::Lattice::new([4, 4]).compile(&kernel);
        let _refused = program.eval();
    }

    #[test]
    #[should_panic(expected = "wrong discrete snapshot length")]
    fn a_buffer_of_the_wrong_length_is_refused() {
        let buffer = DiscreteParam::new([4, 4]);
        let kernel = buffer.nearest().at([Kernel::x(), Kernel::y()]);
        let program = crate::Lattice::new([4, 4]).compile(&kernel);
        let _refused = program.with_inputs(&[buffer.snapshot(Arc::new(vec![0.0f32; 15]))]);
    }

    #[test]
    #[should_panic(expected = "missing discrete argument or wrong domain")]
    fn duplicate_inputs_cannot_replace_another_parameter() {
        let [a, b] = [(); 2].map(|_| DiscreteParam::new([1, 1]));
        let field = a.nearest().add(&b.nearest());
        let mut program = crate::Lattice::new([1, 1]).compile(&field);
        let input = a.snapshot(Arc::new(vec![1.]));
        program.set_inputs(&[input.clone(), input]);
    }

    #[test]
    #[should_panic(expected = "missing discrete arguments")]
    fn empty_update_cannot_replay_previous_values() {
        let a = DiscreteParam::new([1, 1]);
        let mut program = crate::Lattice::new([1, 1]).compile(&a.nearest());
        program.set_inputs(&[a.snapshot(Arc::new(vec![1.]))]);
        program.set_inputs(&[]);
    }

    /// Nothing bounds a program's argument count, so a block past the 65,535
    /// slots `UniformId` used to stop at lays out, and fills, like any
    /// other. Laid out from its link directly — declared, never compiled at
    /// a lattice — so the pin is the width and the lookup, not the emitter.
    ///
    /// Every slot is set and read back, which is also what pins `set` being
    /// a lookup: a search over the link per `set` made a fill of `n`
    /// arguments `O(n²)`, and at this size that is billions of compares —
    /// the measured fill of a 2,000-argument block went from 651 µs to
    /// 32 µs (release, median of 31) when the index replaced it.
    #[test]
    fn a_block_past_the_old_u16_width_lays_out_and_fills() {
        const ARGUMENTS: usize = u16::MAX as usize + 1_000;
        let handles: Vec<Uniform> = (0..ARGUMENTS).map(|i| Uniform::new(i as f32)).collect();
        let decls: Vec<UniformDecl> = handles.iter().map(|u| u.decl()).collect();
        let link = Arc::new(Link::new(decls.clone(), &decls));
        let defaults = Bindings::new(&link.decls);
        let mut block = UniformBlock {
            values: defaults,
            link,
        };
        assert_eq!(block.values().expect("all set").len(), ARGUMENTS);
        assert_eq!(
            block.get(handles[ARGUMENTS - 1]),
            Ok(Some((ARGUMENTS - 1) as f32)),
            "the last argument sits at its own offset, at its default"
        );

        for (i, u) in handles.iter().enumerate() {
            block
                .set(*u, -(i as f32))
                .expect("every handle is an argument");
        }
        for (i, u) in handles.iter().enumerate() {
            assert_eq!(block.get(*u), Ok(Some(-(i as f32))), "argument {i}");
        }
        let stranger = Uniform::new(0.0);
        assert!(
            matches!(
                block.set(stranger, 1.0),
                Err(WrongArguments::Unknown(UnknownUniform(id))) if id == stranger.identity()
            ),
            "a handle that is not an argument is refused, not found by luck"
        );
    }

    /// A kernel whose arena declares `a, b, c` in that order and reads `c`
    /// and `a`: a program whose block holds only what it reads, in the
    /// order the link walked them.
    fn declared_three_read_two() -> Kernel {
        use crate::ir::OpKind;
        use crate::ir::arena::{ExprArena, UniformIdentity};
        let mut arena = ExprArena::new();
        let [a, _b, c] = [1.0, 2.0, 3.0].map(|default| {
            arena.declare_uniform(UniformDecl {
                id: UniformIdentity::mint(),
                default: Some(default),
            })
        });
        let (a, c) = (arena.push_uniform(a), arena.push_uniform(c));
        let ten = arena.push_const(10.0);
        let tens = arena.push_binary(OpKind::Mul, c, ten);
        let root = arena.push_binary(OpKind::Add, tens, a);
        Kernel::from_parts(arena, root)
    }

    /// Values bound by declaration position land on the arguments they
    /// were declared as, whatever order the link reads them in, and an
    /// unread argument takes its value without shifting the rest.
    #[test]
    fn values_set_by_declaration_position_bind_the_declared_arguments() {
        let kernel = declared_three_read_two();
        let program = crate::Lattice::new([1, 1]).compile(&kernel);
        assert_eq!(kernel.uniforms().len(), 3);
        assert_eq!(program.uniforms().len(), 2, "the code reads a and c");
        let bound = &program;
        assert_eq!(bound.eval(), 31.0, "defaults: 3·10 + 1");
        let mut block = program.block();
        block.set_declared([4.0, 99.0, 7.0]).expect("three values");
        assert_eq!(
            bound.clone().with_uniforms(&block).eval(),
            74.0,
            "c = 7, a = 4, and b's 99 is read by nothing"
        );
        block
            .set_declared([0.5, 0.0, 2.0])
            .expect("the same block, again");
        assert_eq!(bound.with_uniforms(&block).eval(), 20.5);
    }

    /// Values that are not one per declared argument are refused, with both
    /// counts, and nothing is written: never truncated, never padded.
    #[test]
    fn the_wrong_number_of_values_is_refused_and_writes_nothing() {
        let program = crate::Lattice::new([1, 1]).compile(&declared_three_read_two());
        let mut block = program.block();
        for supplied in [0, 2, 4] {
            let values = vec![5.0; supplied];
            let refusal = block.set_declared(values.iter().copied());
            assert!(
                matches!(
                    refusal,
                    Err(WrongArguments::Arity(ArityMismatch { declared: 3, supplied: got }))
                        if got == supplied
                ),
                "{refusal:?}"
            );
            assert_eq!(
                block.values(),
                program.block().values(),
                "{supplied} values"
            );
        }
    }

    /// An iterator that does not know its length is counted as it is
    /// walked: short or long, it is refused with the count it yielded.
    #[test]
    fn an_iterator_of_unknown_length_is_counted_as_it_is_walked() {
        let program = crate::Lattice::new([1, 1]).compile(&declared_three_read_two());
        let mut block = program.block();
        for supplied in [2, 5] {
            let unknown = (0..supplied).filter(|_| true).map(|i| i as f32);
            assert_eq!(unknown.size_hint(), (0, Some(supplied)), "not known");
            let refusal = block.set_declared(unknown);
            assert!(
                matches!(
                    refusal,
                    Err(WrongArguments::Arity(ArityMismatch { declared: 3, supplied: got }))
                        if got == supplied
                ),
                "{refusal:?}"
            );
        }
        let unknown = (0..3).filter(|_| true).map(|i| i as f32);
        block.set_declared(unknown).expect("three values");
        assert_eq!(
            program.with_uniforms(&block).eval(),
            20.0,
            "a = 0, b = 1 unread, c = 2"
        );
    }

    /// The public path at a glyph's scale (a glyph of 189 pieces carries
    /// 1,894 arguments): a program of two thousand, compiled, its block
    /// filled through the handles, and the code reading what the block
    /// holds — so the offsets the index answers are the ones the code was
    /// compiled against.
    #[test]
    fn a_program_of_thousands_of_arguments_fills_its_block_through_the_handles() {
        const ARGUMENTS: usize = 2_000;
        let handles: Vec<Uniform> = (0..ARGUMENTS).map(|_| Uniform::new(0.0)).collect();
        // A balanced sum, so the kernel reads every argument.
        let mut terms: Vec<Kernel> = handles.iter().map(|u| u.kernel()).collect();
        while terms.len() > 1 {
            terms = terms
                .chunks(2)
                .map(|pair| match pair {
                    [a, b] => a.add(b),
                    [a] => a.clone(),
                    _ => unreachable!("chunks of two"),
                })
                .collect();
        }
        let program = crate::Lattice::new([1, 1]).compile(&terms[0]);
        assert_eq!(program.uniforms().len(), ARGUMENTS);

        let mut block = program.block();
        for u in &handles {
            block.set(*u, 1.0).expect("declared");
        }
        let bound = &program;
        assert_eq!(
            bound.clone().with_uniforms(&block).eval(),
            ARGUMENTS as f32,
            "every argument read at the value its handle set"
        );
        // One argument moved through its handle moves the sum by exactly
        // that argument: the handle's offset is that argument's, not a
        // neighbour's.
        block.set(handles[ARGUMENTS - 1], 3.0).expect("declared");
        assert_eq!(bound.with_uniforms(&block).eval(), ARGUMENTS as f32 + 2.0);
    }

    #[test]
    fn dense_linearized_collapse_matches_pitched_2d_and_preserves_dwrt_and_padding() {
        let shift = Uniform::new(0.25);
        // `DX(x^2 * y) + DY(x * y^2) + shift = 2*x*y + 2*x*y + shift = 4*x*y + shift`.
        // If contramap ran before `lower_dwrt`, `DX`/`DY` would differentiate through
        // `floor(i / W)` and fail or produce wrong values.
        let x = Kernel::x();
        let y = Kernel::y();
        let dwrt_kernel = x
            .mul(&x)
            .mul(&y)
            .dx()
            .add(&x.mul(&y).mul(&y).dy())
            .add(&shift.kernel());

        let cases = [
            ("coord", coordinate_kernel(), false),
            ("dwrt", dwrt_kernel, true),
        ];

        for (name, kernel, has_uniform) in cases {
            for (width, rows) in [
                (1usize, 17usize),
                (2, 13),
                (3, 100),
                (5, 9),
                (7, 11),
                (37, 11),
            ] {
                let program = crate::Lattice::new([width as u32, rows as u32]).compile(&kernel);
                let bound = if has_uniform {
                    let mut block = program.block();
                    block.set(shift, 0.5).unwrap();
                    program.with_uniforms(&block)
                } else {
                    program.clone()
                };

                // 1. Dense exact collapse (caller-supplied buffer).
                let mut dense = vec![-1.0f32; width * rows];
                bound.collapse_rows(PlaneRegion::new(width, rows), &mut dense);

                // 2. Owned padded `Lattice::collapse` (zero-tail backing allocation).
                let baked = crate::Lattice::frame(width, rows).collapse(&bound);
                assert_eq!(
                    baked.buffer().len(),
                    width * rows,
                    "{name} {width}x{rows}: logical length preserved"
                );

                for r in 0..rows {
                    for c in 0..width {
                        let want = if has_uniform {
                            4.0 * c as f32 * r as f32 + 0.5
                        } else {
                            expected(c, r)
                        };
                        let idx = r * width + c;
                        assert_eq!(
                            dense[idx], want,
                            "{name} {width}x{rows} ({c},{r}): dense != oracle"
                        );
                        assert_eq!(
                            baked.buffer()[idx],
                            want,
                            "{name} {width}x{rows} ({c},{r}): padded bake != oracle"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn padded_1d_bake_preserves_logical_length_and_matches_exact_samples() {
        let kernel = Kernel::x()
            .mul(&Kernel::constant(3.0))
            .add(&Kernel::constant(1.0));
        for width in [1usize, 3, 5, 7, 17, 37] {
            let baked = crate::Lattice::index(width).bake(&kernel);
            assert_eq!(baked.buffer().len(), width);
            for (x, &v) in baked.buffer().iter().enumerate() {
                assert_eq!(v, x as f32 * 3.0 + 1.0, "width={width} x={x}");
            }
        }
    }
}
