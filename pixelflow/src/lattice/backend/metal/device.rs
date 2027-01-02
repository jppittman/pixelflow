//! Opt-in, synchronous Metal tabulation of scalar kernels on macOS.
//! The grid covers either single samples or complete vertical runs within tiles.
use crate::codegen::internal::Selections;
use crate::codegen::internal::{
    Destination, Input, Linked, Metal, Sampling, Sort, metal_search_model,
};
pub use crate::codegen::internal::{cost_model, cost_vector};
use crate::ir::Traversal as _;
use crate::ir::{Kernel, arena::BufferDecl, bounds};
use std::{
    ffi::{CStr, CString, c_char, c_void},
    ptr::NonNull,
};

type Error = Box<dyn std::error::Error>;
unsafe extern "C" {
    fn pf_compile(
        definition: usize,
        source: *const c_char,
        library: *const u8,
        library_len: usize,
        archive: *const u8,
        archive_len: usize,
        message: *mut c_char,
        capacity: usize,
    ) -> *mut c_void;
    fn pf_add_table(handle: *mut c_void, data: *const f32, bytes: usize) -> bool;
    fn pf_add_parameter(handle: *mut c_void) -> bool;
    fn pf_bind_plane(handle: *mut c_void, slot: usize, storage: *mut c_void) -> *const f32;
    fn pf_shared_plane(bytes: usize, samples: *mut *mut f32) -> *mut c_void;
    fn pf_take_plane(handle: *mut c_void) -> *mut c_void;
    fn pf_release(handle: *mut c_void);
    fn pf_texture(surface: *mut c_void, message: *mut c_char, capacity: usize) -> *mut c_void;
    fn pf_dispatch(
        handle: *mut c_void,
        width: u32,
        height: u32,
        tile_w: u32,
        tile_h: u32,
        lanes: u32,
        args: *const f32,
        bytes: usize,
        target: *mut c_void,
        output: *mut *const c_void,
        seconds: *mut f64,
        message: *mut c_char,
        capacity: usize,
    ) -> bool;
}

use crate::search::egraph::decision::SearchModel;

struct Pipeline(
    NonNull<c_void>,
    ([u32; 2], u32),
    #[cfg(feature = "schedule-experiment")] CString,
);
// SAFETY: Metal resources are thread-portable and dispatch is exclusive and synchronous.
unsafe impl Send for Pipeline {}
impl Drop for Pipeline {
    fn drop(&mut self) {
        // SAFETY: pf_compile transfers one retained reference to this owner.
        unsafe { pf_release(self.0.as_ptr()) }
    }
}

const DIAGNOSTIC_BYTES: usize = 4096;
fn diagnostic(message: &[u8]) -> Error {
    CStr::from_bytes_until_nul(message)
        .expect("Metal diagnostic terminator")
        .to_string_lossy()
        .into_owned()
        .into()
}

/// Hardware command duration, excluding queue wait.
pub struct Timings {
    /// Elapsed time between Metal command buffer GPU timestamps.
    pub execution: std::time::Duration,
}

/// A retained Metal view of a platform-owned BGRA IOSurface.
#[derive(Debug)]
pub struct Surface(NonNull<c_void>);

// SAFETY: the retained Metal texture may move between threads. Writes require
// exclusive access to the view and its underlying surface.
unsafe impl Send for Surface {}

impl Surface {
    /// # Safety
    /// Supply a live IOSurface. Keep its storage exclusively available to
    /// Metal during each render, without CPU locks or compositor readers.
    pub unsafe fn new(raw: NonNull<c_void>) -> Result<Self, Error> {
        let mut message = [0u8; DIAGNOSTIC_BYTES];
        // SAFETY: the caller supplies a live IOSurface, retained by the texture.
        let texture =
            unsafe { pf_texture(raw.as_ptr(), message.as_mut_ptr().cast(), message.len()) };
        NonNull::new(texture)
            .map(Self)
            .ok_or_else(|| diagnostic(&message))
    }
}

impl Drop for Surface {
    fn drop(&mut self) {
        // SAFETY: pf_texture returned one retained texture.
        unsafe { pf_release(self.0.as_ptr()) }
    }
}

/// A single retained buffer, independent of its producing pipeline.
struct Storage {
    handle: NonNull<c_void>,
    samples: NonNull<[f32]>,
    extent: [u32; 2],
}
// SAFETY: Metal buffers can be retained and released across threads. Storage
// is published only after the sole writer (CPU initializer or GPU) finishes.
// All subsequent bindings are read-only and retain the buffer.
unsafe impl Send for Storage {}
// SAFETY: shared references only expose immutable samples.
unsafe impl Sync for Storage {}

impl Drop for Storage {
    fn drop(&mut self) {
        // SAFETY: the allocator or pf_take_plane transferred one strong reference.
        unsafe { pf_release(self.handle.as_ptr()) }
    }
}

/// Immutable shared storage for a completed scalar tabulation.
#[derive(Default)]
pub struct Plane {
    storage: Option<Storage>,
}

impl Plane {
    /// Fill a new shared Metal allocation on the CPU. The writer cannot escape
    /// the initializer. Empty domains require no device or allocation.
    ///
    /// # Errors
    /// Fails if the extent exceeds Metal indexing or the default device
    /// cannot supply unified storage.
    pub fn from_cpu(extent: [u32; 2], fill: impl FnOnce(&mut [f32])) -> Result<Self, Error> {
        let [w, h] = extent;
        let len = w
            .checked_mul(h)
            .ok_or("Metal plane exceeds 32-bit indexing")? as usize;
        if len == 0 {
            fill(&mut []);
            return Ok(Self::default());
        }
        let bytes = std::alloc::Layout::array::<f32>(len)?.size();
        let mut ptr = std::ptr::null_mut();
        // SAFETY: the out pointer is writable. A successful call transfers
        // one retained, zero-initialized shared buffer of exactly this size.
        let handle = NonNull::new(unsafe { pf_shared_plane(bytes, &mut ptr) })
            .ok_or("unified Metal storage unavailable")?;
        let mut storage = Storage {
            handle,
            samples: NonNull::slice_from_raw_parts(NonNull::new(ptr).expect("Metal contents"), len),
            extent,
        };
        // SAFETY: no other reference exists until fill returns. Storage also
        // releases the buffer if the initializer unwinds.
        fill(unsafe { storage.samples.as_mut() });
        Ok(Self {
            storage: Some(storage),
        })
    }

    /// Fill the same storage with raw 32-bit words, preserving every bit pattern.
    pub fn from_words(extent: [u32; 2], fill: impl FnOnce(&mut [u32])) -> Result<Self, Error> {
        Self::from_cpu(extent, |samples| {
            // SAFETY: on Metal hosts f32 and u32 have identical layout, all
            // bit patterns are valid, and the initializer has exclusive access.
            fill(unsafe {
                std::slice::from_raw_parts_mut(samples.as_mut_ptr().cast(), samples.len())
            });
        })
    }

    /// Dimensions of a nonempty snapshot.
    #[must_use]
    pub fn extent(&self) -> Option<[u32; 2]> {
        self.storage.as_ref().map(|s| s.extent)
    }

    /// Borrow the completed output without copying samples to host storage.
    #[must_use]
    pub fn buffer(&self) -> &[f32] {
        let Some(storage) = &self.storage else {
            return &[];
        };
        // SAFETY: storage owns the detached, fully initialized Metal buffer.
        // Subsequent programs can only bind it as a read-only input.
        unsafe { storage.samples.as_ref() }
    }
}

/// A reusable program with GPU-resident input slots. Every
/// dispatch must provide all open slots. Captured tables remain fixed.
pub struct Staged<T = f32> {
    program: Program<T>,
    slots: Vec<(usize, BufferDecl)>,
}
impl Staged {
    /// Prepare exactly the unbound tables as plane parameters.
    pub fn compile(kernel: &Kernel, shape: bounds::Axes) -> Result<Self, Error> {
        Self::link(kernel, shape, Metal::indices())
    }

    /// Bind immutable planes and detach the completed output for reuse.
    pub fn collapse(&mut self, inputs: &[(BufferDecl, &Plane)]) -> Result<Plane, Error> {
        self.bind(inputs)?;
        self.program.take_plane()
    }
}

impl Staged<u32> {
    /// Compile a packed GF(2) product with open, word-addressed operands.
    /// Bind each distinct declaration once, including for a matrix square.
    pub fn packed(product: crate::ir::contraction::PackedRows) -> Result<Self, Error> {
        Self::link(&product.kernel(), product.shape(), Metal::words())
    }

    /// Borrow the completed shared output until the next dispatch.
    pub fn collapse(&mut self, inputs: &[(BufferDecl, &Plane)]) -> Result<&[u32], Error> {
        self.bind(inputs)?;
        self.program.collapse()
    }
}

impl<T> Staged<T> {
    fn link(kernel: &Kernel, shape: bounds::Axes, target: Metal) -> Result<Self, Error> {
        let mut slots = vec![];
        let program = Program::link(
            &mut Selections::new(kernel),
            shape,
            target,
            Some(&mut slots),
            Prices::run_only(metal_search_model()),
        )?;
        Ok(Self { program, slots })
    }

    fn bind(&mut self, inputs: &[(BufferDecl, &Plane)]) -> Result<(), Error> {
        if inputs.len() != self.slots.len() {
            return Err("expected one Metal plane per open parameter".into());
        }
        for &(slot, decl) in &self.slots {
            let (_, plane) = inputs
                .iter()
                .find(|(d, _)| *d == decl)
                .ok_or_else(|| format!("missing Metal plane {:?}", decl.id))?;
            self.program.bind_plane(slot, decl, plane)?;
        }
        Ok(())
    }
}

pub(crate) type Program<T = f32> = crate::Manifold<crate::Metal, T>;

mod resident {
    use super::*;
    pub struct State<T> {
        pub(super) surface: Option<Box<Program<Surface>>>,
        pub(super) slots: Vec<(usize, BufferDecl)>,
        pub(super) bound: Vec<crate::DiscreteArgument>,
        pub(super) pipeline: Pipeline,
        pub(super) output: std::marker::PhantomData<T>,
    }

    impl crate::lattice::backend::Storage for crate::Metal {
        type State<T> = State<T>;

        fn prepare_word(&self, kernel: &Kernel, extent: [u32; 2]) -> Result<Program<u32>, Error> {
            let shape = bounds::fixed(extent);
            let mut selections = Selections::new(kernel);
            let mut program = Program::build(&mut selections, shape, Metal::words())?;
            program.state.surface = Some(Box::new(Program::build(
                &mut selections,
                shape,
                Metal { destination: Destination::Texture, ..Metal::words() },
            )?));
            Ok(program)
        }

        fn bake_words(&self, kernel: &Kernel, extent: [u32; 2]) -> Result<Self::Words, Error> {
            // A completed plane never needs a presentation pipeline.
            Self::words(Program::words(kernel, bounds::fixed(extent))?)
        }

        type Words = crate::lattice::Evaluated;

        fn words(mut field: Program<u32>) -> Result<Self::Words, Error> {
            let extent = field.extent;
            let plane = field.take_plane()?;
            Ok(crate::lattice::Evaluated::new(plane, extent))
        }

        fn rebound<T>(_: &mut State<T>) {}
    }
}

impl Program {
    /// Demand one complete plane, keeping its shared storage immutable.
    pub fn into_plane(mut self) -> Result<Plane, Error> {
        self.take_plane()
    }

    /// Compile a real-valued kernel. Unsupported operations and inputs are errors.
    pub(crate) fn indices(kernel: &Kernel, shape: bounds::Axes) -> Result<Self, Error> {
        Self::build(&mut Selections::new(kernel), shape, Metal::indices())
    }
}

impl<T> Program<T> {
    /// Bind a complete snapshot to both resident destinations. A new host
    /// allocation is placed once and retained by both Metal pipelines.
    pub fn set_inputs(&mut self, inputs: &[crate::DiscreteArgument]) -> Result<(), Error> {
        let ordered =
            crate::DiscreteArgument::ordered(self.state.slots.iter().map(|s| s.1), inputs)?;
        for (i, input) in ordered.into_iter().enumerate() {
            if self
                .state
                .bound
                .get(i)
                .is_some_and(|old| old.shares_storage(input))
            {
                continue;
            }
            let (slot, decl) = self.state.slots[i];
            let (_, samples) = input.binding();
            let plane = Plane::from_cpu([decl.width, decl.height], |out| {
                out.copy_from_slice(samples)
            })?;
            self.bind_plane(slot, decl, &plane)?;
            if let Some(surface) = &mut self.state.surface {
                let (surface_slot, expected) = surface.state.slots[i];
                assert_eq!(decl, expected, "surface input order changed");
                surface.bind_plane(surface_slot, decl, &plane)?;
            }
            if i == self.state.bound.len() {
                self.state.bound.push(input.clone());
            } else {
                self.state.bound[i] = input.clone();
            }
        }
        Ok(())
    }

    /// Reschedule the resident pipelines without recompiling either entry.
    pub fn set_extent(&mut self, extent: [u32; 2]) -> Result<(), Error> {
        if extent.contains(&0) || extent[0].checked_mul(extent[1]).is_none() {
            return Err("invalid Metal dispatch extent".into());
        }
        self.extent = extent;
        if let Some(surface) = &mut self.state.surface {
            surface.extent = extent;
        }
        Ok(())
    }
}

impl Program<u32> {
    /// Dispatch directly into the platform window using this frame's bindings.
    pub fn render(&mut self, target: &mut Surface) -> Result<(), Error> {
        let surface = self
            .state
            .surface
            .as_mut()
            .ok_or("word kernel has no presentation entry")?;
        surface.uniforms.clone_from(&self.uniforms);
        surface.render(target)?;
        Ok(())
    }

    /// Compile a packed GF(2) product with one indexed invocation per output word.
    pub(crate) fn packed(
        product: crate::ir::contraction::PackedRows,
        inputs: [&[u32]; 2],
    ) -> Result<Self, Error> {
        let kernel = crate::codegen::packed::bound_kernel(product, inputs)?;
        Self::words(&kernel, product.shape())
    }

    pub(crate) fn words(kernel: &Kernel, shape: bounds::Axes) -> Result<Self, Error> {
        Self::build(&mut Selections::new(kernel), shape, Metal::words())
    }

    #[cfg(feature = "schedule-experiment")]
    fn priced_pixels(
        kernel: &Kernel,
        shape: bounds::Axes,
        prices: Prices<'_>,
    ) -> Result<Self, Error> {
        Self::link(
            &mut Selections::new(&crate::lattice::backend::sample_centers(kernel)),
            shape,
            Metal::words(),
            None,
            prices,
        )
    }
}

struct Prices<'m> {
    frame: &'m SearchModel,
}

impl<'m> Prices<'m> {
    fn run_only(_runs: &'m SearchModel) -> Self {
        Self {
            frame: metal_search_model(),
        }
    }
}

impl Program<Surface> {
    /// Write the entire surface and wait for completion before returning it.
    pub fn render(&mut self, target: &mut Surface) -> Result<Timings, Error> {
        let mut seconds = 0.;
        self.dispatch(target.0.as_ptr(), Some(&mut seconds))?;
        Ok(Timings {
            execution: std::time::Duration::from_secs_f64(seconds),
        })
    }
}

impl<T> Program<T> {
    fn bind_plane(&mut self, slot: usize, decl: BufferDecl, plane: &Plane) -> Result<(), Error> {
        let storage = plane.storage.as_ref().ok_or("empty Metal input")?;
        if storage.extent != [decl.width, decl.height] {
            return Err(format!("wrong Metal plane extent for {:?}", decl.id).into());
        }
        // SAFETY: both handles are live, the index belongs to this
        // program, and the array retains the immutable buffer on success.
        let bound = unsafe {
            pf_bind_plane(
                self.state.pipeline.0.as_ptr(),
                slot,
                storage.handle.as_ptr(),
            )
        };
        if bound != plane.buffer().as_ptr() {
            return Err(format!("failed to bind Metal plane {:?}", decl.id).into());
        }
        Ok(())
    }
    fn build(selections: &mut Selections<'_>, shape: bounds::Axes, metal: Metal) -> Result<Self, Error> {
        Self::link(
            selections,
            shape,
            metal,
            None,
            Prices::run_only(metal_search_model()),
        )
    }

    fn link<'a>(
        selections: &mut Selections<'a>,
        shape: bounds::Axes,
        metal: Metal,
        slots: Option<&mut Vec<(usize, BufferDecl)>>,
        prices: Prices<'a>,
    ) -> Result<Self, Error> {
        let kernel = selections.kernel;
        let extent = shape.extent();
        let [w, h] = extent;
        if w == 0 || h == 0 || w.checked_mul(h).is_none() {
            return Err("invalid Metal grid for 32-bit output indices".into());
        }
        let mut parameters = Vec::new();
        let linked = Linked::new(kernel, &metal, Some(&mut parameters))?;
        if let Some(out) = slots {
            out.extend_from_slice(&parameters);
        }
        use crate::codegen::linker::{DeviceTarget, LinkRegistry};
        let target = match (&metal.sampling, &metal.sort, &metal.destination) {
            (Sampling::Indices, Sort::Real, Destination::Plane) => Some(DeviceTarget::Samples),
            (Sampling::Indices, Sort::Word, Destination::Plane) => Some(DeviceTarget::Words),
            (Sampling::Indices, Sort::Word, Destination::Texture) => Some(DeviceTarget::Surface),
            _ => None,
        };
        let image = target.and_then(|t| LinkRegistry::global().device(kernel, t));
        let pipeline = if let Some((id, (library, archive, tile, lanes))) = image {
            Pipeline::load(id, None, library, archive, (tile, lanes))?
        } else {
            let (source, grid) =
                selections.emit(&linked, crate::codegen::internal::TILE, prices.frame)?;
            Pipeline::install(0, (source, grid.dispatch_geometry()))?
        };
        for (slot, binding) in linked.inputs.iter().enumerate() {
            match binding {
                Input::Plane(decl) => {
                    // SAFETY: the new placeholder belongs to this live program.
                    if !unsafe { pf_add_parameter(pipeline.0.as_ptr()) } {
                        return Err(
                            format!("failed to reserve Metal parameter {:?}", decl.id).into()
                        );
                    }
                }
                Input::Capture(data) => {
                    // SAFETY: the device copies this live slice before returning.
                    if !unsafe {
                        pf_add_table(
                            pipeline.0.as_ptr(),
                            data.as_ptr(),
                            std::mem::size_of_val(&**data),
                        )
                    } {
                        return Err(format!(
                            "Metal allocation failed for input {slot} ({} words)",
                            data.len()
                        )
                        .into());
                    }
                }
            }
        }
        Ok(Self {
            state: resident::State {
                surface: None,
                slots: parameters,
                bound: Vec::new(),
                output: std::marker::PhantomData,
                pipeline,
            },
            extent: shape.extent(),
            uniforms: crate::UniformBlock::for_kernel(kernel),
        })
    }

    fn dispatch(
        &mut self,
        target: *mut c_void,
        timings: Option<&mut f64>,
    ) -> Result<*const c_void, Error> {
        let [w, h] = self.extent;
        let mut out = std::ptr::null();
        let mut message = [0u8; DIAGNOSTIC_BYTES];
        // Metal requires a nonempty resource even for an unused argument block.
        let args = match self.uniforms.values()? {
            [] => &[0.],
            args => args,
        };
        let ([tile_w, tile_h], lanes) = self.state.pipeline.1;
        // SAFETY: the synchronous call borrows the pipeline and both slices
        // until completion. The checked grid product sizes the output exactly.
        let ok = unsafe {
            pf_dispatch(
                self.state.pipeline.0.as_ptr(),
                w,
                h,
                tile_w,
                tile_h,
                lanes,
                args.as_ptr(),
                std::mem::size_of_val(args),
                target,
                &mut out,
                timings.map_or(std::ptr::null_mut(), std::ptr::from_mut),
                message.as_mut_ptr().cast(),
                message.len(),
            )
        };
        if !ok {
            return Err(diagnostic(&message));
        }
        Ok(out)
    }
}

impl<T: Copy> Program<T> {
    fn take_plane(&mut self) -> Result<Plane, Error> {
        let output = self.collapse()?;
        // The device stores both scalar sorts in aligned 32-bit lanes.
        // Retain those bytes exactly, including all NaN payloads.
        let samples =
            NonNull::slice_from_raw_parts(NonNull::from(output).cast::<f32>(), output.len());
        // SAFETY: dispatch completed synchronously and initialized the
        // full buffer. Detachment prevents writes after this transfer.
        let handle = NonNull::new(unsafe { pf_take_plane(self.state.pipeline.0.as_ptr()) })
            .ok_or("completed Metal program has no output")?;
        Ok(Plane {
            storage: Some(Storage {
                handle,
                samples,
                extent: self.extent,
            }),
        })
    }

    /// Borrow the shared row-major output until the next mutation of this program.
    /// Use slice::to_vec only when an independent snapshot is needed.
    pub fn collapse(&mut self) -> Result<&[T], Error> {
        self.plane(None)
    }

    /// Synchronous collapse with GPU timestamps.
    pub fn profile(&mut self) -> Result<(&[T], Timings), Error> {
        let mut seconds = 0.;
        let plane = self.plane(Some(&mut seconds))?;
        Ok((
            plane,
            Timings {
                execution: std::time::Duration::from_secs_f64(seconds),
            },
        ))
    }

    fn plane(&mut self, seconds: Option<&mut f64>) -> Result<&[T], Error> {
        let [w, h] = self.extent;
        let ptr = self.dispatch(std::ptr::null_mut(), seconds)?;
        assert!(!ptr.is_null(), "missing shared Metal plane");
        // SAFETY: only f32 and u32 programs have Copy outputs and constructors.
        // The pipeline retains the aligned buffer. Every element was written
        // before completion and the mutable borrow prevents reuse or release.
        Ok(unsafe { std::slice::from_raw_parts(ptr.cast(), (w * h) as usize) })
    }
}

impl Pipeline {
    fn install(definition: usize, (code, grid): (String, ([u32; 2], u32))) -> Result<Self, Error> {
        Self::load(definition, Some(CString::new(code)?), &[], &[], grid)
    }

    fn load(
        definition: usize,
        source: Option<CString>,
        library: &'static [u8],
        archive: &'static [u8],
        grid: ([u32; 2], u32),
    ) -> Result<Self, Error> {
        let mut message = [0u8; DIAGNOSTIC_BYTES];
        // SAFETY: the optional source is terminated, both images are static, and the diagnostic buffer is writable.
        let raw = unsafe {
            pf_compile(
                definition,
                source.as_ref().map_or(std::ptr::null(), |s| s.as_ptr()),
                library.as_ptr(),
                library.len(),
                archive.as_ptr(),
                archive.len(),
                message.as_mut_ptr().cast(),
                message.len(),
            )
        };
        NonNull::new(raw)
            .map(|raw| Pipeline(raw, grid))
            .ok_or_else(|| diagnostic(&message))
    }
}

/// Compare two run heights on a fixed kernel with GPU timestamps.
/// Four initial dispatches per arm are excluded from the measurements.
#[cfg(feature = "schedule-experiment")]
pub fn profile_runs(
    trial: crate::lattice::backend::metal_bench::Trial<'_>,
    models: [&SearchModel; 2],
) -> Result<crate::lattice::backend::metal_bench::RunPair, Error> {
    let batch = measure(trial, models.map(Prices::run_only), |ids| ids[1] == 0)?;
    Ok(crate::lattice::backend::metal_bench::RunPair {
        samples: batch.samples,
        identical: batch.ids[1] == 0,
        changed_outputs: batch.changed[1],
    })
}

/// Trial models govern extraction, traversal and run height simultaneously.
/// Full frames remain legal. The caller decides cancellation from identities.
#[cfg(feature = "schedule-experiment")]
pub fn profile_schedules<const N: usize>(
    trial: crate::lattice::backend::metal_bench::Trial<'_>,
    models: [&SearchModel; N],
    cancel: impl FnOnce([usize; N]) -> bool,
) -> Result<crate::lattice::backend::metal_bench::ScheduleBatch<N>, Error> {
    measure(trial, models.map(|m| Prices { frame: m }), cancel)
}

#[cfg(feature = "schedule-experiment")]
fn measure<const N: usize>(
    crate::lattice::backend::metal_bench::Trial {
        kernel,
        shape,
        seed,
        rounds,
    }: crate::lattice::backend::metal_bench::Trial<'_>,
    prices: [Prices<'_>; N],
    cancel: impl FnOnce([usize; N]) -> bool,
) -> Result<crate::lattice::backend::metal_bench::ScheduleBatch<N>, Error> {
    if !matches!(N, 2 | 4) || rounds == 0 {
        return Err("Metal timing needs two or four arms and at least one round".into());
    }
    let n = shape
        .extent()
        .into_iter()
        .map(|v| v as usize)
        .product::<usize>();
    let mut programs = prices
        .into_iter()
        .map(|p| Program::priced_pixels(kernel, shape, p))
        .collect::<Result<Vec<_>, _>>()?;
    let ids = std::array::from_fn(|i| {
        let a = &programs[i].state.pipeline;
        (0..=i)
            .find(|&j| {
                let b = &programs[j].state.pipeline;
                a.1 == b.1
            })
            .expect("non-reflexive Metal identity")
    });
    let outputs = programs
        .iter_mut()
        .map(|p| p.collapse().map(<[u32]>::to_vec))
        .collect::<Result<Vec<_>, _>>()?;
    let changed = std::array::from_fn(|i| {
        assert_eq!(outputs[i].len(), n, "truncated Metal plane");
        assert!(
            outputs[i] == outputs[ids[i]],
            "identical Metal programs disagree"
        );
        outputs[i]
            .iter()
            .zip(&outputs[0])
            .filter(|(a, b)| a != b)
            .count()
    });
    let mut samples: [Vec<f64>; N] = std::array::from_fn(|_| Vec::new());
    if !cancel(ids) {
        // Four warm launches including the initial output check. Keep
        // the existing pair order and reverse the four-arm cycle on odd rounds.
        const WARM: usize = 3;
        let total = rounds.checked_add(WARM).expect("too many Metal rounds");
        for j in 0..total {
            for pos in 0..N {
                let stride = if j % 2 == 0 { 1 } else { N - 1 };
                let arm = (seed as usize % N + j % N + pos * stride) % N;
                let (out, t) = programs[arm].profile()?;
                assert!(!t.execution.is_zero(), "missing GPU timestamps");
                if j >= WARM {
                    samples[arm].push(t.execution.as_secs_f64() * 1e9 / n as f64);
                }
                if j == total - 1 {
                    assert!(
                        out == outputs[arm],
                        "Metal arm {arm} output changed on repeat"
                    );
                }
            }
        }
    }
    Ok(crate::lattice::backend::metal_bench::ScheduleBatch {
        ids,
        changed,
        samples,
    })
}

/// Verify the chosen dispatch against the frame and time both on a fixed input.
/// Reports GPU timestamps and synchronous wall times in alternating order.
#[cfg(feature = "schedule-experiment")]
pub fn compare_pixels(name: &str, kernel: &Kernel, shape: bounds::Axes) -> Result<(), Error> {
    use std::time::Instant;
    let centered = crate::lattice::backend::sample_centers(kernel);
    let mut baseline = Program::words(&centered, shape)?;
    let mut selected =
        Program::priced_pixels(kernel, shape, Prices::run_only(metal_search_model()))?;
    let expected = baseline.collapse()?;
    let actual = selected.collapse()?;
    if let Some(i) = expected.iter().zip(actual).position(|(a, b)| a != b) {
        return Err(format!(
            "{name} pixel {i}: frame {} selected {}",
            expected[i], actual[i]
        )
        .into());
    }
    let mut samples = [[Vec::new(), Vec::new()], [Vec::new(), Vec::new()]];
    let mut programs = [baseline, selected];
    for round in 0..44 {
        for index in [round % 2, 1 - round % 2] {
            let start = Instant::now();
            let (_, timing) = programs[index].profile()?;
            let wall = start.elapsed();
            if round >= 4 {
                samples[index][0].push(timing.execution);
                samples[index][1].push(wall);
            }
        }
    }
    let medians = samples.map(|pair| {
        pair.map(|mut v| {
            v.sort_unstable();
            v[v.len() / 2]
        })
    });
    eprintln!("Metal {name} frame/selected [GPU, wall] {medians:?}");
    Ok(())
}

#[test]
fn nested_definitions_rebind_and_warp() {
    let gain = crate::ir::Uniform::new(2.);
    let k = crate::link_fixture::nested(gain);
    let frame = crate::link_fixture::held(metal_search_model());
    let mut gpu = Program::<f32>::link(
        &mut Selections::new(&k),
        bounds::fixed([16, 2]),
        Metal::indices(),
        None,
        Prices { frame: &frame },
    )
    .unwrap();
    for value in [2., -5.] {
        gpu.set(gain, value).unwrap();
        for (i, &v) in gpu.collapse().unwrap().iter().enumerate() {
            assert_eq!(
                v,
                4032. * (i % 16) as f32 + 496. * (1 + i / 16) as f32 + 2016. + 160. * value
            );
        }
    }
}

#[test]
fn linked_pipeline_outlives_bindings() {
    unsafe extern "C" {
        fn pf_pipeline_identity(handle: *mut c_void) -> *const c_void;
    }
    let bind = || {
        let code = "#include <metal_stdlib>\nkernel void collapse(device float *dst [[buffer(0)]], uint i [[thread_position_in_grid]]) { dst[i] = 1.; }";
        Pipeline::install(usize::MAX, (code.to_owned(), ([1, 1], 1))).unwrap()
    };
    let first = bind();
    let second = bind();
    assert_ne!(first.0, second.0);
    // SAFETY: both owners retain their pipeline throughout this comparison.
    unsafe {
        let installed = pf_pipeline_identity(first.0.as_ptr());
        assert!(!installed.is_null());
        assert_eq!(installed, pf_pipeline_identity(second.0.as_ptr()));
    }
}
