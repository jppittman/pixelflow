//! Browser WebGPU compilation and execution parallel to `metal`.
use crate::{
    backend::Backend,
    wgsl::{ArgsStorage, TableBindings, WgslCaps, WgslOptions},
    wgsl_compute::{ComputeKind, ComputeSpec, RUN_ROWS, VerticalRuns, decode_device_caps},
};
use pixelflow_ir::{ExprArena, ExprId, Kernel, LatticeShape, arena::BufferDecl};
use std::{ffi::CStr, sync::Arc};

/// Fixed-shape platform cost vector for WebGPU (WGSL).
#[must_use]
pub fn cost_vector() -> &'static pixelflow_ir::PlatformCostVector {
    crate::wgsl::cost_vector()
}

/// Cost model for WebGPU (WGSL).
#[must_use]
pub fn cost_model() -> &'static pixelflow_search::egraph::CostModel {
    crate::wgsl_compute::cost_model()
}

type Error = Box<dyn std::error::Error>;

const KIND_SURFACE: u32 = 0;
const KIND_COMPUTE_REAL: u32 = 1;
const KIND_COMPUTE_WORD: u32 = 2;
const KIND_ARGS_STORAGE: u32 = 1 << 8;
const DIAGNOSTIC_BYTES: usize = 4096;
// A surface archive indexes either the immutable scene dictionary or the
// caller's frame arguments. The host layout puts the immutable prefix first.
const FRAME_SLOT: u32 = 1 << 31;

#[link(wasm_import_module = "webgpu")]
unsafe extern "C" {
    fn pf_wg_caps(out: *mut u32, words: usize, message: *mut u8, capacity: usize) -> u32;
    fn pf_wg_link_v2(
        kind: u32,
        source: *const u8,
        source_len: usize,
        tables: *const f32,
        table_words: usize,
        planes: usize,
        message: *mut u8,
        capacity: usize,
        frame_words: u32,
    ) -> u32;
    fn pf_wg_render_v2(
        handle: u32,
        width: u32,
        height: u32,
        args: *const f32,
        args_len: usize,
        readback: *mut u8,
        readback_len: usize,
        message: *mut u8,
        capacity: usize,
        updates: *const [u32; 3],
        update_count: usize,
    ) -> bool;
    fn pf_wg_submit(
        commands: *const u32,
        words: usize,
        out: *mut u8,
        out_bytes: usize,
        message: *mut u8,
        capacity: usize,
    ) -> bool;
    fn pf_wg_release(handle: u32);
}

fn diagnostic(message: &[u8]) -> Error {
    CStr::from_bytes_until_nul(message)
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|_| {
            let end = message
                .iter()
                .position(|&b| b == 0)
                .unwrap_or(message.len());
            String::from_utf8_lossy(&message[..end]).into_owned()
        })
        .into()
}

fn device_words() -> Result<Option<[u32; 2]>, Error> {
    let mut words = [0u32; 2];
    let mut message = [0u8; DIAGNOSTIC_BYTES];
    // SAFETY: both output buffers are writable for the supplied lengths throughout the call.
    let status = unsafe {
        pf_wg_caps(
            words.as_mut_ptr(),
            words.len(),
            message.as_mut_ptr(),
            message.len(),
        )
    };
    match status {
        0 => Ok(None),
        1 => Ok(Some(words)),
        _ => Err(diagnostic(&message)),
    }
}

pub(crate) fn device_caps() -> Result<WgslCaps, Error> {
    let Some([features, buffers]) = device_words()? else {
        // An explicitly requested GPU program reports a missing adapter at link time.
        return Ok(WgslCaps::default());
    };
    decode_device_caps(features, buffers)
}

/// WebGPU canvas presentation target owned by the browser platform driver.
#[derive(Debug, Default)]
pub struct Surface {
    readback: Option<Vec<u8>>,
}

impl Surface {
    /// Create a presentation-only canvas surface.
    #[must_use]
    pub fn new() -> Self {
        Self { readback: None }
    }

    /// Create a canvas surface that captures RGBA readback bytes for parity tests.
    #[must_use]
    pub fn with_readback(extent: [u32; 2]) -> Self {
        let len = usize::try_from(extent[0])
            .ok()
            .and_then(|w| w.checked_mul(usize::try_from(extent[1]).ok()?))
            .and_then(|px| px.checked_mul(4))
            .expect("WebGPU readback surface overflow");
        Self {
            readback: Some(vec![0; len]),
        }
    }

    /// Read back the most recently rendered RGBA pixels when readback is enabled.
    #[must_use]
    pub fn pixels(&self) -> Option<&[u8]> {
        self.readback.as_deref()
    }
}

/// Immutable host-accessible buffer for a completed WebGPU tabulation.
#[derive(Debug, Default)]
pub struct Plane {
    samples: Vec<f32>,
    extent: [u32; 2],
}

impl Plane {
    /// Retain a completed CPU raster until the next WebGPU upload.
    pub fn from_cpu(extent: [u32; 2], fill: impl FnOnce(&mut [f32])) -> Result<Self, Error> {
        let len = extent[0]
            .checked_mul(extent[1])
            .ok_or("WebGPU plane overflow")?;
        let mut samples = Vec::new();
        samples.try_reserve_exact(len as usize)?;
        samples.resize(len as usize, 0.);
        fill(&mut samples);
        Ok(Self { samples, extent })
    }

    /// Dimensions of a nonempty snapshot.
    pub fn extent(&self) -> Option<[u32; 2]> {
        (!self.samples.is_empty()).then_some(self.extent)
    }

    /// Borrow the completed scalar samples.
    #[must_use]
    pub fn buffer(&self) -> &[f32] {
        &self.samples
    }
}

#[derive(Clone, Copy)]
enum Target {
    Surface,
    Compute(ComputeKind),
}

struct WebGpuCompiler<'a> {
    target: Target,
    tables: &'a [(u32, u32)],
    planes: &'a [usize],
    options: WgslOptions,
    runs: VerticalRuns,
}

impl Backend for WebGpuCompiler<'_> {
    type Program = (u32, String);
    type Error = Error;

    fn row_lanes(&self) -> core::num::NonZeroU32 {
        core::num::NonZeroU32::MIN
    }
    fn search_model(&self) -> &'static pixelflow_search::egraph::decision::SearchModel {
        static MODEL: std::sync::LazyLock<pixelflow_search::egraph::decision::SearchModel> =
            std::sync::LazyLock::new(|| {
                pixelflow_search::egraph::decision::SearchModel::from_cost_model(
                    cost_model().clone(),
                )
            });
        &MODEL
    }

    fn emit(
        &self,
        arena: &ExprArena,
        root: ExprId,
        shape: LatticeShape,
    ) -> Result<Self::Program, Error> {
        let args_flag = if ArgsStorage::for_count(arena.uniforms().len()).is_storage() {
            KIND_ARGS_STORAGE
        } else {
            0
        };
        let (kind, source) = match self.target {
            Target::Surface => (
                KIND_SURFACE | args_flag,
                self.options.pixels(arena, root, self.tables)?,
            ),
            Target::Compute(compute_kind) => {
                let base_kind = match compute_kind {
                    ComputeKind::RealIndices => KIND_COMPUTE_REAL,
                    ComputeKind::WordPixels | ComputeKind::WordIndices => KIND_COMPUTE_WORD,
                };
                (
                    base_kind | args_flag,
                    ComputeSpec {
                        extent: shape.extent(),
                        bindings: TableBindings {
                            tables: self.tables,
                            planes: self.planes,
                        },
                        kind: compute_kind,
                        options: self.options,
                        runs: self.runs,
                    }
                    .emit(arena, root)?,
                )
            }
        };
        Ok((kind, source))
    }
}

/// Frame tables share a single storage binding with the constant tables.
/// The shader orders the reads, while each slot names the caller's input.
#[derive(Default)]
struct FrameTables {
    slots: Vec<(u32, u32)>,
    words: u32,
}

impl FrameTables {
    fn push(&mut self, index: u32, words: u32) -> Result<(), Error> {
        if index >= FRAME_SLOT || words == 0 {
            return Err("invalid WebGPU frame table".into());
        }
        self.words = self
            .words
            .checked_add(words)
            .filter(|&n| n <= u32::MAX / 4)
            .ok_or("WebGPU frame table overflow")?;
        self.slots.push((index, words));
        Ok(())
    }

    fn updates(&self, inputs: &[Option<&[f32]>]) -> Result<Vec<[u32; 3]>, Error> {
        let mut offset = 0;
        let mut updates = Vec::new();
        for &(slot, words) in &self.slots {
            let input = inputs
                .get(slot as usize)
                .ok_or("missing WebGPU frame table")?;
            if let Some(data) = input {
                if data.len() != words as usize {
                    return Err("invalid WebGPU frame table length".into());
                }
                updates.push([offset, data.as_ptr() as u32, words]);
            }
            offset += words;
        }
        Ok(updates)
    }
}

/// Device-independent result of a WebGPU compilation.
pub struct Shader {
    kind: u32,
    source: String,
    tables: Vec<Arc<[f32]>>,
    frame: FrameTables,
    planes: usize,
    workgroups: [u32; 2],
}

impl Shader {
    /// Prepare a portable surface without requesting a device.
    pub fn surface(kernel: &Kernel, extent: [u32; 2]) -> Result<Self, Error> {
        Self::surface_with_inputs(kernel, extent, |_| None)
    }

    /// Resolve open buffer identities to stable positions in the frame's
    /// argument list. Unused positions require no storage or upload.
    pub fn surface_with_inputs(
        kernel: &Kernel,
        extent: [u32; 2],
        mut position: impl FnMut(&BufferDecl) -> Option<usize>,
    ) -> Result<Self, Error> {
        let mut slots = Vec::new();
        let mut shader = Compilation {
            shape: LatticeShape::new(extent),
            target: Target::Surface,
            caps: WgslCaps::default(),
        }
        .prepare(kernel, Some(&mut slots))?;
        for decl in slots {
            let index =
                position(&decl).ok_or_else(|| format!("missing WebGPU input {:?}", decl.id))?;
            shader
                .frame
                .push(u32::try_from(index)?, decl.width * decl.height)?;
        }
        Ok(shader)
    }

    /// Write the device program and record its slots in the scene dictionary.
    /// The device buffer is assembled in shader order only at installation.
    pub fn write(
        &self,
        mut output: impl std::io::Write,
        mut intern: impl FnMut(&[f32]) -> usize,
    ) -> std::io::Result<()> {
        output.write_all(&self.kind.to_le_bytes())?;
        output.write_all(
            &u32::try_from(self.source.len())
                .map_err(std::io::Error::other)?
                .to_le_bytes(),
        )?;
        output.write_all(self.source.as_bytes())?;
        for table in &self.tables {
            let index = u32::try_from(intern(table)).map_err(std::io::Error::other)?;
            if index >= FRAME_SLOT {
                return Err(std::io::Error::other("surface dictionary too large"));
            }
            output.write_all(&index.to_le_bytes())?;
            output.write_all(
                &u32::try_from(table.len())
                    .map_err(std::io::Error::other)?
                    .to_le_bytes(),
            )?;
        }
        for &(index, words) in &self.frame.slots {
            output.write_all(&(FRAME_SLOT | index).to_le_bytes())?;
            output.write_all(&words.to_le_bytes())?;
        }
        Ok(())
    }

    fn install(&self) -> Result<u32, Error> {
        let Self {
            kind,
            source,
            tables,
            planes,
            ..
        } = self;
        let table_words = tables.concat();
        let mut message = [0u8; DIAGNOSTIC_BYTES];
        // SAFETY: source and table_words slices remain valid for the duration of the host compile call,
        // and message is writable for DIAGNOSTIC_BYTES.
        let handle = unsafe {
            pf_wg_link_v2(
                *kind,
                source.as_ptr(),
                source.len(),
                table_words.as_ptr(),
                table_words.len(),
                *planes,
                message.as_mut_ptr(),
                message.len(),
                self.frame.words,
            )
        };
        if handle == 0 {
            return Err(diagnostic(&message));
        }
        Ok(handle)
    }
}

/// A compiled WebGPU pipeline specialized to one lattice and its linked arguments.
pub struct Program<T = f32> {
    output: std::marker::PhantomData<T>,
    handle: u32,
    extent: [u32; 2],
    workgroups: [u32; 2],
    identities: Vec<pixelflow_ir::arena::UniformIdentity>,
    args: pixelflow_ir::Bindings,
    frame: FrameTables,
    out: Vec<T>,
}

// SAFETY: WebGPU handles live on the browser principal; the bridge serializes all calls
// onto the principal event loop and Program requires exclusive `&mut self` for dispatch.
unsafe impl<T: Send> Send for Program<T> {}

impl<T> Drop for Program<T> {
    fn drop(&mut self) {
        if self.handle != 0 {
            // SAFETY: handle was returned by pf_wg_link_v2 and has not yet been released.
            unsafe { pf_wg_release(self.handle) };
        }
    }
}

impl Program {
    /// Compile a real contraction with the device opcode prices.
    pub fn contraction(
        product: &pixelflow_ir::Contraction<pixelflow_ir::contraction::Real>,
    ) -> Result<Self, Error> {
        Self::compile(
            &pixelflow_search::contraction::device(product, cost_model()),
            product.shape(),
        )
    }

    /// Compile a real-valued compute kernel over index coordinates.
    pub fn compile(kernel: &Kernel, shape: LatticeShape) -> Result<Self, Error> {
        Self::build(kernel, shape, Target::Compute(ComputeKind::RealIndices))
    }

    /// Demand one complete plane, retaining its samples.
    pub fn into_plane(mut self) -> Result<Plane, Error> {
        self.collapse()?;
        Ok(Plane {
            samples: std::mem::take(&mut self.out),
            extent: self.extent,
        })
    }
}

impl Program<u32> {
    /// Compile an exact contraction on integer lattice coordinates.
    pub fn word_contraction<A: pixelflow_ir::contraction::Algebra>(
        product: &pixelflow_ir::Contraction<A>,
    ) -> Result<Self, Error>
    where
        A::Output: pixelflow_ir::contraction::WordElement,
    {
        Self::words(
            &pixelflow_search::contraction::device(product, cost_model()),
            product.shape(),
        )
    }

    /// Compile a packed GF(2) product with one indexed invocation per output word.
    pub fn packed(
        product: pixelflow_ir::contraction::PackedRows,
        inputs: [&[u32]; 2],
    ) -> Result<Self, Error> {
        let kernel = crate::packed::bound_kernel(product, inputs)?;
        Self::words(&kernel, product.shape())
    }

    fn words(kernel: &Kernel, shape: LatticeShape) -> Result<Self, Error> {
        Self::build(kernel, shape, Target::Compute(ComputeKind::WordIndices))
    }

    /// Compile a packed-word compute kernel sampled at pixel centers.
    pub fn pixels(kernel: &Kernel, shape: LatticeShape) -> Result<Self, Error> {
        Self::build(kernel, shape, Target::Compute(ComputeKind::WordPixels))
    }
}

impl Program<Surface> {
    /// Install a portable surface once. Its viewport is a draw-time property.
    /// A valid surface without a browser device returns `Ok(None)`.
    ///
    /// # Errors
    /// Reports corrupt surface data, device setup and pipeline installation failures.
    pub fn resident(
        data: &[u8],
        params: &[pixelflow_ir::Uniform],
        captures: &[Arc<[f32]>],
    ) -> Result<Option<Self>, Error> {
        let (header, body) = data.split_at_checked(8).ok_or("missing surface header")?;
        let kind = u32::from_le_bytes(header[..4].try_into()?);
        let len = u32::from_le_bytes(header[4..].try_into()?) as usize;
        let (source, tables) = body
            .split_at_checked(len)
            .ok_or("truncated surface source")?;
        let (slots, tail) = tables.as_chunks::<8>();
        if kind & !KIND_ARGS_STORAGE != KIND_SURFACE || !tail.is_empty() {
            return Err("invalid surface image".into());
        }
        let mut tables = Vec::with_capacity(slots.len());
        let mut frame = FrameTables::default();
        for slot in slots {
            let index = u32::from_le_bytes(slot[..4].try_into()?);
            let len = u32::from_le_bytes(slot[4..].try_into()?);
            if index & FRAME_SLOT != 0 {
                frame.push(index & !FRAME_SLOT, len)?;
                continue;
            }
            let table = captures
                .get(index as usize)
                .filter(|t| t.len() == len as usize && frame.slots.is_empty())
                .ok_or("invalid surface capture")?;
            tables.push(Arc::clone(table));
        }
        let source = std::str::from_utf8(source)?;
        if device_words()?.is_none() {
            return Ok(None);
        }
        let shader = Shader {
            kind,
            source: source.to_owned(),
            tables,
            frame,
            planes: 0,
            workgroups: [0, 0],
        };
        let decls: Vec<_> = params.iter().map(|p| p.decl()).collect();
        Ok(Some(Self {
            output: std::marker::PhantomData,
            handle: shader.install()?,
            frame: shader.frame,
            extent: [0, 0],
            workgroups: [0, 0],
            identities: decls.iter().map(|d| d.id).collect(),
            args: pixelflow_ir::Bindings::new(&decls),
            out: Vec::new(),
        }))
    }

    /// Set the drawable extent of a fullscreen fragment program.
    pub fn resize(&mut self, extent: [u32; 2]) {
        self.extent = extent;
    }

    /// Compile an RGBA fragment shader for direct canvas presentation.
    pub fn rgba(kernel: &Kernel, extent: [u32; 2]) -> Result<Self, Error> {
        Self::build(kernel, LatticeShape::new(extent), Target::Surface)
    }

    /// Draw the compiled scene onto the browser WebGPU canvas surface.
    pub fn render(&mut self, target: &mut Surface) -> Result<(), Error> {
        self.render_with_inputs(target, &[])
    }

    /// Draw after updating the supplied frame arguments. Omitted snapshots
    /// (`None`) keep their previous contents in the resident device table.
    pub fn render_with_inputs(
        &mut self,
        target: &mut Surface,
        inputs: &[Option<&[f32]>],
    ) -> Result<(), Error> {
        let updates = self.frame.updates(inputs)?;
        let [w, h] = self.extent;
        let (ptr, len) = match target.readback.as_mut() {
            Some(buf) => (buf.as_mut_ptr(), buf.len()),
            None => (std::ptr::null_mut(), 0),
        };
        let mut message = [0u8; DIAGNOSTIC_BYTES];
        let args = self.args.values()?;
        // SAFETY: the update descriptors and their sample slices, args and
        // optional readback buffer are borrowed for the synchronous call.
        let ok = unsafe {
            pf_wg_render_v2(
                self.handle,
                w,
                h,
                args.as_ptr(),
                args.len(),
                ptr,
                len,
                message.as_mut_ptr(),
                message.len(),
                updates.as_ptr(),
                updates.len(),
            )
        };
        if !ok {
            return Err(diagnostic(&message));
        }
        Ok(())
    }
}

impl<T: Copy + Default> Program<T> {
    /// Run the compute shader and borrow the row-major output samples.
    pub fn collapse(&mut self) -> Result<&[T], Error> {
        let [w, h] = self.extent;
        let count = usize::try_from(w)
            .ok()
            .and_then(|width| width.checked_mul(usize::try_from(h).ok()?))
            .ok_or("WebGPU compute output length overflow")?;
        if self.out.len() != count {
            self.out = vec![T::default(); count];
        }
        let dispatch = Dispatch {
            handle: self.handle,
            extent: self.extent,
            workgroups: self.workgroups,
            args: self.args.values()?,
            inputs: Vec::new(),
        };
        execute(&[dispatch], &mut self.out)?;
        Ok(&self.out)
    }
}

/// A real-valued field with one open binding per dynamic input.
pub struct Staged {
    program: Program,
    slots: Vec<BufferDecl>,
}

impl Staged {
    /// Compile with immutable captures and leave the other planes open.
    pub fn compile(kernel: &Kernel, shape: LatticeShape) -> Result<Self, Error> {
        let mut slots = Vec::new();
        let program = Program::link(
            kernel,
            shape,
            Target::Compute(ComputeKind::RealIndices),
            Some(&mut slots),
        )?;
        Ok(Self { program, slots })
    }
}

/// Inputs are borrowed through submission. Device results name an earlier
/// dispatch in this pull, so only the last plane needs host access.
#[derive(Clone, Copy)]
pub enum Input<'a> {
    /// Host snapshot of a discrete parameter.
    Samples(&'a [f32]),
    /// Zero-based position in the current submission.
    Output(usize),
}

struct Dispatch<'a> {
    handle: u32,
    extent: [u32; 2],
    workgroups: [u32; 2],
    args: &'a [f32],
    inputs: Vec<Input<'a>>,
}

/// One ordered submission. The lattice supplies the dependency edges.
#[derive(Default)]
pub struct Batch<'a>(Vec<Dispatch<'a>>);

impl<'a> Batch<'a> {
    /// Link by identity, regardless of input order. An exclusive program
    /// borrow prevents a later stage from overwriting its device output.
    pub fn push(
        &mut self,
        stage: &'a mut Staged,
        inputs: &[(BufferDecl, Input<'a>)],
    ) -> Result<Input<'a>, Error> {
        if inputs.len() != stage.slots.len() {
            return Err("expected one WebGPU plane per open parameter".into());
        }
        let mut ordered = Vec::with_capacity(inputs.len());
        for &decl in &stage.slots {
            let &(_, input) = inputs
                .iter()
                .find(|(d, _)| *d == decl)
                .ok_or_else(|| format!("missing WebGPU plane {:?}", decl.id))?;
            let valid = match input {
                Input::Samples(data) => data.len() == (decl.width * decl.height) as usize,
                Input::Output(i) => self
                    .0
                    .get(i)
                    .is_some_and(|d| d.extent == [decl.width, decl.height]),
            };
            if !valid {
                return Err(format!("invalid WebGPU plane for {:?}", decl.id).into());
            }
            ordered.push(input);
        }
        let id = self.0.len();
        let program = &stage.program;
        self.0.push(Dispatch {
            handle: program.handle,
            extent: program.extent,
            workgroups: program.workgroups,
            args: program.args.values()?,
            inputs: ordered,
        });
        Ok(Input::Output(id))
    }

    /// Execute the whole dependency graph, returning an independent snapshot.
    pub fn collapse(self) -> Result<Plane, Error> {
        let [w, h] = self.0.last().ok_or("empty WebGPU submission")?.extent;
        let mut out = vec![0.; (w * h) as usize];
        execute(&self.0, &mut out)?;
        Ok(Plane {
            samples: out,
            extent: [w, h],
        })
    }
}

fn execute<T>(steps: &[Dispatch<'_>], out: &mut [T]) -> Result<(), Error> {
    // Each command has seven words, then two words per read. An empty
    // length denotes an earlier output. Captures stay bound at compilation.
    let mut commands = Vec::new();
    for step in steps {
        let [cols, rows] = step.workgroups;
        commands.extend([
            step.handle,
            cols,
            rows,
            step.extent[0] * step.extent[1] * 4,
            step.args.as_ptr() as u32,
            u32::try_from(step.args.len())?,
            u32::try_from(step.inputs.len())?,
        ]);
        for &input in &step.inputs {
            commands.extend(match input {
                Input::Samples(data) => [data.as_ptr() as u32, u32::try_from(data.len())?],
                Input::Output(i) => [u32::try_from(i)?, 0],
            });
        }
    }
    let mut message = [0u8; DIAGNOSTIC_BYTES];
    // SAFETY: the command stream, program arguments, and host snapshots
    // remain borrowed throughout this synchronous 32-bit WASI bridge call.
    // The destination and diagnostic slices are exclusively owned.
    if !unsafe {
        pf_wg_submit(
            commands.as_ptr(),
            commands.len(),
            out.as_mut_ptr().cast(),
            std::mem::size_of_val(out),
            message.as_mut_ptr(),
            message.len(),
        )
    } {
        return Err(diagnostic(&message));
    }
    Ok(())
}

impl<T> Program<T> {
    fn build(kernel: &Kernel, shape: LatticeShape, target: Target) -> Result<Self, Error> {
        Self::link(kernel, shape, target, None)
    }
    fn link(
        kernel: &Kernel,
        shape: LatticeShape,
        target: Target,
        open: Option<&mut Vec<BufferDecl>>,
    ) -> Result<Self, Error> {
        let shader = Compilation {
            shape,
            target,
            caps: device_caps()?,
        }
        .prepare(kernel, open)?;
        let handle = shader.install()?;
        let plan = &kernel.link_signature().expanded;
        Ok(Self {
            output: std::marker::PhantomData,
            handle,
            extent: shape.extent(),
            workgroups: shader.workgroups,
            frame: shader.frame,
            identities: plan.uniforms.iter().map(|u| u.id).collect(),
            args: pixelflow_ir::Bindings::new(&plan.uniforms),
            out: Vec::new(),
        })
    }

    /// Rebind a linked argument by identity without recompiling.
    pub fn set(&mut self, uniform: pixelflow_ir::Uniform, value: f32) -> Result<(), Error> {
        let index = self
            .identities
            .iter()
            .position(|id| *id == uniform.identity())
            .ok_or("unknown WebGPU uniform")?;
        self.args.set(index, value)?;
        Ok(())
    }
}

/// Device and lattice for which extraction is priced.
struct Compilation {
    shape: LatticeShape,
    target: Target,
    caps: WgslCaps,
}

impl Compilation {
    fn prepare(
        self,
        kernel: &Kernel,
        mut open: Option<&mut Vec<BufferDecl>>,
    ) -> Result<Shader, Error> {
        let Self {
            shape,
            target,
            caps,
        } = self;
        let extent = shape.extent();
        let [w, h] = extent;
        if w == 0 || h == 0 || w.checked_mul(h).is_none() {
            return Err("invalid WebGPU grid for 32-bit output indices".into());
        }
        let plan = &kernel.link_signature().expanded;
        let mut tables = Vec::with_capacity(plan.buffers.len());
        let mut captures = Vec::new();
        let mut offset = 0_u32;
        let mut planes = Vec::new();
        for decl in &plan.buffers {
            let len = decl
                .width
                .checked_mul(decl.height)
                .filter(|&n| n > 0 && n <= u32::MAX / 4)
                .ok_or("invalid WebGPU input extent")?;
            let Some((_, data)) = kernel.buffer_data().find(|(id, _)| *id == decl.id) else {
                let slots = open
                    .as_mut()
                    .ok_or_else(|| format!("missing WebGPU input {:?}", decl.id))?;
                slots.push(*decl);
                planes.push(tables.len());
                tables.push((0, len));
                continue;
            };
            if data.len() != len as usize {
                return Err(format!("invalid WebGPU table size for {:?}", decl.id).into());
            }
            tables.push((offset, len));
            offset = offset.checked_add(len).ok_or("WebGPU table overflow")?;
            captures.push(Arc::clone(data));
        }
        let options = WgslOptions { caps };
        let (runs, workgroups) = match target {
            Target::Surface => {
                // Keep the fragment layout independent of how many inputs the
                // scene reads. Each open plane follows the captured prefix.
                for slot in planes.drain(..) {
                    let (start, len) = &mut tables[slot];
                    *start = offset;
                    offset = offset
                        .checked_add(*len)
                        .filter(|&n| n <= u32::MAX / 4)
                        .ok_or("WebGPU surface table overflow")?;
                }
                (VerticalRuns::Single, [0, 0])
            }
            Target::Compute(_) => {
                let runs = if extent[1].is_multiple_of(RUN_ROWS) {
                    VerticalRuns::Multi
                } else {
                    VerticalRuns::Single
                };
                let dispatch = crate::wgsl_compute::plan_grid(extent, runs)?;
                (runs, dispatch.workgroups())
            }
        };
        let compiler = WebGpuCompiler {
            target,
            tables: &tables,
            planes: &planes,
            options,
            runs,
        };
        let (kind, source) = compiler.compile(kernel, shape)?;
        Ok(Shader {
            kind,
            source,
            tables: captures,
            frame: FrameTables::default(),
            planes: planes.len(),
            workgroups,
        })
    }
}
