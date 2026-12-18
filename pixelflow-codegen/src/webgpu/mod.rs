//! Browser WebGPU compilation and execution parallel to `metal`.
use crate::{backend::Backend, wgsl::ComputeKind};
use pixelflow_ir::{ExprArena, ExprId, Kernel, LatticeShape};
use std::ffi::CStr;

type Error = Box<dyn std::error::Error>;

const KIND_SURFACE: u32 = 0;
const KIND_COMPUTE_REAL: u32 = 1;
const KIND_COMPUTE_WORD: u32 = 2;
const DIAGNOSTIC_BYTES: usize = 4096;

#[link(wasm_import_module = "webgpu")]
unsafe extern "C" {
    fn pf_wg_compile(
        kind: u32,
        source: *const u8,
        source_len: usize,
        tables: *const f32,
        table_words: usize,
        message: *mut u8,
        capacity: usize,
    ) -> u32;
    fn pf_wg_render(
        handle: u32,
        width: u32,
        height: u32,
        args: *const f32,
        args_len: usize,
        readback: *mut u8,
        readback_len: usize,
        message: *mut u8,
        capacity: usize,
    ) -> bool;
    fn pf_wg_compute(
        handle: u32,
        width: u32,
        height: u32,
        args: *const f32,
        args_len: usize,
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
pub struct Plane(Vec<f32>);

impl Plane {
    /// Borrow the completed scalar samples.
    #[must_use]
    pub fn buffer(&self) -> &[f32] {
        &self.0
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
    table_words: &'a [f32],
}

impl Backend for WebGpuCompiler<'_> {
    type Program = u32;
    type Error = Error;

    fn emit(&self, arena: &ExprArena, root: ExprId, shape: LatticeShape) -> Result<u32, Error> {
        let (kind, source) = match self.target {
            Target::Surface => (KIND_SURFACE, crate::wgsl::pixels(arena, root, self.tables)?),
            Target::Compute(compute_kind) => {
                let kind = match compute_kind {
                    ComputeKind::RealIndices => KIND_COMPUTE_REAL,
                    ComputeKind::WordPixels => KIND_COMPUTE_WORD,
                };
                (
                    kind,
                    crate::wgsl::compute(arena, root, shape.extent(), self.tables, compute_kind)?,
                )
            }
        };
        let mut message = [0u8; DIAGNOSTIC_BYTES];
        // SAFETY: source and table_words slices remain valid for the duration of the host compile call,
        // and message is writable for DIAGNOSTIC_BYTES.
        let handle = unsafe {
            pf_wg_compile(
                kind,
                source.as_ptr(),
                source.len(),
                self.table_words.as_ptr(),
                self.table_words.len(),
                message.as_mut_ptr(),
                message.len(),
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
    identities: Vec<pixelflow_ir::arena::UniformIdentity>,
    args: Vec<f32>,
    out: Vec<T>,
}

// SAFETY: WebGPU handles live on the browser principal; the bridge serializes all calls
// onto the principal event loop and Program requires exclusive `&mut self` for dispatch.
unsafe impl<T: Send> Send for Program<T> {}

impl<T> Drop for Program<T> {
    fn drop(&mut self) {
        if self.handle != 0 {
            // SAFETY: handle was returned by pf_wg_compile and has not yet been released.
            unsafe { pf_wg_release(self.handle) };
        }
    }
}

impl Program {
    /// Compile a real-valued compute kernel over index coordinates.
    pub fn compile(kernel: &Kernel, shape: LatticeShape) -> Result<Self, Error> {
        Self::build(kernel, shape, Target::Compute(ComputeKind::RealIndices))
    }

    /// Demand one complete plane, retaining its samples.
    pub fn into_plane(mut self) -> Result<Plane, Error> {
        self.collapse()?;
        Ok(Plane(std::mem::take(&mut self.out)))
    }
}

impl Program<u32> {
    /// Compile a packed-word compute kernel sampled at pixel centers.
    pub fn pixels(kernel: &Kernel, shape: LatticeShape) -> Result<Self, Error> {
        Self::build(kernel, shape, Target::Compute(ComputeKind::WordPixels))
    }
}

impl Program<Surface> {
    /// Compile an RGBA fragment shader for direct canvas presentation.
    pub fn rgba(kernel: &Kernel, extent: [u32; 2]) -> Result<Self, Error> {
        Self::build(kernel, LatticeShape::new(extent), Target::Surface)
    }

    /// Draw the compiled scene onto the browser WebGPU canvas surface.
    pub fn render(&mut self, target: &mut Surface) -> Result<(), Error> {
        let [w, h] = self.extent;
        let (ptr, len) = match target.readback.as_mut() {
            Some(buf) => (buf.as_mut_ptr(), buf.len()),
            None => (std::ptr::null_mut(), 0),
        };
        let mut message = [0u8; DIAGNOSTIC_BYTES];
        // SAFETY: args and optional readback buffer remain borrowed for the synchronous bridge call.
        let ok = unsafe {
            pf_wg_render(
                self.handle,
                w,
                h,
                self.args.as_ptr(),
                self.args.len(),
                ptr,
                len,
                message.as_mut_ptr(),
                message.len(),
            )
        };
        if !ok {
            return Err(diagnostic(&message));
        }
        Ok(())
    }
}

impl<T: Copy> Program<T> {
    /// Run the compute shader and borrow the row-major output samples.
    pub fn collapse(&mut self) -> Result<&[T], Error> {
        let [w, h] = self.extent;
        let count = usize::try_from(w)
            .ok()
            .and_then(|width| width.checked_mul(usize::try_from(h).ok()?))
            .ok_or("WebGPU compute output length overflow")?;
        if self.out.len() != count {
            // SAFETY: T is Copy (f32 or u32); zeroed bit-pattern is valid.
            self.out = vec![unsafe { std::mem::zeroed() }; count];
        }
        let out_bytes = std::mem::size_of_val(self.out.as_slice());
        let mut message = [0u8; DIAGNOSTIC_BYTES];
        // SAFETY: args and out slices are valid and exclusively borrowed for pf_wg_compute.
        let ok = unsafe {
            pf_wg_compute(
                self.handle,
                w,
                h,
                self.args.as_ptr(),
                self.args.len(),
                self.out.as_mut_ptr().cast(),
                out_bytes,
                message.as_mut_ptr(),
                message.len(),
            )
        };
        if !ok {
            return Err(diagnostic(&message));
        }
        Ok(&self.out)
    }
}

impl<T> Program<T> {
    fn build(kernel: &Kernel, shape: LatticeShape, target: Target) -> Result<Self, Error> {
        let extent = shape.extent();
        let [w, h] = extent;
        if w == 0 || h == 0 || w.checked_mul(h).is_none() {
            return Err("invalid WebGPU grid for 32-bit output indices".into());
        }
        let plan = &kernel.link_signature().expanded;
        let mut tables = Vec::with_capacity(plan.buffers.len());
        let mut table_words = Vec::new();
        for decl in &plan.buffers {
            let (_, data) = kernel
                .buffer_data()
                .find(|(id, _)| *id == decl.id)
                .ok_or_else(|| format!("missing WebGPU input {:?}", decl.id))?;
            if data.is_empty()
                || decl.width.checked_mul(decl.height) != Some(u32::try_from(data.len())?)
            {
                return Err(format!("invalid WebGPU table size for {:?}", decl.id).into());
            }
            let start = u32::try_from(table_words.len()).map_err(|_| "WebGPU table overflow")?;
            let len = u32::try_from(data.len()).map_err(|_| "WebGPU table length overflow")?;
            tables.push((start, len));
            table_words.extend_from_slice(data);
        }
        let compiler = WebGpuCompiler {
            target,
            tables: &tables,
            table_words: &table_words,
        };
        let handle = compiler.compile(kernel, shape, &plan.buffers, &plan.uniforms)?;
        Ok(Self {
            output: std::marker::PhantomData,
            handle,
            extent,
            identities: plan.uniforms.iter().map(|u| u.id).collect(),
            args: plan.uniforms.iter().map(|u| u.default).collect(),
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
        self.args[index] = value;
        Ok(())
    }
}
