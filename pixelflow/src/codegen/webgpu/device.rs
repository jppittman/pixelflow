//! Browser device installation and dispatch.
use super::wgsl_program::{Compilation, Shader, Target};
use crate::codegen::{wgsl::WgslCaps, wgsl_compute::ComputeKind};
use crate::ir::{Kernel, LatticeShape, arena::BufferDecl};
type Error = Box<dyn std::error::Error>;
use crate::codegen::wgsl_compute::decode_device_caps;
use std::ffi::CStr;

const DIAGNOSTIC_BYTES: usize = 4096;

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
pub struct Surface;

impl Surface {
    /// Create a presentation-only canvas surface.
    #[must_use]
    pub fn new() -> Self {
        Self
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

impl Shader {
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
                0,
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
    args: crate::UniformBlock,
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
    pub fn render(&mut self, _target: &mut Surface) -> Result<(), Error> {
        let [w, h] = self.extent;
        let mut message = [0u8; DIAGNOSTIC_BYTES];
        let args = self.args.values()?;
        // SAFETY: args and message are borrowed for the synchronous call.
        let ok = unsafe {
            pf_wg_render_v2(
                self.handle,
                w,
                h,
                args.as_ptr(),
                args.len(),
                std::ptr::null_mut(),
                0,
                message.as_mut_ptr(),
                message.len(),
                std::ptr::null(),
                0,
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
            Compilation::on_device(shape, Target::Compute(ComputeKind::RealIndices))?,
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

impl Compilation {
    fn on_device(shape: LatticeShape, target: Target) -> Result<Self, Error> {
        Ok(Self {
            shape,
            target,
            caps: device_caps()?,
        })
    }
}

impl<T> Program<T> {
    fn build(kernel: &Kernel, shape: LatticeShape, target: Target) -> Result<Self, Error> {
        Self::link(kernel, Compilation::on_device(shape, target)?, None)
    }
    fn link(
        kernel: &Kernel,
        compilation: Compilation,
        open: Option<&mut Vec<BufferDecl>>,
    ) -> Result<Self, Error> {
        use crate::codegen::linker::{DeviceTarget, LinkRegistry};
        let shape = compilation.shape;
        let output = match compilation.target {
            Target::Compute(ComputeKind::RealIndices) => Some(DeviceTarget::Samples),
            Target::Compute(ComputeKind::WordPixels) => Some(DeviceTarget::Pixels),
            Target::Surface => Some(DeviceTarget::Surface),
            Target::Compute(ComputeKind::WordIndices) => None,
        };
        let image = output.and_then(|t| LinkRegistry::global().device(kernel, shape, t));
        let shader = compilation.prepare(kernel, open, image)?;
        let handle = shader.install()?;
        Ok(Self {
            output: std::marker::PhantomData,
            handle,
            extent: shape.extent(),
            workgroups: shader.workgroups,
            args: crate::UniformBlock::for_kernel(kernel),
            out: Vec::new(),
        })
    }

    /// Rebind a linked argument by identity without recompiling.
    pub fn set(&mut self, uniform: crate::ir::Uniform, value: f32) -> Result<(), Error> {
        self.args.set(uniform, value)?;
        Ok(())
    }

    /// Bind a plan count without rebuilding the linked program.
    pub fn set_schedule(&mut self, param: crate::ScheduleParam, count: u32) -> Result<(), Error> {
        self.args.set_schedule(param, count)?;
        Ok(())
    }
}
