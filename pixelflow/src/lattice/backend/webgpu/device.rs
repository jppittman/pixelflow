//! Browser device installation and dispatch.
use crate::codegen::internal::Selections;
use crate::codegen::internal::{Compilation, Shader, Target};
use crate::codegen::internal::{ComputeKind, WgslCaps};
use crate::ir::Traversal as _;
use crate::ir::{Kernel, arena::BufferDecl, bounds};
type Error = Box<dyn std::error::Error>;
use crate::codegen::internal::decode_device_caps;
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
        definition: usize,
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

fn install(shader: &Shader, definition: usize) -> Result<u32, Error> {
    let Shader {
        kind,
        source,
        tables,
        planes,
        ..
    } = shader;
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
            shader.frame_words,
            definition,
        )
    };
    if handle == 0 {
        return Err(diagnostic(&message));
    }
    Ok(handle)
}

pub(crate) type Program<T = f32> = crate::Manifold<crate::WebGpu, T>;

mod resident {
    use super::*;
    pub struct State<T> {
        pub(super) surface: Option<Box<Program<Surface>>>,
        pub(super) slots: Vec<BufferDecl>,
        pub(super) inputs: Vec<crate::DiscreteArgument>,
        pub(super) handle: u32,
        pub(super) tile: [u32; 2],
        pub(super) workgroups: [u32; 2],
        pub(super) out: Vec<T>,
    }

    impl crate::lattice::backend::Storage for crate::WebGpu {
        type State<T> = State<T>;

        fn prepare_word(&self, kernel: &Kernel, extent: [u32; 2]) -> Result<Program<u32>, Error> {
            let shape = bounds::fixed(extent);
            let mut selections = Selections::new(kernel);
            let mut program = Program::build(&mut selections, shape, Target::Compute(ComputeKind::WordIndices))?;
            program.state.surface = Some(Box::new(Program::build(
                &mut selections,
                shape,
                Target::Surface,
            )?));
            Ok(program)
        }

        fn bake_words(&self, kernel: &Kernel, extent: [u32; 2]) -> Result<Self::Words, Error> {
            // A completed plane never needs a presentation pipeline.
            Self::words(Program::words(kernel, bounds::fixed(extent))?)
        }

        type Words = Vec<u32>;

        fn words(mut field: Program<u32>) -> Result<Vec<u32>, Error> {
            field.collapse()?;
            Ok(std::mem::take(&mut field.state.out))
        }

        fn rebound<T>(_: &mut State<T>) {}
    }
}

impl<T> Drop for resident::State<T> {
    fn drop(&mut self) {
        if self.handle != 0 {
            // SAFETY: handle was returned by pf_wg_link_v2 and has not yet been released.
            unsafe { pf_wg_release(self.handle) };
        }
    }
}

impl Program {
    /// Compile a real-valued compute kernel over index coordinates.
    pub(crate) fn indices(kernel: &Kernel, shape: bounds::Axes) -> Result<Self, Error> {
        Self::build(&mut Selections::new(kernel), shape, Target::Compute(ComputeKind::RealIndices))
    }

    /// Demand one complete plane, retaining its samples.
    pub fn into_plane(mut self) -> Result<Plane, Error> {
        self.collapse()?;
        Ok(Plane {
            samples: std::mem::take(&mut self.state.out),
            extent: self.extent,
        })
    }
}

impl<T> Program<T> {
    /// Snapshot both compute and presentation inputs in the linked order.
    pub fn set_inputs(&mut self, inputs: &[crate::DiscreteArgument]) -> Result<(), Error> {
        let ordered = crate::DiscreteArgument::ordered(self.state.slots.iter().copied(), inputs)?;
        self.state.inputs = ordered.into_iter().cloned().collect();
        if let Some(surface) = &mut self.state.surface {
            assert_eq!(
                self.state.slots, surface.state.slots,
                "surface input order changed"
            );
            surface.state.inputs.clone_from(&self.state.inputs);
        }
        Ok(())
    }

    /// Reschedule the resident pipelines without recompiling either entry.
    pub fn set_extent(&mut self, extent: [u32; 2]) -> Result<(), Error> {
        self.state.workgroups = crate::codegen::internal::bind_grid(extent, self.state.tile)?;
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

    /// Compile a word kernel at lattice indices.
    fn words(kernel: &Kernel, shape: bounds::Axes) -> Result<Self, Error> {
        Self::build(&mut Selections::new(kernel), shape, Target::Compute(ComputeKind::WordIndices))
    }
}

impl Program<Surface> {
    /// Draw the compiled scene onto the browser WebGPU canvas surface.
    pub fn render(&mut self, _target: &mut Surface) -> Result<(), Error> {
        let [w, h] = self.extent;
        let mut message = [0u8; DIAGNOSTIC_BYTES];
        let args = self.uniforms.values()?;
        if self.state.inputs.len() != self.state.slots.len() {
            return Err("unbound WebGPU surface input".into());
        }
        let mut offset = 0u32;
        let mut updates = Vec::with_capacity(self.state.inputs.len());
        for input in &self.state.inputs {
            let (_, samples) = input.binding();
            let n = u32::try_from(samples.len())?;
            updates.push([offset, samples.as_ptr() as u32, n]);
            offset = offset.checked_add(n).ok_or("surface buffer overflow")?;
        }
        // SAFETY: the update directory, input snapshots, args and message
        // remain borrowed throughout the synchronous submission.
        let ok = unsafe {
            pf_wg_render_v2(
                self.state.handle,
                w,
                h,
                args.as_ptr(),
                args.len(),
                std::ptr::null_mut(),
                0,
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
        if self.state.out.len() != count {
            self.state.out = vec![T::default(); count];
        }
        if self.state.inputs.len() != self.state.slots.len() {
            return Err("unbound WebGPU compute input".into());
        }
        let dispatch = Dispatch {
            handle: self.state.handle,
            extent: self.extent,
            workgroups: self.state.workgroups,
            args: self.uniforms.values()?,
            inputs: self
                .state
                .inputs
                .iter()
                .map(|v| Input::Samples(v.binding().1))
                .collect(),
        };
        execute(&[dispatch], &mut self.state.out)?;
        Ok(&self.state.out)
    }
}

/// A real-valued field with one open binding per dynamic input.
pub struct Staged {
    program: Program,
    slots: Vec<BufferDecl>,
}

impl Staged {
    /// Compile with immutable captures and leave the other planes open.
    pub fn compile(kernel: &Kernel, shape: bounds::Axes) -> Result<Self, Error> {
        let mut slots = Vec::new();
        let program = Program::link(
            &mut Selections::new(kernel),
            on_device(shape, Target::Compute(ComputeKind::RealIndices))?,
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
            handle: program.state.handle,
            extent: program.extent,
            workgroups: program.state.workgroups,
            args: program.uniforms.values()?,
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
    // Keep the schedule suffix private to the compute ABI. All packets
    // remain live until the synchronous submission finishes.
    let packets: Vec<_> = steps
        .iter()
        .map(|step| {
            let mut packet = Vec::with_capacity(step.args.len() + 2);
            packet.extend_from_slice(step.args);
            packet.extend(step.extent.map(|n| n as f32));
            packet
        })
        .collect();
    for (step, packet) in steps.iter().zip(&packets) {
        let [cols, rows] = step.workgroups;
        commands.extend([
            step.handle,
            cols,
            rows,
            step.extent[0] * step.extent[1] * 4,
            packet.as_ptr() as u32,
            u32::try_from(packet.len())?,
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

fn on_device(shape: bounds::Axes, target: Target) -> Result<Compilation, Error> {
    Ok(Compilation {
        shape,
        target,
        caps: device_caps()?,
    })
}

impl<T> Program<T> {
    fn build(selections: &mut Selections<'_>, shape: bounds::Axes, target: Target) -> Result<Self, Error> {
        Self::link(selections, on_device(shape, target)?, None)
    }
    fn link(
        selections: &mut Selections<'_>,
        compilation: Compilation,
        open: Option<&mut Vec<BufferDecl>>,
    ) -> Result<Self, Error> {
        use crate::codegen::linker::{DeviceTarget, LinkRegistry};
        let kernel = selections.kernel;
        let shape = compilation.shape;
        let output = match compilation.target {
            Target::Compute(ComputeKind::RealIndices) => Some(DeviceTarget::Samples),
            Target::Compute(ComputeKind::WordIndices) => Some(DeviceTarget::Words),
            Target::Surface => Some(DeviceTarget::Surface),
        };
        let image = output.and_then(|t| LinkRegistry::global().device(kernel, t));
        let mut slots = Vec::new();
        let shader = compilation.prepare(selections, Some(&mut slots), image.map(|(_, code)| code))?;
        if let Some(out) = open {
            out.extend_from_slice(&slots);
        }
        let handle = install(&shader, image.map_or(0, |(id, _)| id))?;
        Ok(Self {
            state: resident::State {
                surface: None,
                handle,
                slots,
                inputs: Vec::new(),
                tile: shader.tile,
                workgroups: shader.workgroups,
                out: Vec::new(),
            },
            extent: shape.extent(),
            uniforms: crate::UniformBlock::for_kernel(kernel),
        })
    }
}
