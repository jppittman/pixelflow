//! Portable fullscreen source is prepared alongside SIMD. A canvas installs
//! the pipeline once. Plain memory targets never request a browser device.
use super::super::{CpuField, Geometry, SceneLibrary, Uniform, Viewport};
use pixelflow_codegen::webgpu::{Program, Shader, Surface};
use pixelflow_core::DiscreteArgument;
use std::sync::{Arc, Mutex, OnceLock};

pub(crate) fn prepare<const N: usize>(
    field: &CpuField<'_, N>,
    geometry: Geometry,
    archive: &mut super::super::Archive,
) -> std::io::Result<(String, Vec<u8>)> {
    let mut params = field.params.to_vec();
    let packed = crate::render::packed::packed_kernel(field.color, [0, 8, 16, 24]);
    let (kernel, view) = match geometry {
        Geometry::Fixed(size) => (packed, Viewport::Pixels(size)),
        Geometry::Adaptive(view) => {
            let (kernel, camera) = view.project(packed);
            params.extend(camera);
            (kernel, view)
        }
    };
    let shader = Shader::surface_with_inputs(&kernel, view.size(), |decl| {
        archive.inputs().iter().position(|p| p.matches(decl))
    })
    .map_err(|error| std::io::Error::other(format!("prepare WebGPU surface: {error}")))?;
    let mut slots = Vec::new();
    for uniform in &kernel.link_signature().expanded.uniforms {
        let index = params.iter().position(|p| p.identity() == uniform.id);
        if index.is_none() && uniform.default.is_none() {
            return Err(std::io::Error::other("unbound surface input"));
        }
        slots.push((index, uniform.default.unwrap_or(0.).to_bits()));
    }
    let mut image = Vec::new();
    shader.write(&mut image, |table| {
        let words: Vec<_> = table.iter().map(|v| v.to_bits()).collect();
        archive.intern(&words)
    })?;
    let mapping = match view {
        Viewport::Pixels(_) => "Pixels",
        Viewport::Fit(_) => "Fit",
    };
    let attach = format!(
        ".with_surface(&include_bytes!(\"scene.bin\")[CPU_LEN..], &{slots:?}, pixelflow_graphics::render::scene::Viewport::{mapping}(EXTENT))"
    );
    Ok((attach, image))
}

#[derive(Clone, Default)]
pub(crate) struct Image(Option<Arc<Pipeline>>);
struct Pipeline {
    view: Viewport,
    data: &'static [u8],
    captures: Vec<Arc<[f32]>>,
    slots: Vec<(Uniform, Option<usize>)>,
    program: OnceLock<Option<Mutex<Resident>>>,
}

struct Resident {
    program: Program<Surface>,
    // Keep the last snapshots alive so storage identity cannot be recycled
    // between submissions. Frames can be presented in any order.
    previous: Arc<[DiscreteArgument]>,
}

impl<const N: usize> SceneLibrary<N> {
    /// Attach the generated presentation program to its raster schedules.
    #[doc(hidden)]
    pub fn with_surface(
        mut self,
        data: &'static [u8],
        slots: &[(Option<usize>, u32)],
        view: Viewport,
    ) -> Self {
        self.surface = Image(Some(Arc::new(Pipeline {
            view,
            data,
            captures: self.tables.clone(),
            slots: slots
                .iter()
                .map(|&(index, bits)| (Uniform::new(f32::from_bits(bits)), index))
                .collect(),
            program: OnceLock::new(),
        })));
        self
    }
}

#[derive(Clone, Default)]
pub(crate) struct Submission(Option<Frame>);

#[derive(Clone)]
struct Frame {
    pipeline: Arc<Pipeline>,
    extent: [u32; 2],
    args: Vec<f32>,
    inputs: Arc<[DiscreteArgument]>,
}

impl Image {
    pub(crate) fn bind(
        &self,
        extent: [u32; 2],
        values: &[f32],
        inputs: &[DiscreteArgument],
    ) -> Submission {
        Submission(self.0.as_ref().map(|pipeline| {
            let mut args = values.to_vec();
            args.extend(pipeline.view.coordinates(extent, [0, 0]));
            Frame {
                pipeline: pipeline.clone(),
                extent,
                args,
                inputs: Arc::from(inputs),
            }
        }))
    }
}

impl crate::render::packed::PackedFrame {
    /// Present directly when a device accepts the linked surface.
    /// Return false when the scene has no linked surface or no device is available.
    ///
    /// # Panics
    /// A corrupt library, failed install or failed draw is an application error.
    pub fn present(&self, target: &mut Surface) -> bool {
        let Some(Frame {
            pipeline,
            extent,
            args,
            inputs,
        }) = &self.surface.0
        else {
            return false;
        };
        let Some(program) = pipeline.program.get_or_init(|| {
            let params: Vec<_> = pipeline.slots.iter().map(|&(p, _)| p).collect();
            Program::resident(pipeline.data, &params, &pipeline.captures)
                .expect("install linked WebGPU surface")
                .map(|program| {
                    Mutex::new(Resident {
                        program,
                        previous: Arc::default(),
                    })
                })
        }) else {
            return false;
        };
        let mut resident = program.lock().expect("surface poisoned");
        let Resident { program, previous } = &mut *resident;
        program.resize(*extent);
        for &(p, slot) in &pipeline.slots {
            if let Some(i) = slot {
                program.set(p, args[i]).expect("linked surface input");
            }
        }
        let updates: Vec<_> = inputs
            .iter()
            .enumerate()
            .map(|(i, input)| {
                let samples = input.binding().1;
                let current = previous
                    .get(i)
                    .is_some_and(|old| std::ptr::eq(old.binding().1, samples));
                (!current).then_some(samples)
            })
            .collect();
        program
            .render_with_inputs(target, &updates)
            .expect("render linked WebGPU surface");
        *previous = Arc::clone(inputs);
        true
    }
}
