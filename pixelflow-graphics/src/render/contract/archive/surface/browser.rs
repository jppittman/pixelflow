//! Portable fullscreen source is prepared alongside SIMD. A canvas installs
//! the pipeline once. Plain memory targets never request a browser device.
use super::super::{Bindings, Projection, Raster, SceneLibrary, Uniform, Viewport};
use pixelflow_codegen::webgpu::{Program, Shader, Surface};
use pixelflow_core::{DiscreteArgument, Manifold};
use std::sync::{Arc, Mutex, OnceLock};

pub(in super::super) fn prepare(
    projection: &Projection,
    archive: &mut super::super::Archive,
) -> std::io::Result<(String, Vec<u8>)> {
    let Projection {
        words: kernel,
        params,
        view,
    } = projection;
    let shader = Shader::surface_with_inputs(kernel, view.size(), |decl| {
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

impl Pipeline {
    fn resident(&self) -> &Option<Mutex<Resident>> {
        self.program.get_or_init(|| {
            let params: Vec<_> = self.slots.iter().map(|&(p, _)| p).collect();
            Program::resident(self.data, &params, &self.captures)
                .expect("install linked WebGPU surface")
                .map(|program| {
                    Mutex::new(Resident {
                        program,
                        previous: Arc::default(),
                    })
                })
        })
    }
}

impl<const N: usize> super::super::super::CpuScene<N> {
    /// Install the build-time shader before the first frame needs it.
    /// Calls must run on a WebGPU bridge worker. All schedules of this
    /// library share the same device pipeline, including after a resize.
    ///
    /// # Errors
    /// Returns an error for a raster-only scene or an unavailable device.
    ///
    /// # Panics
    /// Fails immediately if the browser rejects the linked image.
    pub fn install_surface(&self) -> Result<(), &'static str> {
        let pipeline = self
            .surface
            .0
            .as_ref()
            .ok_or("scene has no linked WebGPU surface")?;
        pipeline
            .resident()
            .as_ref()
            .map(|_| ())
            .ok_or("WebGPU device unavailable")
    }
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

// Each variant has its own raster history. A device submission never fills
// its tables. A memory target or unavailable device uses the ordinary binder.
#[derive(Default)]
pub(in crate::render::contract) struct Queue(Option<Arc<Fallback>>);

struct Fallback {
    raster: Mutex<Raster>,
    params: Box<[Uniform]>,
    slots: Box<[usize]>,
}

#[derive(Clone)]
pub(crate) struct Submission(Delivery);

#[derive(Clone)]
enum Delivery {
    Raster(Manifold),
    Canvas(Arc<Frame>),
}

struct Frame {
    pipeline: Arc<Pipeline>,
    extent: [u32; 2],
    args: Vec<f32>,
    inputs: Arc<[DiscreteArgument]>,
    fallback: Arc<Fallback>,
    bound: OnceLock<Manifold>,
}

impl From<Manifold> for Submission {
    fn from(frame: Manifold) -> Self {
        Self(Delivery::Raster(frame))
    }
}

impl AsRef<Manifold> for Submission {
    fn as_ref(&self) -> &Manifold {
        match &self.0 {
            Delivery::Raster(frame) => frame,
            Delivery::Canvas(frame) => frame.bound.get_or_init(|| {
                let Fallback {
                    raster,
                    params,
                    slots,
                } = &*frame.fallback;
                raster.lock().expect("raster schedule poisoned").bind(
                    Bindings {
                        values: &frame.args,
                        params,
                        slots,
                    },
                    &frame.inputs,
                )
            }),
        }
    }
}

impl super::super::Program {
    pub(in crate::render::contract) fn bind(
        &mut self,
        image: &Image,
        bindings: Bindings<'_>,
        inputs: &[DiscreteArgument],
    ) -> Submission {
        let Self { raster, queue } = self;
        let Some(pipeline) = &image.0 else {
            return raster.bind(bindings, inputs).into();
        };
        let extent = raster.extent;
        let fallback = queue.0.get_or_insert_with(|| {
            Arc::new(Fallback {
                raster: Mutex::new(raster.clone()),
                params: bindings.params.into(),
                slots: bindings.slots.into(),
            })
        });
        Submission(Delivery::Canvas(Arc::new(Frame {
            pipeline: pipeline.clone(),
            extent,
            args: bindings.values.to_vec(),
            inputs: Arc::from(inputs),
            fallback: fallback.clone(),
            bound: OnceLock::new(),
        })))
    }
}

impl crate::render::packed::PackedFrame {
    /// Present directly when a device accepts the linked surface.
    /// Return false when the scene has no linked surface or no device is available.
    ///
    /// # Panics
    /// A corrupt library, failed install or failed draw is an application error.
    pub fn present(&self, target: &mut Surface) -> bool {
        let Delivery::Canvas(frame) = &self.frame.0 else {
            return false;
        };
        let Frame {
            pipeline,
            extent,
            args,
            inputs,
            ..
        } = frame.as_ref();
        let Some(program) = pipeline.resident() else {
            return false;
        };
        let mut resident = program.lock().expect("surface poisoned");
        let Resident { program, previous } = &mut *resident;
        program.resize(*extent);
        let camera = pipeline.view.coordinates(*extent, [0, 0]);
        for &(p, slot) in &pipeline.slots {
            if let Some(i) = slot {
                let value = args
                    .get(i)
                    .copied()
                    .unwrap_or_else(|| camera[i - args.len()]);
                program.set(p, value).expect("linked surface input");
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
