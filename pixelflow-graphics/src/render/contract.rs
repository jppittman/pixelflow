//! Binding and presentation contract shared by native and browser targets.
use super::{Pixel, packed::Bindings, scene::Scene};
use pixelflow_core::lattice::materialize::{Domains, SearchModel, Tables, configured_frame_model};
use pixelflow_core::{DiscreteArgument, DiscreteParam, Manifold, Uniform};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
};

static LINKED_ONLY: AtomicBool = AtomicBool::new(false);

/// Require linked scenes and pointer projections in this process. Call at
/// application startup, before creating workers. This one-way switch rejects
/// attempts to compile a source scene or picker, including on a cache hit.
/// Scheduling, frame binding and device installation remain available.
pub fn require_linked_scenes() {
    LINKED_ONLY.store(true, Ordering::Release);
}

#[track_caller]
pub(crate) fn check_source(kind: &str) {
    assert!(
        !LINKED_ONLY.load(Ordering::Acquire),
        "attempted to compile {kind} during linked playback"
    );
}

/// Rebind a compiled scene without changing its lattice.
pub trait SceneProgram<const N: usize> {
    /// Capture the input values for one queued frame.
    ///
    /// # Panics
    ///
    /// Panics on a value its input does not take, NaN and the infinities
    /// among them. For programs with tables, use [Self::bind_with_inputs].
    fn bind(&mut self, values: [f32; N]) -> Scene;

    /// Table identities in declaration order for this linked program.
    fn inputs(&self) -> &[DiscreteParam] {
        &[]
    }

    /// Bind snapshots in the declaration order of a linked scene. The scene
    /// supplies its own table identities, including after a reschedule.
    ///
    /// # Panics
    /// Rejects a wrong table count, extent or invalid scalar binding.
    fn bind_samples(&mut self, values: [f32; N], samples: &[Arc<Vec<f32>>]) -> Scene {
        let params = self.inputs();
        assert_eq!(params.len(), samples.len(), "wrong scene table count");
        let tables: Vec<_> = params
            .iter()
            .zip(samples)
            .map(|(p, data)| p.snapshot(Arc::clone(data)))
            .collect();
        self.bind_with_inputs(values, &tables)
    }

    /// Capture the scalar values and one snapshot per table identity.
    /// The caller may supply the snapshots in any order.
    ///
    /// # Panics
    /// Rejects missing, extra or foreign tables and invalid scalar values.
    fn bind_with_inputs(&mut self, values: [f32; N], tables: &[DiscreteArgument]) -> Scene {
        assert!(tables.is_empty(), "scene has no table inputs");
        self.bind(values)
    }
}
use crate::{
    colors::Rgba,
    render::{color::PlatformPixel, packed::PackedManifold, pixel::packed_shifts_of},
};
pub use pixelflow_core::lattice::materialize::{Automatic, Reconstruction, Sampling};

/// Compile the same color field for the lattice's backend and the platform frame.
pub trait SceneLattice {
    /// The compiled scene retains its backend between frames.
    type Program<const N: usize>: SceneProgram<N>;
    /// Compile the raw field now. For linked CPU playback use
    /// [`LinkedScene::scene`] with the result of [`CpuField::bake`].
    fn compile_scene<const N: usize>(
        &self,
        color: &Rgba,
        params: [pixelflow_core::Uniform; N],
    ) -> Result<Self::Program<N>, Box<dyn std::error::Error>> {
        self.compile_scene_with(color, params, None::<Reconstruction>)
    }

    /// Permit local bilinear reconstruction when pricing repeated frames.
    /// Parameters name all changing inputs. Other uniforms retain their
    /// defaults; one with none ([`Uniform::open`](pixelflow_core::Uniform::open))
    /// is an error here, before any frame.
    fn compile_scene_with<const N: usize>(
        &self,
        color: &Rgba,
        params: [pixelflow_core::Uniform; N],
        sampling: Option<impl Into<Sampling>>,
    ) -> Result<Self::Program<N>, Box<dyn std::error::Error>>;
}

/// A color field and the bindings and sampling contract of its scene.
pub struct SceneField<'a, const N: usize> {
    /// Original field before packing.
    pub color: &'a Rgba,
    /// Inputs in bind order.
    pub params: [pixelflow_core::Uniform; N],
    /// Optional authorization to sample at another resolution.
    pub sampling: Option<Sampling>,
}

// Once the channel layout is fixed, a packed color and a raw scalar
// both describe one output word under the same binding contract.
struct Output<const N: usize> {
    inputs: Vec<DiscreteParam>,
    words: pixelflow_ir::Kernel,
    params: [pixelflow_core::Uniform; N],
    sampling: Option<Sampling>,
}

impl<const N: usize> SceneField<'_, N> {
    fn output(&self, inputs: &[DiscreteParam]) -> Result<Output<N>, &'static str> {
        let words = cpu_scene_kernel(self.color);
        check_inputs(&words, inputs)?;
        Ok(Output {
            inputs: inputs.to_vec(),
            words,
            params: self.params,
            sampling: self.sampling,
        })
    }

    /// Compile a fixed lattice with the same table declarations as an exported scene.
    ///
    /// # Errors
    /// Rejects ambiguous or missing tables and propagates scheduling errors.
    pub fn compile_with_inputs(
        &self,
        lattice: &pixelflow_core::Lattice,
        inputs: &[DiscreteParam],
    ) -> Result<CpuScene<N>, Box<dyn std::error::Error>> {
        CpuScene::compile_output(lattice, &self.output(inputs)?, None)
    }
}

pub(super) fn check_inputs(
    kernel: &pixelflow_ir::Kernel,
    inputs: &[DiscreteParam],
) -> Result<(), &'static str> {
    let signature = kernel.link_signature();
    let slots = &signature.expanded.buffers;
    let captured = |id| kernel.buffer_data().any(|(key, _)| key == id);
    for (i, input) in inputs.iter().enumerate() {
        if inputs[..i].contains(input) {
            return Err("duplicate scene table");
        }
        if !slots.iter().any(|d| input.matches(d) && !captured(d.id)) {
            return Err("unknown or captured scene table");
        }
    }
    if slots
        .iter()
        .any(|d| !captured(d.id) && !inputs.iter().any(|p| p.matches(d)))
    {
        return Err("missing scene table");
    }
    Ok(())
}

// Every schedule binds the same way. A page is one view of the
// residual with a snapshot of its projected producers.
#[derive(Clone)]
struct Page {
    code: Manifold,
    block: pixelflow_core::UniformBlock,
    tables: Tables,
    coordinates: Option<[f32; 3]>,
}

struct Program {
    raster: Raster,
    queue: surface::Queue,
}

#[derive(Clone)]
struct Raster {
    extent: [u32; 2],
    size: [u32; 2],
    pages: Arc<[Page]>,
}

impl Program {
    fn new(extent: [u32; 2], size: [u32; 2], pages: Vec<Page>) -> Self {
        Self {
            raster: Raster {
                extent,
                size,
                pages: pages.into(),
            },
            queue: Default::default(),
        }
    }

    fn fixed(code: Manifold, tables: Tables) -> Self {
        let size = code.extent();
        let block = code.block();
        Self::new(
            size,
            size,
            vec![Page {
                code,
                block,
                tables,
                coordinates: None,
            }],
        )
    }
}

/// CPU scene compiled for the platform pixel layout.
pub struct CpuScene<const N: usize> {
    inputs: Vec<DiscreteParam>,
    schedule: super::packed::Schedule<Program>,
    params: [pixelflow_core::Uniform; N],
    pinned: Vec<(usize, u32)>,
    surface: archive::surface::Image,
}
impl SceneLattice for pixelflow_core::Lattice {
    type Program<const N: usize> = CpuScene<N>;
    fn compile_scene_with<const N: usize>(
        &self,
        color: &Rgba,
        params: [pixelflow_core::Uniform; N],
        sampling: Option<impl Into<Sampling>>,
    ) -> Result<Self::Program<N>, Box<dyn std::error::Error>> {
        CpuScene::compile(
            self,
            CpuField {
                color,
                params,
                sampling: sampling.map(Into::into),
            },
            None,
        )
    }
}

/// The authored CPU scene before placement, including its actual pixel layout.
/// Training and deployment must use the same root for the structural query.
#[must_use]
pub fn cpu_scene_kernel(color: &Rgba) -> pixelflow_ir::Kernel {
    super::packed::packed_kernel(color, packed_shifts_of::<PlatformPixel>("compile_scene"))
}

impl<const N: usize> CpuScene<N> {
    /// Compile a complete policy intervention. The supplied model controls
    /// placement, both variants and every entry emitted for those choices.
    /// This takes precedence over a configured process-wide checkpoint.
    ///
    /// # Errors
    /// Returns the same scheduling and input errors as the lattice entry.
    pub fn compile_with_search(
        lattice: &pixelflow_core::Lattice,
        field: CpuField<'_, N>,
        model: &SearchModel,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        Self::compile(lattice, field, Some(model))
    }

    fn compile(
        lattice: &pixelflow_core::Lattice,
        field: CpuField<'_, N>,
        explicit: Option<&SearchModel>,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        Self::compile_output(lattice, &field.output(&[])?, explicit)
    }

    fn compile_output(
        lattice: &pixelflow_core::Lattice,
        Output {
            words: field,
            inputs,
            params,
            sampling,
        }: &Output<N>,
        explicit: Option<&SearchModel>,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let configured = match explicit {
            None => configured_frame_model(field.term()),
            Some(_) => None,
        };
        let policy = explicit.or(configured.as_ref());
        let schedule = super::packed::Schedule::compile(
            field,
            crate::render::packed::FrameRequest {
                extent: lattice.extent,
                params,
                sampling: *sampling,
                domains: Domains::WithIndices,
                policy,
            },
            |kernel, cache, choices| -> Result<_, Box<dyn std::error::Error>> {
                let tables = match policy {
                    Some(_) => Tables::compile_with_search(kernel, choices, params),
                    None => Tables::compile(kernel, choices, params),
                };
                if std::env::var_os("PF_PATH_AUDIT").is_some() {
                    let (outputs, entries) = tables.size();
                    eprintln!("INDEX_TABLES {outputs} {entries}");
                }
                let packed =
                    PackedManifold::on_lattice(kernel, lattice, policy).with_tables(cache, &tables);
                Ok(Program::fixed(packed.program, tables))
            },
        )?;
        Ok(Self {
            schedule,
            inputs: inputs.clone(),
            params: *params,
            pinned: Vec::new(),
            surface: Default::default(),
        })
    }

    /// Use the linked raster program even when a device surface is available.
    /// The library retains its surface for subsequent schedules.
    #[doc(hidden)]
    #[must_use]
    pub fn raster_only(mut self) -> Self {
        self.surface = Default::default();
        self
    }

    /// The exact specialization predicate, if a second program was selected.
    #[must_use]
    pub fn guard(&self) -> Option<pixelflow_core::lattice::materialize::BindingGuard> {
        self.schedule.guard()
    }

    /// General pages followed by any guarded pages. Borrow each residual,
    /// index producers and binding order without sampling or selecting a frame.
    pub fn variants(&self) -> impl Iterator<Item = (&pixelflow_core::Manifold, &Tables, &[usize])> {
        self.schedule.programs().flat_map(|(program, slots)| {
            program
                .raster
                .pages
                .iter()
                .map(move |page| (&page.code, &page.tables, slots))
        })
    }
}
impl CpuScene<0> {
    /// Preserve a field's exact output word through the same scene planner as RGBA.
    /// Reading the frame as bits avoids clamping negative or high-dynamic-range values.
    ///
    /// # Errors
    /// Returns the scene compiler's placement and open-input errors.
    pub fn compile_plane_with_search(
        lattice: &pixelflow_core::Lattice,
        field: &pixelflow_ir::Kernel,
        model: &SearchModel,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        Self::compile_output(
            lattice,
            &Output {
                words: field.bits().into_kernel(),
                inputs: Vec::new(),
                params: [],
                sampling: None,
            },
            Some(model),
        )
    }
}

#[test]
fn lattice_plane_preserves_signed_words_and_centered_coordinates_through_the_tail() {
    use crate::render::Frame;
    use pixelflow_core::{Lattice, lattice::materialize::platform_frame_model};
    use pixelflow_ir::Kernel;
    let shape = [13, 9];
    let field = Kernel::x().sub(&Kernel::y().mul(&Kernel::constant(2.)));
    let mut scene =
        CpuScene::compile_plane_with_search(&Lattice::new(shape), &field, platform_frame_model())
            .unwrap();
    let mut frame = Frame::<PlatformPixel>::new(13, 9);
    for workers in [1, 2] {
        scene.bind([]).render(&mut frame, workers);
        for (i, pixel) in frame.data.iter().enumerate() {
            let x = (i % 13) as f32 + 0.5;
            let y = (i / 13) as f32 + 0.5;
            assert_eq!(f32::from_bits(pixel.0), x - 2. * y, "sample {i}");
        }
    }
}

impl<const N: usize> SceneProgram<N> for CpuScene<N> {
    fn bind(&mut self, values: [f32; N]) -> Scene {
        self.bind_with_inputs(values, &[])
    }

    fn inputs(&self) -> &[DiscreteParam] {
        &self.inputs
    }

    fn bind_with_inputs(&mut self, values: [f32; N], tables: &[DiscreteArgument]) -> Scene {
        assert_eq!(tables.len(), self.inputs.len(), "scene table count");
        let inputs: Vec<_> = self
            .inputs
            .iter()
            .map(|param| {
                tables
                    .iter()
                    .find(|arg| param.matches(&arg.binding().0))
                    .expect("missing scene table")
                    .clone()
            })
            .collect();
        for &(i, bits) in &self.pinned {
            assert_eq!(
                values[i].to_bits(),
                bits,
                "schedule argument {i} changed during execution"
            );
        }
        let (program, bindings) = self.schedule.select(&self.params, &values);
        let frame = program.bind(&self.surface, bindings, &inputs);
        super::packed::PackedFrame::from_bound(
            frame,
            packed_shifts_of::<PlatformPixel>("bound frame"),
        )
        .into()
    }
}

impl Raster {
    fn bind(&mut self, bindings: Bindings<'_>, inputs: &[DiscreteArgument]) -> Manifold {
        let values = bindings.values;
        let pages = Arc::make_mut(&mut self.pages);
        for (arg, value) in bindings.iter() {
            for page in &mut *pages {
                page.block.set(arg, value).expect("bind CPU scene uniform");
            }
        }
        let mut slots = Vec::new();
        let mut bind = |page: &mut Page| {
            let values = if let Some(coordinates) = page.coordinates {
                slots.clear();
                slots.extend(values);
                slots.extend(coordinates);
                &slots[..]
            } else {
                values
            };
            page.code
                .with_inputs(&page.tables.bind_with_inputs(values, &page.code, inputs))
                .with_uniforms(&page.block)
        };
        if let [page] = pages {
            return bind(page);
        }
        Manifold::join_pages(self.extent, self.size, pages.iter_mut().map(bind).collect())
    }
}

/// Compile a color field for CPU rendering at the frame extent.
/// The pixel type `P` determines the byte order. The driver checks
/// that the frame matches the compiled layout before writing pixels.
///
/// For repeated CPU scenes, prepare a [`SceneLibrary`] and use
/// [`LinkedScene::scene`] when the drawable changes size.
///
/// The channel kernels are sampled at **device pixel centers** of the frame
/// they are compiled for. A shader authored in some other space says so in
/// the language, by precomposing the embedding — `channel.at(&(X * s), &(Y *
/// s))` — before compiling here; there is no separate scale for anything
/// downstream to keep in step.
///
/// # Panics
///
/// Panics for a `P` with no packed RGBA form ([`Pixel::packed_shifts`]
/// returns `None`) — a grayscale or exotic format has no byte lanes to pack
/// into, and silently packing RGBA into it would be garbage.
#[must_use]
pub fn compile_packed_for<P: Pixel>(color: &Rgba, frame: [u32; 2]) -> PackedManifold {
    PackedManifold::compile(color, packed_shifts_of::<P>("compile_packed_for"), frame)
}

/// Compatibility name for existing CPU scene exporters.
pub use SceneField as CpuField;

mod archive;
pub(crate) use archive::surface;
pub use archive::{Geometry, LinkedScene, SceneLibrary, Viewport};

type Loader<const N: usize> = fn([u32; 2]) -> Result<CpuScene<N>, String>;

/// Retain the most recent viewport of a linked program across frames.
/// Changing inputs only snapshots the new arguments. A resize or a change
/// of presentation target requests a fresh schedule from the same library.
pub struct SceneSchedule<const N: usize> {
    load: Loader<N>,
    current: Mutex<Option<View<N>>>,
}

struct View<const N: usize> {
    extent: [u32; 2],
    gpu: bool,
    scene: CpuScene<N>,
}

impl<const N: usize> SceneSchedule<N> {
    /// Construct an empty cache for the supplied library entry point.
    pub const fn new(load: Loader<N>) -> Self {
        Self {
            load,
            current: Mutex::new(None),
        }
    }

    /// Create a privately owned schedule, for example for an animated view.
    ///
    /// # Errors
    /// Propagates errors from the linked library.
    pub fn open(&self, extent: [u32; 2], gpu: bool) -> Result<CpuScene<N>, String> {
        let scene = (self.load)(extent)?;
        Ok(if gpu { scene } else { scene.raster_only() })
    }

    /// Schedule on demand and bind the frame's immutable inputs.
    ///
    /// # Errors
    /// Propagates any error linking or scheduling the requested extent.
    ///
    /// # Panics
    /// Rejects poisoned state and malformed bindings as in [SceneProgram::bind_samples].
    pub fn bind(
        &self,
        extent: [u32; 2],
        gpu: bool,
        values: [f32; N],
        tables: &[Arc<Vec<f32>>],
    ) -> Result<Scene, String> {
        let mut current = self.current.lock().expect("scene schedule poisoned");
        let view = match current.as_mut() {
            Some(view) if view.extent == extent && view.gpu == gpu => view,
            _ => {
                let scene = self.open(extent, gpu)?;
                current.insert(View { extent, gpu, scene })
            }
        };
        Ok(view.scene.bind_samples(values, tables))
    }
}
