//! Binding and presentation contract shared by native and browser targets.
use super::{Pixel, scene::Scene};
use pixelflow_core::lattice::materialize::{Domains, SearchModel, Tables, configured_frame_model};

/// Rebind a compiled scene without changing its lattice.
pub trait SceneProgram<const N: usize> {
    /// Capture the input values for one queued frame.
    ///
    /// # Panics
    ///
    /// Panics on a value its input does not take, NaN and the infinities
    /// among them.
    fn bind(&mut self, values: [f32; N]) -> Scene;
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
    /// Specialize once per drawable extent.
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
pub struct CpuField<'a, const N: usize> {
    /// Original field before packing.
    pub color: &'a Rgba,
    /// Inputs in bind order.
    pub params: [pixelflow_core::Uniform; N],
    /// Optional authorization to sample at another resolution.
    pub sampling: Option<Sampling>,
}

/// CPU scene compiled for the platform pixel layout.
pub struct CpuScene<const N: usize> {
    schedule: super::packed::Schedule<(PackedManifold, pixelflow_core::UniformBlock, Tables)>,
    params: [pixelflow_core::Uniform; N],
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
        CpuField {
            color,
            params,
            sampling,
        }: CpuField<'_, N>,
        explicit: Option<&SearchModel>,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let field = cpu_scene_kernel(color);
        let configured = match explicit {
            None => configured_frame_model(field.term()),
            Some(_) => None,
        };
        let policy = explicit.or(configured.as_ref());
        let schedule = super::packed::Schedule::compile(
            &field,
            crate::render::packed::FrameRequest {
                extent: lattice.extent,
                params: &params,
                sampling,
                domains: Domains::WithIndices,
                policy,
            },
            |kernel, cache, choices| -> Result<_, Box<dyn std::error::Error>> {
                let tables = match policy {
                    Some(_) => Tables::compile_with_search(kernel, choices, &params),
                    None => Tables::compile(kernel, choices, &params),
                };
                if std::env::var_os("PF_PATH_AUDIT").is_some() {
                    let (outputs, entries) = tables.size();
                    eprintln!("INDEX_TABLES {outputs} {entries}");
                }
                let program =
                    PackedManifold::on_lattice(kernel, lattice, policy).with_tables(cache, &tables);
                let block = program.block();
                Ok((program, block, tables))
            },
        )?;
        Ok(Self { schedule, params })
    }

    /// The exact specialization predicate, if a second program was selected.
    #[must_use]
    pub fn guard(&self) -> Option<pixelflow_core::lattice::materialize::BindingGuard> {
        self.schedule.guard()
    }

    /// General program followed by any guarded program. Borrow the residual,
    /// index producers and binding order without sampling or selecting a frame.
    pub fn variants(&self) -> impl Iterator<Item = (&pixelflow_core::Manifold, &Tables, &[usize])> {
        self.schedule
            .programs()
            .map(|((packed, _, tables), slots)| (packed.program(), tables, slots))
    }
}
impl<const N: usize> SceneProgram<N> for CpuScene<N> {
    fn bind(&mut self, values: [f32; N]) -> Scene {
        let ((program, block, tables), args) = self.schedule.select(self.params, values);
        for (arg, value) in args {
            block.set(arg, value).expect("bind CPU scene uniform");
        }
        program
            .frame_with_inputs(&tables.bind(&values), block)
            .into()
    }
}

/// Compile a color field for CPU rendering at the frame extent.
/// The pixel type `P` determines the byte order. The driver checks
/// that the frame matches the compiled layout before writing pixels.
///
/// For repeated scenes that can reuse static fields, see
/// [`SceneLattice::compile_scene`].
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

mod archive;
pub use archive::SceneLibrary;
