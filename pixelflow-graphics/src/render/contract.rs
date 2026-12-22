//! Binding and presentation contract shared by native and browser targets.
use super::{Pixel, scene::Scene};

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

/// CPU scene compiled for the platform pixel layout.
pub struct CpuScene<const N: usize> {
    schedule: super::packed::Schedule<(PackedManifold, pixelflow_core::UniformBlock)>,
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
        let shifts = packed_shifts_of::<PlatformPixel>("compile_scene");
        let field = super::packed::packed_kernel(color, shifts);
        let schedule = super::packed::Schedule::compile(
            &field,
            self.extent,
            &params,
            sampling,
            |kernel, cache| -> Result<_, Box<dyn std::error::Error>> {
                let program = PackedManifold::on_lattice(kernel, shifts, self).with_cache(cache);
                let block = program.block();
                Ok((program, block))
            },
        )?;
        Ok(CpuScene { schedule, params })
    }
}
impl<const N: usize> SceneProgram<N> for CpuScene<N> {
    fn bind(&mut self, values: [f32; N]) -> Scene {
        let ((program, block), args) = self.schedule.select(self.params, values);
        for (arg, value) in args {
            block.set(arg, value).expect("bind CPU scene uniform");
        }
        program.frame_with(block).into()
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
