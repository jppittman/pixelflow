//! The backend is chosen at the point that demands the field. The field
//! itself remains composable without a device, an allocation or a schedule.

use super::{Cpu, Lattice, manifold::Manifold};
use pixelflow_ir::Kernel;

/// Specialize a field once at the requested extent. Implementations retain
/// their own binding and error types and defer execution until collapse.
pub trait LatticeBackend {
    /// Storage returned by a single terminal demand.
    type Baked;
    /// Tabulate the whole expression at its default uniform values.
    fn bake(&self, kernel: &Kernel, extent: [u32; 2]) -> Self::Baked;

    /// Prepared real-valued field, including any compilation error.
    type Real;
    /// Prepared packed word field, including any compilation error.
    type Pixels;

    /// Prepare an index-sampled field.
    fn compile(&self, kernel: &Kernel, extent: [u32; 2]) -> Self::Real;
    /// Prepare a packed field for pixel-center sampling.
    fn compile_pixels(&self, kernel: &Kernel, extent: [u32; 2]) -> Self::Pixels;
}

impl<B: LatticeBackend> Lattice<B> {
    /// Demand the entire composed field at its default uniforms. CPU lattices
    /// return a discrete manifold. Metal lattices return a fallible shared plane.
    /// No intermediate fields need to be materialized.
    #[must_use]
    pub fn bake(&self, kernel: &Kernel) -> B::Baked {
        self.backend.bake(kernel, self.extent)
    }

    /// Sample a field at the same pixel centers as a rendered frame.
    /// The underlying index lattice and ordinary `bake` stay integer-valued.
    #[must_use]
    pub fn bake_pixels(&self, field: &Kernel) -> B::Baked {
        let center = Kernel::constant(super::PIXEL_CENTER);
        self.bake(&field.at(Kernel::x().add(&center), Kernel::y().add(&center)))
    }

    /// Specialize the entire field without sampling it.
    pub fn compile(&self, kernel: &Kernel) -> B::Real {
        self.backend.compile(kernel, self.extent)
    }

    /// Specialize the entire packed output without sampling it.
    pub fn compile_pixels(&self, kernel: &Kernel) -> B::Pixels {
        self.backend.compile_pixels(kernel, self.extent)
    }
}

impl LatticeBackend for Cpu {
    type Baked = super::DiscreteManifold;

    fn bake(&self, kernel: &Kernel, extent: [u32; 2]) -> Self::Baked {
        Lattice::new(extent).bake_cpu(kernel)
    }

    type Real = Manifold;
    type Pixels = Manifold;

    fn compile(&self, kernel: &Kernel, extent: [u32; 2]) -> Manifold {
        Manifold::compile(kernel, extent)
    }

    fn compile_pixels(&self, kernel: &Kernel, extent: [u32; 2]) -> Manifold {
        // The CPU binds its pixel-center origin with the requested row region.
        self.compile(kernel, extent)
    }
}

#[cfg(all(feature = "metal", target_os = "macos"))] // cfg-encapsulation: device export
pub use device::Metal;

#[cfg(all(feature = "metal", target_os = "macos"))]
mod device {
    use super::*;
    use alloc::boxed::Box;
    use pixelflow_codegen::metal::{Program, Surface};
    use pixelflow_ir::LatticeShape;

    /// Tabulate on the default Metal device.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct Metal;

    impl LatticeBackend for Metal {
        type Baked = Result<pixelflow_codegen::metal::Plane, Box<dyn core::error::Error>>;

        fn bake(&self, kernel: &Kernel, extent: [u32; 2]) -> Self::Baked {
            if extent.contains(&0) {
                return Ok(Default::default());
            }
            self.compile(kernel, extent)?.into_plane()
        }

        type Real = Result<Program<f32>, Box<dyn core::error::Error>>;
        type Pixels = Result<Program<u32>, Box<dyn core::error::Error>>;

        fn compile(&self, kernel: &Kernel, extent: [u32; 2]) -> Self::Real {
            Program::compile(kernel, LatticeShape::new(extent))
        }

        fn compile_pixels(&self, kernel: &Kernel, extent: [u32; 2]) -> Self::Pixels {
            Program::pixels(kernel, LatticeShape::new(extent))
        }
    }

    impl Lattice<Metal> {
        /// Prepare packed BGRA output for a platform-owned texture.
        pub fn compile_surface(
            &self,
            kernel: &Kernel,
        ) -> Result<Program<Surface>, Box<dyn core::error::Error>> {
            Program::bgra(kernel, self.extent)
        }
    }
}
