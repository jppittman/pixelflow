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
