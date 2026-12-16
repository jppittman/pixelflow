//! The backend is chosen at the point that demands the field. The field
//! itself remains composable without a device, an allocation or a schedule.

use super::Lattice;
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

/// A result shape that a backend can prepare and tabulate.
/// Projecting a record to a scalar keeps the backend's existing ABI.
pub trait LatticeKernel<B: LatticeBackend> {
    /// Prepared demand, including backend-specific errors.
    type Program;
    /// Tabulation, including backend-specific errors.
    type Table;
    /// Prepare this demand without running it.
    fn prepare(&self, grid: &Lattice<B>) -> Self::Program;
    /// Tabulate at the default bindings.
    fn tabulate(&self, grid: &Lattice<B>) -> Self::Table;
}

impl<B: LatticeBackend> LatticeKernel<B> for Kernel {
    type Program = B::Real;
    type Table = B::Baked;

    fn prepare(&self, grid: &Lattice<B>) -> Self::Program {
        grid.backend.compile(self, grid.extent)
    }

    fn tabulate(&self, grid: &Lattice<B>) -> Self::Table {
        grid.backend.bake(self, grid.extent)
    }
}

/// A prepared CPU demand with its arguments supplied.
pub trait Collapse {
    /// The table with this demand's result shape.
    type Table;
    /// Run this demand over the given lattice.
    fn collapse_on(&self, grid: &Lattice) -> Self::Table;
}

impl<B: LatticeBackend> Lattice<B> {
    /// Demand the entire composed field at its default uniforms. CPU lattices
    /// return a discrete manifold. Metal lattices return a fallible shared plane.
    /// No intermediate fields need to be materialized.
    #[must_use]
    pub fn bake<K: LatticeKernel<B>>(&self, kernel: &K) -> K::Table {
        kernel.tabulate(self)
    }

    /// Sample a field at the same pixel centers as a rendered frame.
    /// The underlying index lattice and ordinary `bake` stay integer-valued.
    #[must_use]
    pub fn bake_pixels(&self, field: &Kernel) -> B::Baked {
        let center = Kernel::constant(super::PIXEL_CENTER);
        self.bake(&field.at(Kernel::x().add(&center), Kernel::y().add(&center)))
    }

    /// Specialize the entire field without sampling it.
    pub fn compile<K: LatticeKernel<B>>(&self, kernel: &K) -> K::Program {
        kernel.prepare(self)
    }

    /// Specialize the entire packed output without sampling it.
    pub fn compile_pixels(&self, kernel: &Kernel) -> B::Pixels {
        self.backend.compile_pixels(kernel, self.extent)
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
mod cpu;
#[cfg(all(feature = "metal", target_os = "macos"))]
mod metal;
#[cfg(all(feature = "metal", target_os = "macos"))]
pub use metal::Metal;

mod wasm;
pub use wasm::LinkedLine;

/// A prepared, index-sampled row. Preparation and linking precede the pull.
pub trait SampleLine {
    /// Fill exactly one row at the requested sample indices.
    fn collapse_into(&mut self, range: crate::IndexRange, out: &mut [f32]);
}
