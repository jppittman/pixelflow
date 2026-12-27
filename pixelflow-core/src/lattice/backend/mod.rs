//! The backend is chosen at the point that demands the field. The field
//! itself remains composable without a device, an allocation or a schedule.

use super::Lattice;
use crate::{DiscreteArgument, DiscreteParam};
use alloc::{sync::Arc, vec::Vec};
use pixelflow_ir::Kernel;

/// Retain the exact allocation read by a native discrete argument.
#[derive(Clone)]
pub(super) enum Samples {
    Host(Arc<Vec<f32>>),
    Shared(Arc<dyn LatticeTable>),
}

impl Samples {
    pub(super) fn as_slice(&self) -> &[f32] {
        match self {
            Self::Host(v) => v,
            Self::Shared(plane) => plane.buffer(),
        }
    }

    pub(super) fn into_cpu_output(self) -> Vec<f32> {
        match self {
            Self::Host(v) => Arc::into_inner(v).expect("root retained by another stage"),
            Self::Shared(_) => unreachable!("CPU product outputs are host allocations"),
        }
    }
}

impl DiscreteParam {
    /// Bind a completed lattice to a CPU input. The producer owns any device
    /// readback. Binding retains the resulting allocation, with no extra copy.
    ///
    /// # Errors
    /// Rejects a different extent, even with an equal sample count.
    pub fn snapshot_from<T>(self, table: T) -> Result<DiscreteArgument, &'static str>
    where
        T: LatticeTable,
    {
        if table.extent() != Some(self.extent()) {
            return Err("wrong lattice snapshot extent");
        }
        Ok(DiscreteArgument::from_samples(
            self,
            Samples::Shared(Arc::new(table)),
        ))
    }
}

// Native code retains sample addresses. Only tables with stable, immutable
// storage for the entire lifetime of the owner may implement this contract.
mod sealed {
    pub trait Stable {}
}

/// Immutable row-major samples at a backend boundary.
pub trait LatticeTable:
    sealed::Stable + Send + Sync + core::panic::RefUnwindSafe + 'static
{
    /// Borrow the same allocation for the lifetime of this snapshot.
    fn buffer(&self) -> &[f32];
    /// Dimensions of a nonempty table.
    fn extent(&self) -> Option<[u32; 2]>;
}

impl sealed::Stable for super::DiscreteManifold {}

impl LatticeTable for super::DiscreteManifold {
    fn buffer(&self) -> &[f32] {
        self.buffer()
    }
    fn extent(&self) -> Option<[u32; 2]> {
        if self.buffer().is_empty() {
            return None;
        }
        Some([
            self.width().try_into().ok()?,
            self.height().try_into().ok()?,
        ])
    }
}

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

/// Exclusive CPU storage for a rectangular restriction of the index domain.
pub struct Borrowed<'a> {
    origin: [usize; 2],
    words: &'a mut [f32],
}

/// A prepared CPU demand with its arguments supplied.
pub trait Collapse<B = crate::Cpu> {
    /// The table with this demand's result shape.
    type Table;
    /// Run this demand over the given lattice.
    fn collapse_on(&self, grid: Lattice<B>) -> Self::Table;
}

impl<B: super::quotient::ProductBackend> Lattice<B> {
    /// Compile one field with open input parameters for this backend.
    pub fn compile_stage(&self, kernel: &Kernel) -> Result<B::Program, B::Error> {
        self.backend.stage(kernel, self.extent)
    }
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

mod cpu;
#[cfg(all(feature = "metal", target_os = "macos"))]
mod metal;
#[cfg(all(feature = "metal", target_os = "macos"))]
pub use metal::Metal;
#[cfg(target_arch = "wasm32")]
mod webgpu;
#[cfg(target_arch = "wasm32")]
pub use webgpu::WebGpu;

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn snapshot_from_retains_storage_and_checks_both_axes() {
        let cpu = Lattice::index2(7, 3);
        let table = cpu.bake(&Kernel::x());
        let address = table.buffer().as_ptr();
        let p = DiscreteParam::new(cpu.extent);
        assert!(
            DiscreteParam::new([3, 7])
                .snapshot_from(table.clone())
                .is_err()
        );
        let arg = p.snapshot_from(table).unwrap();
        assert_eq!(address, arg.binding().1.as_ptr());
        let reader = cpu.compile(&p.nearest()).with_inputs(&[arg]);
        assert_eq!(
            cpu.collapse(&reader).buffer(),
            cpu.bake(&Kernel::x()).buffer()
        );
    }
}
