//! The backend is chosen at the point that demands the field. The field
//! itself remains composable without a device, an allocation or a schedule.

use super::{Cpu, DiscreteManifold, Lattice};
use crate::ir::Kernel;
use alloc::{boxed::Box, sync::Arc};

/// Destination for an already evaluated lattice. No kernel is required.
pub trait Placement: LatticeBackend {
    /// The destination's completed scalar table.
    type Table;
    /// Preserve the sample bits and both dimensions.
    fn place(self, table: DiscreteManifold) -> Result<Self::Table, Box<dyn core::error::Error>>;
}

impl Placement for Cpu {
    type Table = DiscreteManifold;
    fn place(self, table: DiscreteManifold) -> Result<Self::Table, Box<dyn core::error::Error>> {
        Ok(table)
    }
}

#[cfg(all(feature = "metal", target_os = "macos"))]
use crate::lattice::backend::metal::device::Plane;
#[cfg(target_arch = "wasm32")]
use crate::lattice::backend::webgpu::device::Plane;

#[cfg(any(all(feature = "metal", target_os = "macos"), target_arch = "wasm32"))]
mod device {
    extern crate std;
    use super::*;
    use std::sync::OnceLock;

    #[derive(Clone)]
    pub(crate) enum Buffer {
        Host(Arc<[f32]>),
        Device(Arc<Evaluated>),
    }

    impl core::fmt::Debug for Buffer {
        fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
            self.samples().fmt(f)
        }
    }

    impl Buffer {
        pub(crate) fn samples(&self) -> &[f32] {
            match self {
                Self::Host(values) => values,
                Self::Device(device) => device.buffer(),
            }
        }
        pub(crate) fn capture(&self) -> Arc<[f32]> {
            match self {
                Self::Host(a) => Arc::clone(a),
                Self::Device(d) => Arc::clone(d.capture.get_or_init(|| Arc::from(d.buffer()))),
            }
        }
    }

    /// An immutable device result. Placement moves ownership of the plane.
    #[derive(Clone)]
    pub struct Evaluated {
        plane: Arc<Plane>,
        extent: [u32; 2],
        // Closed kernels merge captures by pointer identity.
        capture: OnceLock<Arc<[f32]>>,
    }

    impl Evaluated {
        /// The requested lattice dimensions, even when one axis is empty.
        #[must_use]
        pub fn extent(&self) -> [u32; 2] {
            self.extent
        }

        /// Borrow the samples in row-major order. May synchronize with the device.
        #[must_use]
        pub fn buffer(&self) -> &[f32] {
            self.plane().buffer()
        }

        pub(super) fn plane(&self) -> &Plane {
            &self.plane
        }

        pub(crate) fn new(plane: Plane, extent: [u32; 2]) -> Self {
            Self {
                plane: Arc::new(plane),
                extent,
                capture: OnceLock::new(),
            }
        }

        pub(super) fn place(table: DiscreteManifold) -> Result<Self, Box<dyn core::error::Error>> {
            let extent = [
                u32::try_from(table.width())?,
                u32::try_from(table.height())?,
            ];
            match table.buffer {
                Buffer::Device(d) => Ok(Arc::unwrap_or_clone(d)),
                Buffer::Host(values) => {
                    let plane = Plane::from_cpu(extent, |dst| dst.copy_from_slice(&values))?;
                    Ok(Self::new(plane, extent))
                }
            }
        }

        pub(super) fn into_table(self) -> DiscreteManifold {
            let [width, height] = self.extent.map(|x| x as usize);
            DiscreteManifold {
                width,
                height,
                id: crate::ir::arena::BufferIdentity::mint(),
                buffer: Buffer::Device(Arc::new(self)),
            }
        }

        /// Move this evaluated table to a destination without replaying its producer.
        pub fn on<B: Placement>(self, target: B) -> Result<B::Table, Box<dyn core::error::Error>> {
            self.into_table().on(target)
        }
    }
}
#[cfg(any(all(feature = "metal", target_os = "macos"), target_arch = "wasm32"))]
pub(super) use device::Buffer;
#[cfg(any(all(feature = "metal", target_os = "macos"), target_arch = "wasm32"))]
pub use device::Evaluated;

#[cfg(not(any(all(feature = "metal", target_os = "macos"), target_arch = "wasm32")))]
mod host {
    use super::*;
    #[derive(Clone, Debug)]
    pub(crate) enum Buffer {
        Host(Arc<[f32]>),
    }
    impl Buffer {
        pub(crate) fn samples(&self) -> &[f32] {
            let Self::Host(values) = self;
            values
        }
        pub(crate) fn capture(&self) -> Arc<[f32]> {
            let Self::Host(values) = self;
            Arc::clone(values)
        }
    }
}
#[cfg(not(any(all(feature = "metal", target_os = "macos"), target_arch = "wasm32")))]
pub(super) use host::Buffer;

/// Execution storage stays inside the lattice implementation.
pub trait Storage: Sized {
    fn prepare_word(&self, kernel: &Kernel, extent: [u32; 2]) -> WordResult<crate::Manifold<Self>>
    where
        Self: LatticeBackend;
    fn bake_words(&self, kernel: &Kernel, extent: [u32; 2]) -> WordResult<Self::Words>
    where
        Self: LatticeBackend,
    {
        Self::words(self.prepare_word(kernel, extent)?)
    }
    type Words;
    fn words(field: crate::Manifold<Self>) -> WordResult<Self::Words>
    where
        Self: LatticeBackend;
    type State<T>;
    fn rebound<T>(state: &mut Self::State<T>);
}

/// Specialize a field once at the requested extent. Implementations retain
/// their own binding and error types and defer execution until collapse.
pub trait LatticeBackend: Storage {
    /// Storage returned by a single terminal demand.
    type Baked;
    /// Tabulate the whole expression at its default uniform values.
    fn bake(&self, kernel: &Kernel, extent: [u32; 2]) -> Self::Baked;

    /// Prepared real-valued field, including any compilation error.
    type Real;

    /// Prepare an index-sampled field.
    fn real(&self, kernel: &Kernel, extent: [u32; 2]) -> Self::Real;
}

use crate::ir::kernel::{KernelData, Output, Real, Word};
type Expression = alloc::sync::Arc<KernelData>;

/// Private backend lowering. Applications supply a typed Kernel to the lattice.
pub trait Lower<R, D>: Sized {
    type Program;
    type Table;
    fn lower(grid: &Lattice<Self>, body: &D) -> Self::Program;
    fn evaluate(grid: &Lattice<Self>, body: &D) -> Self::Table;
}

impl<B: LatticeBackend> Lower<Real, Expression> for B {
    type Program = B::Real;
    type Table = B::Baked;
    fn lower(grid: &Lattice<Self>, body: &Expression) -> Self::Program {
        grid.backend
            .real(&Kernel::from_body(body.clone()), grid.extent)
    }
    fn evaluate(grid: &Lattice<Self>, body: &Expression) -> Self::Table {
        grid.backend
            .bake(&Kernel::from_body(body.clone()), grid.extent)
    }
}

/// Exclusive CPU storage for a rectangular restriction.
pub struct Borrowed<'a, T = f32> {
    range: crate::IndexRange,
    words: &'a mut [T],
}

/// Execute a prepared demand.
pub trait Collapse<B = crate::Cpu> {
    /// The table with this demand's result shape.
    type Table;
    /// Run this demand over the given lattice.
    fn collapse_on(&self, grid: Lattice<B>) -> Self::Table;
}

impl<B> Lattice<B> {
    /// Demand the entire composed field at its default uniforms. CPU lattices
    /// return a discrete manifold. Metal lattices return a fallible shared plane.
    /// No intermediate fields need to be materialized.
    #[must_use]
    pub fn bake<T: Output, D>(&self, kernel: &Kernel<T, 2, D>) -> B::Table
    where
        B: Lower<T::Algebra, D>,
    {
        B::evaluate(self, &kernel.inner)
    }

    /// Compile the composed kernel for this lattice's backend.
    pub fn compile<T: Output, D>(&self, kernel: &Kernel<T, 2, D>) -> B::Program
    where
        B: Lower<T::Algebra, D>,
    {
        B::lower(self, &kernel.inner)
    }
}

impl<B: LatticeBackend> Lattice<B> {
    /// Sample a field at the same pixel centers as a rendered frame.
    /// The underlying index lattice and ordinary `bake` stay integer-valued.
    #[must_use]
    pub fn bake_pixels(&self, field: &Kernel) -> B::Baked {
        self.bake(&sample_centers(field))
    }
}

type WordResult<T> = Result<T, Box<dyn core::error::Error>>;

impl<B: LatticeBackend> Lower<Word, Expression> for B {
    type Program = WordResult<crate::Manifold<B>>;
    type Table = WordResult<B::Words>;

    fn lower(grid: &Lattice<B>, body: &Expression) -> Self::Program {
        if grid.extent.contains(&0) {
            return Err("empty word lattice".into());
        }
        grid.backend
            .prepare_word(&Kernel::from_body(body.clone()), grid.extent)
    }

    fn evaluate(grid: &Lattice<B>, body: &Expression) -> Self::Table {
        if grid.extent.contains(&0) {
            return Err("empty word lattice".into());
        }
        grid.backend
            .bake_words(&Kernel::from_body(body.clone()), grid.extent)
    }
}

pub(crate) fn sample_centers(field: &Kernel) -> Kernel {
    let center = Kernel::constant(super::PIXEL_CENTER);
    field.at([Kernel::x().add(&center), Kernel::y().add(&center)])
}

mod cpu;
pub(crate) use cpu::Sample;
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
mod cpu_native;
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
use cpu_native::PRODUCT_RATES;
#[cfg(target_arch = "wasm32")]
mod cpu_wasi;
#[cfg(target_arch = "wasm32")]
use cpu_wasi::PRODUCT_RATES;
#[cfg(all(feature = "metal", target_os = "macos"))]
pub(crate) mod metal;
#[cfg(all(feature = "metal", target_os = "macos"))]
pub use metal::Metal;
#[cfg(target_arch = "wasm32")]
pub(crate) mod webgpu;
#[cfg(target_arch = "wasm32")]
pub use webgpu::WebGpu;

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn evaluated_cpu_placement_preserves_bits_and_shape() {
        let a = DiscreteManifold::new(alloc::vec![f32::from_bits(0x7fc12345), -0.], 1, 2);
        let ptr = a.buffer().as_ptr();
        let b = a.on(Cpu).unwrap();
        assert_eq!(b.buffer().as_ptr(), ptr);
        assert_eq!((b.width(), b.height()), (1, 2));
        assert_eq!(b.buffer()[0].to_bits(), 0x7fc12345);
        assert_eq!(b.buffer()[1].to_bits(), 0x80000000);
    }
}

/// Device comparison entry point for the opt-in schedule benchmarks.
#[cfg(all(feature = "metal", feature = "schedule-experiment"))]
pub mod metal_bench {
    /// Fixed workload and randomization shared by all arms in a comparison.
    #[derive(Clone, Copy)]
    pub struct Trial<'a> {
        /// Expression compiled in each arm.
        pub kernel: &'a crate::ir::Kernel,
        /// Common output domain.
        pub shape: crate::ir::bounds::Axes,
        /// Reproducible interleave order.
        pub seed: u64,
        /// Number of timed rounds.
        pub rounds: usize,
    }

    /// Timed GPU comparisons at fixed input, with the incumbent first.
    pub struct RunPair {
        /// GPU nanoseconds per output. Empty when both schedules coincide.
        pub samples: [Vec<f64>; 2],
        /// The same tile and run height on the same kernel.
        pub identical: bool,
        /// Number of unequal packed words across the full output grid.
        pub changed_outputs: usize,
    }

    /// Programs compiled from a single Metal kernel and each trial's full model.
    pub struct ScheduleBatch<const N: usize> {
        /// First identical MSL program and dispatch on this input.
        pub ids: [usize; N],
        /// GPU nanoseconds per output, empty for a cancelled comparison.
        pub samples: [Vec<f64>; N],
        /// Number of unequal packed words relative to the first program.
        pub changed: [usize; N],
    }

    #[cfg(target_os = "macos")] // cfg-encapsulation: native benchmark entry
    use crate::lattice::backend::metal::device;

    #[cfg(not(target_os = "macos"))] // cfg-encapsulation: unsupported benchmark target
    mod device {
        use crate::ir::{Kernel, bounds};
        use crate::search::egraph::decision::SearchModel;

        /// Report missing device support when a benchmark explicitly requests Metal.
        pub fn compare_pixels(
            _name: &str,
            _kernel: &Kernel,
            _shape: bounds::Axes,
        ) -> Result<(), Box<dyn std::error::Error>> {
            Err("the Metal schedule benchmark requires macOS".into())
        }

        /// Report missing device support when a benchmark explicitly requests Metal.
        pub fn profile_schedules<const N: usize>(
            _trial: super::Trial<'_>,
            _models: [&SearchModel; N],
            _cancel: impl FnOnce([usize; N]) -> bool,
        ) -> Result<super::ScheduleBatch<N>, Box<dyn std::error::Error>> {
            Err("the Metal schedule benchmark requires macOS".into())
        }

        /// Report missing device support when a benchmark explicitly requests Metal.
        pub fn profile_runs(
            _trial: super::Trial<'_>,
            _models: [&SearchModel; 2],
        ) -> Result<super::RunPair, Box<dyn std::error::Error>> {
            Err("the Metal schedule benchmark requires macOS".into())
        }
    }

    pub use device::{compare_pixels, profile_runs, profile_schedules};
}
