use super::*;
use crate::{
    DiscreteArgument,
    lattice::quotient::{ProductBackend, Rates, Stages},
};
use alloc::boxed::Box;
use alloc::vec::Vec;
use pixelflow_codegen::webgpu::{Batch, Input, Plane, Program, Staged, Surface};
use pixelflow_ir::LatticeShape;

type Error = Box<dyn core::error::Error>;

/// Tabulate on the default browser WebGPU device.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WebGpu;

impl crate::lattice::quotient::BakeProduct for WebGpu {
    fn bake_product(
        plan: Result<crate::lattice::quotient::Stages<Self::Program>, Self::Error>,
    ) -> Self::Baked {
        plan?.collapse(&[])
    }
}

impl LatticeBackend for WebGpu {
    type Baked = Result<Plane, Error>;

    fn bake(&self, kernel: &Kernel, extent: [u32; 2]) -> Self::Baked {
        if extent.contains(&0) {
            return Ok(Default::default());
        }
        if let Some(mut plan) = Lattice::new(extent).on(*self).once(kernel)? {
            return plan.collapse(&[]);
        }
        self.compile(kernel, extent)?.into_plane()
    }

    type Real = Result<Program<f32>, Error>;
    type Pixels = Result<Program<u32>, Error>;

    fn compile(&self, kernel: &Kernel, extent: [u32; 2]) -> Self::Real {
        Program::compile(kernel, LatticeShape::new(extent))
    }

    fn compile_pixels(&self, kernel: &Kernel, extent: [u32; 2]) -> Self::Pixels {
        Program::pixels(kernel, LatticeShape::new(extent))
    }
}

impl sealed::Stable for Plane {}

impl LatticeTable for Plane {
    fn buffer(&self) -> &[f32] {
        self.buffer()
    }
    fn extent(&self) -> Option<[u32; 2]> {
        self.extent()
    }
}

impl Collapse<WebGpu> for crate::Manifold {
    type Table = Result<Plane, Error>;

    fn collapse_on(&self, grid: Lattice<WebGpu>) -> Self::Table {
        Plane::from_cpu(grid.extent, |samples| {
            let [w, h] = grid.extent.map(|x| x as usize);
            Lattice::from_buffer(crate::IndexRange::new(0, 0, w, h), samples).collapse(self);
        })
    }
}

impl Lattice<WebGpu> {
    /// Prepare packed RGBA output for a browser-owned WebGPU canvas surface.
    pub fn compile_surface(&self, kernel: &Kernel) -> Result<Program<Surface>, Error> {
        Program::rgba(kernel, self.extent)
    }
}

impl ProductBackend for WebGpu {
    type Program = Staged;
    type Error = Error;
    // Cold and prepared measurements in docs/results/2026-12-17-product-webgpu.md.
    const RATES: Rates = Rates {
        setup: 1_300_000_000,
        expansion: 0,
        launch: 5_000_000,
        occupancy: 32_768,
        digit: 1,
        index: 10,
        group: 1,
    };
    fn stage(&self, kernel: &Kernel, extent: [u32; 2]) -> Result<Staged, Error> {
        Staged::compile(kernel, LatticeShape::new(extent))
    }
}

impl Stages<Staged> {
    /// Submit all fields together. Only the demanded result leaves the device.
    pub fn collapse(&mut self, args: &[DiscreteArgument]) -> Result<Plane, Error> {
        let external: Vec<_> = args
            .iter()
            .map(|arg| {
                let (decl, data) = arg.binding();
                (decl, Input::Samples(data))
            })
            .collect();
        let mut batch = Batch::default();
        self.layout
            .pull(self.programs.iter_mut(), |program, stage, slots| {
                let inputs = stage.bindings(slots, &external, |&p| p);
                Ok::<_, Error>((stage.output.declaration(), batch.push(program, &inputs)?))
            })?;
        batch.collapse()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DiscreteManifold, DiscreteParam, Kernel as K, Uniform};
    use alloc::{sync::Arc, vec};

    #[test]
    fn cpu_stage_round_trip_retains_the_readback() {
        let cpu = Lattice::index2(37, 3);
        let gpu = cpu.on(WebGpu);
        let param = DiscreteParam::new(cpu.extent);
        let field = param.nearest().at(K::x(), K::y()).add(&K::constant(1.));
        let source = K::x().add(&K::y().mul(&K::constant(37.)));
        let input = gpu.collapse(&cpu.compile(&source)).unwrap();
        let mut stage = gpu.compile_stage(&field).unwrap();
        let output = stage.collapse(&[(param.declaration(), &input)]).unwrap();
        let address = output.buffer().as_ptr();
        let arg = param.snapshot_from(output).unwrap();
        assert_eq!(arg.binding().1.as_ptr(), address);
        let reader = cpu.compile(&field).with_inputs(&[arg]);
        assert_eq!(
            cpu.collapse(&reader).buffer(),
            cpu.bake(&source.add(&K::constant(2.))).buffer()
        );
    }

    #[test]
    fn staged_inputs_follow_identity_and_preserve_earlier_outputs() {
        let n = 65_537;
        let grid = Lattice::index(n).on(WebGpu);
        let [p, q] = [(); 2].map(|()| DiscreteParam::new([n as u32, 1]));
        let scale = DiscreteManifold::new(vec![2.; n], n, 1).kernel();
        let z = K::constant(0.);
        let v = p
            .nearest()
            .mul(&scale)
            .add(&q.nearest())
            .add(&Uniform::new(3.5).kernel());
        let k = K::sum_over(n as u32, |i| i.le(&K::x()).select(v.at(i, &z), &z));
        assert!(grid.compile(&k).is_err());
        let mut plan = grid.prepare_product(&k).unwrap().expect("ordered product");
        assert!(plan.radices().len() > 1);
        let offset = q.snapshot(Arc::new(vec![-3.5; n]));
        assert!(plan.collapse(&[]).is_err());
        assert!(plan.collapse(&[offset.clone(), offset.clone()]).is_err());
        let one = p.snapshot(Arc::new(vec![1.; n]));
        let two = p.snapshot(Arc::new(vec![2.; n]));
        let first = plan.collapse(&[offset.clone(), one]).unwrap();
        let second = plan.collapse(&[two, offset]).unwrap();
        drop(plan);
        for j in 0..n {
            assert_eq!(first.buffer()[j], (2 * (j + 1)) as f32);
            assert_eq!(second.buffer()[j], (4 * (j + 1)) as f32);
        }
    }
}
