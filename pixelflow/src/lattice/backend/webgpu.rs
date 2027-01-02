use super::*;
use crate::codegen::webgpu::{Batch, Input, Plane, Program, Staged, Surface};
use crate::ir::LatticeShape;
use crate::{
    DiscreteArgument,
    lattice::quotient::{ProductBackend, Rates, Stages},
};
use alloc::boxed::Box;
use alloc::vec::Vec;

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

impl Placement for WebGpu {
    type Table = Evaluated;
    fn place(self, table: DiscreteManifold) -> Result<Self::Table, Error> {
        Evaluated::place(table)
    }
}

impl LatticeBackend for WebGpu {
    type Baked = Result<Evaluated, Error>;

    fn bake(&self, kernel: &Kernel, extent: [u32; 2]) -> Self::Baked {
        if extent.contains(&0) {
            return Ok(Evaluated::new(Plane::default(), extent));
        }
        if let Some(mut plan) = Lattice::new(extent).on(*self).once(kernel)? {
            return plan.collapse(&[]);
        }
        Ok(Evaluated::new(
            self.compile(kernel, extent)?.into_plane()?,
            extent,
        ))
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
    pub fn collapse(&mut self, args: &[DiscreteArgument]) -> Result<Evaluated, Error> {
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
        let plane = batch.collapse()?;
        let extent = plane.extent().ok_or("missing output extent")?;
        Ok(Evaluated::new(plane, extent))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::samples::check_samples;
    use crate::{DiscreteManifold, DiscreteParam, Kernel as K, Uniform};
    use alloc::{sync::Arc, vec};

    #[test]
    fn evaluated_placement_round_trip() {
        let grid = Lattice::index2(37, 3);
        let source = K::x().add(&K::y().mul(&K::constant(37.)));
        let a = grid.bake(&source);
        let b = a.on(WebGpu).unwrap();
        let shared = b.buffer().as_ptr();
        let c = b.on(Cpu).unwrap();
        assert_eq!(c.buffer().as_ptr(), shared);
        check_samples(c.buffer(), grid.bake(&source).buffer());
        let back = c.clone().on(WebGpu).unwrap();
        assert_eq!(back.buffer().as_ptr(), shared);
        let device = grid.on(WebGpu).bake(&source).unwrap();
        let ptr = device.buffer().as_ptr();
        let host = device.on(Cpu).unwrap();
        assert_eq!(host.buffer().as_ptr(), ptr);
        check_samples(host.buffer(), c.buffer());
        let twice = host.kernel().add(&host.clone().kernel());
        check_samples(
            grid.bake(&twice).buffer(),
            grid.bake(&source.add(&source)).buffer(),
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

impl crate::Manifold {
    /// Compiled Wasm modules prepared up front for AudioWorklet registration.
    pub fn wasm_modules(&self) -> impl Iterator<Item = (usize, &[u8])> {
        self.resident_entries().map(|entry| entry.module())
    }
}
