use super::*;
use crate::{
    DiscreteParam, IndexRange, Manifold,
    lattice::quotient::{ProductBackend, Rates, Stages},
};
use alloc::boxed::Box;
use alloc::vec::Vec;
use pixelflow_codegen::metal::{Plane, Program, Staged, Surface};
use pixelflow_ir::LatticeShape;

type Error = Box<dyn core::error::Error>;

/// Tabulate on the default Metal device.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Metal;

impl crate::lattice::quotient::BakeProduct for Metal {
    fn bake_product(
        plan: Result<crate::lattice::quotient::Stages<Self::Program>, Self::Error>,
    ) -> Self::Baked {
        plan?.collapse(&[])
    }
}

impl LatticeBackend for Metal {
    type Baked = Result<pixelflow_codegen::metal::Plane, Box<dyn core::error::Error>>;

    fn bake(&self, kernel: &Kernel, extent: [u32; 2]) -> Self::Baked {
        if extent.contains(&0) {
            return Ok(Default::default());
        }
        if let Some(mut plan) = Lattice::new(extent).on(*self).once(kernel)? {
            return plan.collapse(&[]);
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

/// A compiled CPU producer can write directly to its Metal consumer's storage.
impl Collapse<Metal> for Manifold {
    type Table = Result<Plane, Error>;

    fn collapse_on(&self, grid: Lattice<Metal>) -> Self::Table {
        Plane::from_cpu(grid.extent, |samples| {
            let [w, h] = grid.extent.map(|x| x as usize);
            Lattice::from_buffer(IndexRange::new(0, 0, w, h), samples).collapse(self);
        })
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

impl Lattice<Metal> {
    /// Prepare packed BGRA output for a platform-owned texture.
    pub fn compile_surface(
        &self,
        kernel: &Kernel,
    ) -> Result<Program<Surface>, Box<dyn core::error::Error>> {
        Program::bgra(kernel, self.extent)
    }
}

impl ProductBackend for Metal {
    type Program = Staged;
    type Error = Error;
    const RATES: Rates = Rates {
        setup: 9_000_000_000,
        expansion: 0,
        launch: 70_000_000,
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
    /// Supply fresh immutable planes. No intermediate is read on the CPU.
    pub fn collapse(&mut self, args: &[(DiscreteParam, &Plane)]) -> Result<Plane, Error> {
        let (_, result) = self.layout.pull(
            self.programs.iter_mut(),
            |program, stage, slots: &[(DiscreteParam, Plane)]| {
                let buffers = stage.bindings(slots, args, |(param, plane)| (*param, plane));
                let inputs: Vec<_> = buffers.iter().map(|(p, v)| (p.declaration(), *v)).collect();
                let output = program.collapse(&inputs)?;
                Ok::<_, Error>((stage.output, output))
            },
        )?;
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Kernel as K, lattice::quotient::ProductCost};

    #[test]
    fn shared_plane_empty_and_oversize_require_no_device() {
        assert!(Plane::from_cpu([u32::MAX, 2], |_| panic!()).is_err());
        let empty = Plane::from_cpu([0, 4], |samples| assert!(samples.is_empty())).unwrap();
        assert!(DiscreteParam::new([1, 1]).snapshot_from(empty).is_err());
    }

    #[test]
    fn shared_plane_round_trip_preserves_addresses_and_snapshots() {
        let cpu = Lattice::index2(37, 3);
        let gpu = cpu.on(Metal);
        let param = DiscreteParam::new(cpu.extent);
        let field = param.nearest().at(K::x(), K::y()).add(&K::constant(1.));
        let source = K::x().add(&K::y().mul(&K::constant(37.)));
        let first = gpu.collapse(&cpu.compile(&source)).unwrap();
        let mut stage = gpu.compile_stage(&field).unwrap();
        let output = stage.collapse(&[(param.declaration(), &first)]).unwrap();
        drop(first);
        let address = output.buffer().as_ptr();
        let arg = param.snapshot_from(output).unwrap();
        assert_eq!(arg.binding().1.as_ptr(), address);
        let bound = cpu.compile(&field).with_inputs(&[arg]);
        let mut writer_address = core::ptr::null();
        let second = Plane::from_cpu(cpu.extent, |samples| {
            writer_address = samples.as_ptr();
            samples.fill(7.);
        })
        .unwrap();
        assert_eq!(second.buffer().as_ptr(), writer_address);
        let other = stage.collapse(&[(param.declaration(), &second)]).unwrap();
        drop(stage);
        assert!(DiscreteParam::new([3, 37]).snapshot_from(other).is_err());
        assert_eq!(
            cpu.collapse(&bound).buffer(),
            cpu.bake(&source.add(&K::constant(2.))).buffer()
        );
    }

    #[test]
    fn metal_reuses_stages_and_keeps_previous_snapshots() {
        let n = 67;
        let grid = Lattice::index(n).on(Metal);
        let p = DiscreteParam::new([n as u32, 1]);
        let zero = K::constant(0.);
        let k = K::sum_over(n as u32, |i| {
            i.le(&K::x()).select(p.nearest().at(i, &zero), &zero)
        });
        let mut q = grid.prepare_product(&k).unwrap().unwrap();
        assert!(q.collapse(&[]).is_err());
        let first = grid.bake(&K::x()).unwrap();
        let a = q.collapse(&[(p, &first)]).unwrap();
        drop(first);
        let wrong = Lattice::index2(1, n).on(Metal).bake(&K::x()).unwrap();
        assert!(q.collapse(&[(p, &wrong)]).is_err());
        let second = grid.bake(&K::constant(2.)).unwrap();
        assert!(q.collapse(&[(p, &second), (p, &second)]).is_err());
        assert!(
            q.collapse(&[(DiscreteParam::new([n as u32, 1]), &second)])
                .is_err()
        );
        assert!(q.collapse(&[(p, &Plane::default())]).is_err());
        let b = q.collapse(&[(p, &second)]).unwrap();
        drop(q);
        for x in 0..n {
            assert_eq!(a.buffer()[x], (x * (x + 1) / 2) as f32);
            assert_eq!(b.buffer()[x], (2 * (x + 1)) as f32);
        }
    }

    #[test]
    fn metal_whole_bake_on_a_partial_domain() {
        let n = 262_145;
        let k = K::sum_over(n as u32, |i| {
            i.gt(&K::x()).select(K::constant(1.), K::constant(0.))
        });
        let grid = Lattice::index(n).on(Metal);
        let plan = grid.once(&k).unwrap().expect("staged execution wins");
        assert!(plan.stages() < 12);
        let result = grid.bake(&k).unwrap();
        for (i, &sample) in result.buffer().iter().enumerate() {
            assert_eq!(sample, (n - i - 1) as f32);
        }
    }

    #[test]
    fn metal_prices_the_same_nonbinary_domain() {
        struct Exact;
        impl ProductCost for Exact {
            fn direct(&self) -> Option<u64> {
                None
            }
            fn factor(&self, w: u32, _: u32, r: u32) -> u64 {
                if [(60, 3), (20, 4), (5, 5)].contains(&(w, r)) {
                    1
                } else {
                    100
                }
            }
        }
        let k = K::sum_over(60, |i| i.lt(&K::x()).select(i, K::constant(0.)));
        let mut q = Lattice::index(53)
            .on(Metal)
            .price_product(&k, &Exact)
            .unwrap()
            .unwrap();
        assert_eq!(q.radices(), &[3, 4, 5]);
        let result = q.collapse(&[]).unwrap();
        for (i, &v) in result.buffer().iter().enumerate() {
            assert_eq!(v, (0..i).sum::<usize>() as f32);
        }
    }
    #[test]
    fn metal_preserves_a_weighted_inverse_image() {
        let x = K::x();
        let field = K::sum_over(23, |i| {
            K::sum_over(41, |j| {
                let s = i.add(j);
                x.ge(&s).and(&s.ge(&x)).select(i.mul(j), K::constant(0.))
            })
        });
        let out = Lattice::index(67).on(Metal).bake(&field).unwrap();
        let mut expected = [0.; 67];
        for i in 0..23 {
            for j in 0..41 {
                expected[i + j] += (i * j) as f32;
            }
        }
        assert_eq!(out.buffer(), expected);
    }

    #[test]
    fn metal_quotients_at_the_last_exact_seams() {
        let base = (1 << 24) - 1024;
        let x = K::x().add(&K::constant(base as f32));
        for r in [3, 7, 19, 43, 113, 257, 65_537] {
            let k = crate::lattice::quotient::quotient(&x, r);
            let out = Lattice::index(1024).on(Metal).bake(&k).unwrap();
            for (offset, &v) in out.buffer().iter().enumerate() {
                let i = base + offset;
                assert_eq!(v, (i / r as usize) as f32, "{i}/{r}");
            }
        }
    }

    #[test]
    fn metal_closed_tables_and_open_planes_share_one_argument_order() {
        let grid = Lattice::index(67).on(Metal);
        let p = DiscreteParam::new([67, 1]);
        let q = DiscreteParam::new([67, 1]);
        let z = K::constant(0.);
        let fixed = crate::DiscreteManifold::new(alloc::vec![2.; 67], 67, 1).kernel();
        let k = K::sum_over(67, |i| {
            let value = p
                .nearest()
                .at(i, &z)
                .mul(&fixed.at(i, &z))
                .sub(&q.nearest().at(i, &z));
            i.le(&K::x()).select(value, &z)
        });
        let mut plan = grid.prepare_product(&k).unwrap().unwrap();
        let ones = grid.bake(&K::constant(1.)).unwrap();
        let threes = grid.bake(&K::constant(3.)).unwrap();
        assert!(plan.collapse(&[(p, &ones), (p, &threes)]).is_err());
        let a = plan.collapse(&[(q, &ones), (p, &threes)]).unwrap();
        let b = plan.collapse(&[(p, &ones), (q, &threes)]).unwrap();
        for (x, (&v, &w)) in a.buffer().iter().zip(b.buffer()).enumerate() {
            assert_eq!(v, 5. * (x + 1) as f32);
            assert_eq!(w, -((x + 1) as f32));
        }
    }
    #[test]
    #[ignore = "device measurements, run with --ignored --nocapture"]
    fn metal_product_costs() {
        use std::{println, time::Instant, vec};
        for n in [8192, 32769, 44100, 65536, 131072, 262144] {
            let grid = Lattice::index(n).on(Metal);
            let seed: Vec<_> = (0..n).map(|i| (i % 19) as f32 - 9.).collect();
            let samples = crate::DiscreteManifold::new(seed.clone(), n, 1).kernel();
            let z = K::constant(0.);
            let k = K::sum_over(n as u32, |i| i.lt(&K::x()).select(samples.at(i, &z), &z));
            let mut sum = 0.;
            let expected: Vec<_> = seed
                .into_iter()
                .map(|x| {
                    let previous = sum;
                    sum += x;
                    previous
                })
                .collect();

            let first = Instant::now();
            let auto = grid.bake(&k).unwrap();
            let first = first.elapsed();
            assert_eq!(auto.buffer(), expected);

            let mut direct = grid.compile(&k).unwrap();
            let prepare = Instant::now();
            let mut chosen = grid.prepare_product(&k).unwrap().unwrap();
            let prepare = prepare.elapsed();
            let mut original = vec![];
            let mut staged = vec![];
            for _ in 0..7 {
                let start = Instant::now();
                let out = direct.collapse().unwrap();
                original.push(start.elapsed());
                assert_eq!(out, expected);
                let start = Instant::now();
                let out = chosen.collapse(&[]).unwrap();
                staged.push(start.elapsed());
                assert_eq!(out.buffer(), expected);
            }
            original.sort();
            staged.sort();
            println!(
                "{n} {:?} first={first:?} prepare={prepare:?} direct={:?} staged={:?}",
                chosen.radices(),
                original[3],
                staged[3]
            );
        }
    }
}
