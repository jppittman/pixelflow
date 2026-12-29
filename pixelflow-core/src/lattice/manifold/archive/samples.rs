//! A family of fixed rasters. Each pass projects the same ordered arguments.
//! Only the exporter needs a field. Playback binds the projected slots.
use super::{Archive, Loader};
use crate::lattice::manifold::cache::ProgramLayout;
use crate::{
    DiscreteManifold, DiscreteParam, Kernel, Lattice, Manifold, Uniform,
    lattice::backend::sample_centers, raster,
};
use alloc::{collections::BTreeSet, vec::Vec};

/// Pixel-centered fields and the argument order shared by their callers.
/// Asset keys identify immutable samples in the application's own archive.
pub struct Samples<const N: usize> {
    /// Scalar outputs in caller order.
    pub fields: [Kernel; N],
    /// Varying scalar parameters, including those read by a subset of passes.
    pub params: Vec<Uniform>,
    /// Open, shape-checked tables rebound for each frame.
    pub inputs: Vec<DiscreteParam>,
    /// Named immutable tables shared with other programs in this build.
    pub assets: Vec<(Vec<u8>, DiscreteManifold)>,
}

fn distinct(params: &[Uniform]) {
    for (i, p) in params.iter().enumerate() {
        assert!(
            params[..i].iter().all(|q| q.identity() != p.identity()),
            "duplicate sample parameter"
        );
    }
}

impl Archive {
    /// Seal the same resident layouts used by scenes for a family of sample passes.
    ///
    /// # Panics
    /// Rejects duplicate declarations and missing arguments.
    pub fn samples<const N: usize>(&mut self, grid: &Lattice, samples: Samples<N>) {
        let Samples {
            fields,
            params,
            inputs,
            assets,
        } = samples;
        distinct(&params);
        self.set_inputs(&inputs);
        let mut keys = BTreeSet::new();
        for (key, plane) in assets {
            assert!(keys.insert(key.clone()), "duplicate sample asset key");
            assert!(
                self.assets.insert(plane.id, key).is_none(),
                "duplicate sample asset"
            );
        }
        self.word(N);
        self.word(params.len());
        self.word(inputs.len());
        let regions = raster::sample_regions(grid.extent);
        for field in &fields {
            let kernel = sample_centers(field);
            let program = Manifold::regions_with(
                &kernel,
                grid.extent,
                regions.iter().copied(),
                super::jit_cache::compile,
            );
            // Expansion may introduce closed scalar slots. Like a scene,
            // retain their defaults and require every open slot by identity.
            assert!(
                program
                    .uniforms()
                    .iter()
                    .all(|d| d.default.is_some() || params.iter().any(|p| p.identity() == d.id)),
                "undeclared sample parameter"
            );
            program.program_layout(&params, &[]).store(&program, self);
        }
        self.assets.clear();
    }
}

impl<'a> Loader<'a> {
    /// Bind a sample family by position, resolving immutable tables on demand.
    /// Supply the declared open tables with [Loader::with_inputs].
    ///
    /// # Panics
    /// Rejects incompatible signatures, defaults and table shapes.
    #[must_use]
    pub fn samples<const N: usize>(
        mut self,
        params: &[Uniform],
        resolve: &'a dyn Fn(&[u8]) -> DiscreteManifold,
    ) -> [Manifold; N] {
        distinct(params);
        assert_eq!(self.word(), N, "sample pass count");
        assert_eq!(self.word(), params.len(), "sample parameter count");
        assert_eq!(self.word(), self.inputs.len(), "sample input count");
        self.asset = Some(resolve);
        let programs = core::array::from_fn(|_| ProgramLayout::load(&mut self, params, &[]));
        self.finish();
        programs
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lattice::manifold::{SearchModel, jit_cache};
    use alloc::{sync::Arc, vec};
    use pixelflow_ir::{
        LatticeShape,
        arena::{Admits, Parameter},
    };

    #[test]
    fn sample_link_rebinds_projected_slots_and_resolves_only_used_assets() {
        let shape = [11, 3];
        let grid = Lattice::new(shape);
        let input = DiscreteParam::new(shape);
        let bias = Uniform::new(0.);
        let plate = DiscreteManifold::new(vec![3.; 33], 11, 3);
        let field = input
            .nearest()
            .sub(&plate.kernel())
            .add(&bias.kernel())
            .add(&Uniform::new(4.).kernel());
        let mut archive = Archive::default();
        archive.samples(
            &grid,
            Samples {
                fields: [field.clone()],
                params: vec![Uniform::new(1.), bias],
                inputs: vec![DiscreteParam::new(shape), input],
                assets: vec![(b"ink".to_vec(), plate)],
            },
        );
        let data = archive.take_layout();
        let (bytes, text) = archive.finish();
        assert!(Loader::tables(&bytes).is_empty());
        let entry = |i: usize, n: usize| {
            assert_eq!((i, n), (0, 2));
            let mut model = SearchModel::default();
            model.calls.reuse.bytes = 1;
            let row = jit_cache::FrameImages::new(Some(&model))
                .rows(&sample_centers(&field), LatticeShape::new(shape))
                .unwrap()
                .kernel;
            assert_eq!(row.as_bytes(), text[i]);
            Arc::try_unwrap(row).unwrap_or_else(|_| panic!("test entry still shared"))
        };
        let table = DiscreteParam::new(shape);
        let value = Uniform::new(0.);
        // SAFETY: the test entry verifies both the original code and table count.
        let [pass] = unsafe { Loader::new(&data, &[], &entry) }
            .with_inputs(&[DiscreteParam::new(shape), table])
            .samples(&[Uniform::new(1.), value], &|key| {
                assert_eq!(key, b"ink");
                DiscreteManifold::new(vec![3.; 33], 11, 3)
            });
        let frame = |x, y| {
            let mut block = pass.block();
            block.set(value, y).unwrap();
            pass.with_inputs(&[table.snapshot(Arc::new(vec![x; 33]))])
                .with_uniforms(&block)
        };
        let first = frame(8., 2.);
        let second = frame(3., 5.);
        for (bound, expected) in [(second, 9.), (first, 11.)] {
            assert_eq!(
                Lattice::new(shape).collapse(&bound).buffer(),
                &[expected; 33]
            );
        }
    }

    #[test]
    #[should_panic(expected = "undeclared sample parameter")]
    fn export_requires_every_open_scalar() {
        static ARG: Parameter = Parameter {
            of: "frame",
            name: "offset",
            admits: Admits::Finite,
        };
        Archive::default().samples(
            &Lattice::new([11, 3]),
            Samples {
                fields: [Uniform::open(&ARG).kernel()],
                params: vec![],
                inputs: vec![],
                assets: vec![],
            },
        );
    }
}
