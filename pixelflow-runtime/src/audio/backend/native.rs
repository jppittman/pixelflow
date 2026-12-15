use super::super::{MIX_SAMPLES, SampleLine, SoundField};
use pixelflow_core::{BoundManifold, IndexRange, Kernel, Lattice, Manifold};
use std::num::NonZeroU32;

impl SoundField for Kernel {
    type Line = BoundManifold;
    fn prepare(self, rate: NonZeroU32) -> (BoundManifold, Option<usize>) {
        let (sampled, period) = Lattice::sample_x(&self, rate);
        // Every requested width is a sum of distinct powers of two.
        let regions = (0..MIX_SAMPLES.ilog2()).map(|shift| [1u32 << shift, 1]);
        let field = Manifold::compile_regions(&sampled, [MIX_SAMPLES as u32, 1], regions).bind(&[]);

        (field, period)
    }
}

impl SampleLine for BoundManifold {
    fn collapse_into(&mut self, offset: usize, out: &mut [f32]) {
        let width = out.len();
        self.collapse_rows(IndexRange::new(offset, 0, width, 1).into(), out, width);
    }
}
