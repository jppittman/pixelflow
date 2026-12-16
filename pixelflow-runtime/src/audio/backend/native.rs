use super::super::{MIX_SAMPLES, SoundField};
use pixelflow_core::{Kernel, Lattice, Manifold};
use std::num::NonZeroU32;

impl SoundField for Kernel {
    type Line = Manifold;
    fn prepare(self, rate: NonZeroU32) -> (Manifold, Option<usize>) {
        let (sampled, period) = Lattice::sample_x(&self, rate);
        // Every requested width is a sum of distinct powers of two.
        let regions = (0..MIX_SAMPLES.ilog2()).map(|shift| [1u32 << shift, 1]);
        let field = Manifold::compile_regions(&sampled, [MIX_SAMPLES as u32, 1], regions);

        (field, period)
    }
}

pub(in crate::audio) fn bind(field: Kernel, _: super::super::AudioDomain) -> Kernel {
    field
}
