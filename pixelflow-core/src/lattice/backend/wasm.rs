//! Execute a linked row program. The linker supplies the entry point and its
//! argument layout. Compilation can take place on either side of module load.
use super::SampleLine;
use crate::IndexRange;
use alloc::boxed::Box;

/// A linked field sampled along X at Y = 0. The origin slot receives the
/// integer sample index of the first element of each call.
pub struct LinkedLine<const N: usize, C = ()> {
    context: C,
    args: Box<[f32]>,
    origin: usize,
    batch: fn(&C, &[f32], &mut [f32; N]),
}

impl<const N: usize, C> LinkedLine<N, C> {
    /// Bind the program to private argument storage before the first pull.
    #[must_use]
    pub fn with_context(
        context: C,
        args: Box<[f32]>,
        origin: usize,
        batch: fn(&C, &[f32], &mut [f32; N]),
    ) -> Self {
        assert!(N > 0 && origin < args.len(), "invalid linked row layout");
        Self {
            context,
            args,
            origin,
            batch,
        }
    }
}

impl<const N: usize, C> SampleLine for LinkedLine<N, C> {
    fn collapse_into(&mut self, range: IndexRange, samples: &mut [f32]) {
        assert_eq!((range.y0(), range.rows()), (0, 1));
        assert_eq!(range.width(), samples.len());
        assert!(
            range
                .x0()
                .checked_add(range.width())
                .is_some_and(|end| end <= crate::lattice::EXACT_F32_INDEX),
            "inexact linked sample index"
        );
        for (i, chunk) in samples.chunks_mut(N).enumerate() {
            self.args[self.origin] = (range.x0() + i * N) as f32;
            let mut lanes = [0.; N];
            (self.batch)(&self.context, &self.args, &mut lanes);
            chunk.copy_from_slice(&lanes[..chunk.len()]);
        }
    }
}
