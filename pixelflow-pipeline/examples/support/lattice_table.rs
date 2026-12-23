//! The one-window tables reported by experiments 13 and 15.
use pixelflow_ir::{ExprArena, ExprId, LatticeShape};
use pixelflow_pipeline::jit_bench::{BenchSession, lattice::Comparison};

#[derive(Clone, Copy, Debug)]
pub(super) struct InterleavedTiming {
    pub median_ns: f64,
    pub iqr_ns: f64,
    pub num: Comparison,
}

pub(super) fn bench_interleaved_pool(
    session: &mut BenchSession,
    variants: &[(ExprArena, ExprId)],
    shape: LatticeShape,
    seed: u64,
    rounds: usize,
) -> Vec<InterleavedTiming> {
    session
        .interleave_lattice(variants.iter().map(|(a, r)| (a, *r)), shape, seed, rounds)
        .expect("lattice evaluation failed")
        .timings
        .iter()
        .map(|t| {
            let (median_ns, iqr_ns) = t.summarize(..);
            InterleavedTiming {
                median_ns,
                iqr_ns,
                num: t.num,
            }
        })
        .collect()
}
