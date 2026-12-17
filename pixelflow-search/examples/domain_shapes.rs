//! Time proof construction and extraction separately, without allocating
//! or reading the samples in the demanded field.
use pixelflow_ir::Kernel;
use pixelflow_search::egraph::quotient::{Family, Use};
use std::time::Instant;
fn main() {
    for n in [
        60, 65537, 262144, 32769, 22050, 44100, 48000, 1_000_000, 16_777_215, 14_414_400,
        12_252_240, 16_632_000,
    ] {
        let k = Kernel::sum_over(n, |i| i.le(&Kernel::x()).select(i, Kernel::constant(0.)));
        let t = Instant::now();
        let f = Family::derive(&k, n as usize).unwrap();
        let create = t.elapsed();
        let q = f.schedule(Use::Prepared);
        let delta = t.elapsed() - create;
        println!("{n} saturation {create:?} extract {delta:?} {q:?}");
    }
}
