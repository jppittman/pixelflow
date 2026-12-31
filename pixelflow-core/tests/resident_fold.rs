//! Keep compiler counters isolated from parallel tests.
use pixelflow_core::{Kernel, Manifold, PlaneRegion, Uniform};
use std::time::Instant;

fn requests() -> (u64, usize, usize) {
    let stats = pixelflow_codegen::jit_cache::stats();
    (
        stats.hits,
        stats.misses,
        pixelflow_codegen::emit::emission_count(),
    )
}

#[test]
fn projected_bands_are_ready_on_the_first_collapse() {
    let phase = Uniform::new(0.25);
    let field = Kernel::sum_over(8, |i| {
        let u = Kernel::x().add(i).add(&phase.kernel()).sin().sin().sin();
        let v = Kernel::y().sub(i).sin().sin().sin();
        u.mul(&v)
    });
    let size = [64, 32];
    // The same source may already have been compiled with no resident bands.
    let start = Instant::now();
    let full = Manifold::compile(&field, size);
    let cold = start.elapsed();
    let start = Instant::now();
    let code = Manifold::compile_regions(&field, size, [[64, 7], [64, 4]]);
    eprintln!(
        "full compile {cold:?}, resident compile after full {:?}",
        start.elapsed()
    );
    let mut expected = [0.; 64 * 32];
    full.collapse_rows(PlaneRegion::rows(64, 0, 32), &mut expected, 64);
    let before = requests();
    let mut actual = [0.; 64 * 32];
    for y in [7, 28, 14, 0, 21] {
        let rows = 7.min(32 - y);
        code.collapse_rows(PlaneRegion::rows(64, y, rows), &mut actual[y * 64..], 64);
    }
    assert_eq!(requests(), before);
    for (got, want) in actual.into_iter().zip(expected) {
        assert!((got - want).abs() < 0.001, "{got} vs {want}");
    }
}
