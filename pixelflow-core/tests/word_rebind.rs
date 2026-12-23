//! A bound table is an argument: new contents are bound to the code already
//! compiled. Alone in its file, because the counters it reads are the
//! process's and another test would move them.

use pixelflow_codegen::jit_cache::CacheStats;
use pixelflow_core::{Bits, Kernel, Manifold, PlaneRegion, WordParam, WordValues};
use pixelflow_search::runtime::{SaturationCacheStats, saturation_cache_stats};

/// Everything a compile moves: the optimizer's cache and the code cache, whose
/// emitted bytes catch an entry compiled late for a key already resident.
fn compiles() -> (SaturationCacheStats, CacheStats) {
    (
        saturation_cache_stats(),
        pixelflow_codegen::jit_cache::stats(),
    )
}

#[test]
fn a_bound_table_is_replaced_without_a_recompile() {
    const WIDTH: u32 = 8;
    let table = WordParam::new([4, 1]);
    let x = Bits::constant(0x0302_0100);
    let kernel = table.lookup(&Kernel::constant(0.0), &x).into_kernel();
    let words_of = |manifold: &Manifold| {
        let mut out = [0; WIDTH as usize];
        manifold.collapse_int_rows(PlaneRegion::rows(out.len(), 0, 1), &mut out, WIDTH as usize);
        out
    };

    let before = compiles();
    let manifold = Manifold::compile(&kernel, [WIDTH, 1]);
    let compiled = compiles();
    assert_ne!(before, compiled, "the counters see a compile");

    let mut values = WordValues::new(&[0x0403_0201, 0, 0, 0]);
    let bound = manifold.with_inputs(&[table.snapshot(&values)]);
    assert_eq!(words_of(&bound), [0x0403_0201; WIDTH as usize]);
    drop(bound);
    values.set(0, 0x4030_2010);
    let bound = manifold.with_inputs(&[table.snapshot(&values)]);
    assert_eq!(words_of(&bound), [0x4030_2010; WIDTH as usize]);
    assert_eq!(compiled, compiles(), "rebinding compiled again");
}
