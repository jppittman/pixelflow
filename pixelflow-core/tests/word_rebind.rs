//! A bound table of words is an argument: new contents are bound to the code
//! already compiled. One test alone in its file, because the counters it reads
//! are the process's and another test would move them.

use pixelflow_codegen::jit_cache::{self, CacheStats};
use pixelflow_core::{BitMatrix, Bits, Kernel, Manifold, PlaneRegion, WordParam, WordValues};
use pixelflow_search::runtime::{SaturationCacheStats, saturation_cache_stats};

const WIDTH: u32 = 8;

/// Everything a compile moves: the optimizer's cache and the code cache, whose
/// emitted bytes catch an entry compiled late for a key already resident.
fn compiles() -> (SaturationCacheStats, CacheStats) {
    (saturation_cache_stats(), jit_cache::stats())
}

fn words_of(manifold: &Manifold) -> [u32; WIDTH as usize] {
    let mut out = [0; WIDTH as usize];
    let region = PlaneRegion::rows(WIDTH as usize, 0, 1);
    manifold.collapse_int_rows(region, &mut out, WIDTH as usize);
    out
}

/// `kernel` with each of `contents` bound to `table` in turn, one compile for
/// all of them. `contents` pairs a table with the word every lane must be.
fn check(name: &str, kernel: Bits, table: WordParam, contents: &[(Vec<u32>, u32)]) {
    let before = compiles();
    let manifold = Manifold::compile(&kernel.into_kernel(), [WIDTH, 1]);
    let compiled = compiles();
    assert_ne!(
        before.0, compiled.0,
        "{name}: the optimizer's count is dead"
    );
    assert_ne!(
        before.1, compiled.1,
        "{name}: the code cache's count is dead"
    );

    let mut values = WordValues::new(&contents[0].0);
    for (words, expected) in contents {
        for (i, &word) in words.iter().enumerate() {
            values.set(i, word);
        }
        let bound = manifold.with_inputs(&[table.snapshot(&values)]);
        assert_eq!(
            words_of(&bound),
            [*expected; WIDTH as usize],
            "{name}: {words:x?}"
        );
        assert_eq!(compiled, compiles(), "{name}: binding compiled again");
    }
}

#[test]
fn a_bound_table_or_matrix_is_replaced_without_a_recompile() {
    let origin = Kernel::constant(0.0);

    let table = WordParam::new([4, 1]);
    check(
        "lookup",
        table.lookup(&origin, &Bits::constant(0x0302_0100)),
        table,
        &[
            (vec![0x0403_0201, 0, 0, 0], 0x0403_0201),
            (vec![0x4030_2010, 0, 0, 0], 0x4030_2010),
        ],
    );

    // Columns 0 and 1 share bit 1 in the first matrix, so the two products
    // part ways there; the second is the identity.
    let first = BitMatrix::pack([3, 6, 0, 0, 0, 0, 0, 0x81]).to_vec();
    let identity = BitMatrix::pack([1, 2, 4, 8, 16, 32, 64, 128]).to_vec();
    let x = 0x8003_0201;
    let table = WordParam::new([2, 1]);
    let matrix = BitMatrix::from_words([0.0, 1.0].map(|w| table.at(&Kernel::constant(w), &origin)));
    for (name, product, expected) in [
        (
            "xor of ands",
            matrix.xor_of_ands(&Bits::constant(x)),
            0x8105_0603,
        ),
        (
            "or of ands",
            matrix.or_of_ands(&Bits::constant(x)),
            0x8107_0603,
        ),
    ] {
        let contents = [(first.clone(), expected), (identity.clone(), x)];
        check(name, product, table, &contents);
    }
}
