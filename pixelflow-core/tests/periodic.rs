//! A resident prefix can end exactly at usize::MAX on WASI.
use pixelflow_core::{IndexRange, Kernel, Lattice, Manifold};

#[test]
fn resident_row_prefixes_wrap_at_the_logical_period_before_host_overflow() {
    let program =
        Manifold::compile_regions(&Kernel::x(), [16, 1], [[1, 1], [2, 1], [4, 1], [8, 1]]);
    for (width, rows, tail) in [
        (65535, 65537, 1),
        (65535, 65537, 3),
        (65537, 65535, 1),
        (65536, 65535, 2),
    ] {
        let grid = IndexRange::new(0, 0, width, rows);
        // Nine possible cuts give every partition of a ten-sample request.
        // Keep the absolute offset wide even on a 32-bit WASI host.
        let offset = (width * rows - tail) as u64;
        for cuts in 0..512 {
            let mut out = [f32::NAN; 10];
            let mut start = 0;
            for end in 1..=10 {
                if end == 10 || cuts & (1 << (end - 1)) != 0 {
                    Lattice::collapse_periodic(
                        &program,
                        grid,
                        offset + start as u64,
                        &mut out[start..end],
                    );
                    start = end;
                }
            }
            for (i, v) in out.into_iter().enumerate() {
                assert_eq!(
                    v,
                    ((width - tail + i) % width) as f32,
                    "width {width}, rows {rows}, tail {tail}, cuts {cuts}, sample {i}"
                );
            }
        }
    }
}
