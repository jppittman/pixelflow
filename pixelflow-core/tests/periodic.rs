//! A resident prefix can end exactly at usize::MAX on WASI.
use pixelflow_core::{DiscreteManifold, IndexRange, Kernel, Lattice, Manifold, Uniform};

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

/// Pull `range` of `program` in blocks of `block` samples.
fn pulled(program: &Manifold, range: IndexRange, block: usize) -> Vec<f32> {
    let mut out = vec![f32::NAN; range.width() * range.rows()];
    let mut offset = 0;
    for part in out.chunks_mut(block) {
        Lattice::collapse_periodic(program, range, offset, part);
        offset += part.len() as u64;
    }
    out
}

/// Dividing by an argument has two forms: a division, cheapest for one sample,
/// and a product with a reciprocal estimate, cheapest over many. Mixing them
/// in one line changes its clock at each block boundary.
#[test]
fn a_sampled_line_does_not_depend_on_the_block_it_is_pulled_in() {
    const BLOCK: u32 = 256;
    const RATE: u32 = 48_000;
    const PHASE: f32 = 690.;
    // Both sides round the same phase a few times.
    const TOLERANCE: f32 = 4. * PHASE * f32::EPSILON;
    let regions = || (0..BLOCK.ilog2()).map(|shift| [1 << shift, 1]);
    let rate = RATE.try_into().unwrap();
    let range = IndexRange::new(0, 0, 4096, 1);

    for seconds in [0.09, 0.16, 0.3] {
        let u = Kernel::x().div(&Uniform::new(seconds).kernel());
        let tone = u.mul(&Kernel::constant(PHASE)).sin().mul(&u);
        let (line, period) = Lattice::compile_x(&tone, rate, BLOCK, regions(), None);
        assert_eq!(period, None);
        let whole = pulled(&line, range, BLOCK as usize);
        for block in [1, 2, 7, 127] {
            for (i, (a, b)) in whole.iter().zip(pulled(&line, range, block)).enumerate() {
                assert!(
                    (a - b).abs() <= TOLERANCE,
                    "{seconds}s, block {block}, sample {i}: {a} became {b}"
                );
            }
        }
    }

    let table = DiscreteManifold::new((0..64).map(|i| (i as f32).sin()).collect(), 32, 2);
    let (line, range) = Lattice::compile_resampled(&table, rate, BLOCK, regions(), None);
    let whole = pulled(&line, range, BLOCK as usize);
    for (i, (a, b)) in whole.iter().zip(pulled(&line, range, 127)).enumerate() {
        assert!((a - b).abs() <= TOLERANCE, "sample {i}: {a} became {b}");
    }
}

/// The wrapped coordinate stays inside its cycle, first sample included. The
/// periods are powers of two, whose reciprocals and quotients are exact.
#[test]
fn a_periodic_coordinate_never_reaches_its_period() {
    for period in [2, 4, 8, 16] {
        let wrapped = Kernel::x().periodic_x(period as f32);
        let line = Lattice::index(4096).bake(&wrapped);
        for (i, &x) in line.buffer().iter().enumerate() {
            assert_eq!(x, (i % period) as f32, "sample {i} of period {period}");
        }
    }
}
