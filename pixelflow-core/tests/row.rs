//! A row pulled in blocks, and the coordinate a repeating field reads.
use pixelflow_core::{IndexRange, Kernel, Lattice, Manifold};

/// Pull `len` samples of `row` in blocks of `block`.
fn pulled(row: &Manifold, len: usize, block: usize) -> Vec<f32> {
    let mut out = vec![f32::NAN; len];
    for (i, part) in out.chunks_mut(block).enumerate() {
        Lattice::from_buffer(IndexRange::new(i * block, 0, part.len(), 1), part).collapse(row);
    }
    out
}

/// Dividing by an argument has two forms: a division, cheapest for one sample,
/// and a product with a reciprocal estimate, cheapest over many. Mixing them
/// in one row changes its clock at each block boundary.
#[test]
fn a_sample_does_not_depend_on_the_block_it_is_pulled_in() {
    const WIDTH: u32 = 256;
    const RATE: f32 = 48_000.;
    const PHASE: f32 = 690.;
    // Both sides round the same phase a few times.
    const TOLERANCE: f32 = 4. * PHASE * f32::EPSILON;

    for seconds in [0.09, 0.16, 0.3] {
        let t = Kernel::x().mul(&Kernel::constant(RATE.recip()));
        let u = t.div(&Kernel::input(seconds));
        let tone = u.mul(&Kernel::constant(PHASE)).sin().mul(&u);
        let mut image = Vec::new();
        Lattice::export(&tone, &mut image);
        for image in [None, Some(image.as_slice())] {
            let row = Lattice::new([WIDTH, 1]).compile(&match image {
                Some(bytes) => Lattice::import(&tone, bytes),
                None => tone.clone(),
            });
            let whole = pulled(&row, 4096, WIDTH as usize);
            for block in [1, 2, 7, 127] {
                for (i, (a, b)) in whole.iter().zip(pulled(&row, 4096, block)).enumerate() {
                    assert!(
                        (a - b).abs() <= TOLERANCE,
                        "{seconds}s, block {block}, sample {i}: {a} became {b}"
                    );
                }
            }
        }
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
