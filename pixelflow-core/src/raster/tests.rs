use super::*;
use alloc::vec;
use alloc::vec::Vec;
use std::sync::Mutex;
use std::thread;

/// Draw the bands of `plane` on `threads` threads, each taking the next one nobody has.
fn share(threads: usize, raster: &Raster<'_>, words: &mut [u32]) {
    let bands = raster.bands();
    let mut rest = words;
    let mut pieces = Vec::new();
    for range in (0..).map_while(|i| bands.words(i)) {
        let (piece, tail) = rest.split_at_mut(range.len());
        pieces.push((range.start, piece));
        rest = tail;
    }
    let pieces = Mutex::new(pieces.into_iter());
    let next = || pieces.lock().expect("a band panicked").next();
    thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                while let Some((start, piece)) = next() {
                    raster.pixels(start, piece);
                }
            });
        }
    });
}

#[test]
fn bands_cover_each_row_once_whatever_the_height() {
    for (height, rows) in [(0, 8), (1, 8), (257, 8), (97, 3), (512, 1), (33, 16)] {
        let plane = PitchedPlane {
            width: 5,
            height,
            pitch: 7,
        };
        let bands = Bands::of_rows(plane, rows);
        assert_eq!(bands.count(), height.div_ceil(rows));
        let mut hits = vec![0; height];
        for band in 0..bands.count() {
            let words = bands.words(band).expect("a band for every index");
            assert!(words.start.is_multiple_of(7) && words.len().is_multiple_of(7));
            assert!(!words.is_empty() && words.len() <= rows * 7);
            for hit in &mut hits[words.start / 7..words.end / 7] {
                *hit += 1;
            }
        }
        assert!(hits.iter().all(|&n| n == 1));
        assert_eq!(bands.words(bands.count()), None);
        assert_eq!(bands.words(usize::MAX), None);
    }
}

#[test]
fn short_last_bands_leave_the_padding_of_a_pitched_plane_alone() {
    let field = crate::Kernel::y();
    for height in [2, 31, 32, 33] {
        let program = Manifold::compile_pixel_bands(&field, [5, height as u32], 8);
        let mut pixels = vec![u32::MAX; 7 * height];
        let plane = PitchedPlane {
            width: 5,
            height,
            pitch: 7,
        };
        share(4, &Raster::new(&program, plane), &mut pixels);
        for (y, line) in pixels.as_chunks::<7>().0.iter().enumerate() {
            let y = (y as f32 + 0.5).to_bits();
            assert_eq!(*line, [y, y, y, y, y, u32::MAX, u32::MAX]);
        }
    }
}

#[test]
fn extracted_producers_are_shared_by_every_thread_and_publish_before_sampling() {
    use crate::{
        Kernel,
        lattice::manifold::{DiscreteParam, image},
    };
    let grid = [37, 29];
    let a = DiscreteParam::new(grid);
    let b = DiscreteParam::new(grid);
    let field = a.nearest().add(&b.nearest());
    let image = image::encode_pixels(
        &field,
        &[(a, Kernel::x(), grid), (b, Kernel::y(), grid)],
        grid,
    );
    let mut drawing = image::Drawing::new(&image.bytes);
    let bound = drawing.bind(grid, &[]);
    assert_eq!(drawing.residency(), [0, 0, 2 * 37 * 29]);
    let plane = PitchedPlane {
        width: 37,
        height: 29,
        pitch: 40,
    };
    let mut output = vec![u32::MAX; 40 * 29];
    share(2, &Raster::new(&bound, plane), &mut output);
    let resident = [2, 2 * 37 * 29, 2 * 37 * 29];
    assert_eq!(drawing.residency(), resident);
    let _closed = drawing.capture();
    assert_eq!(drawing.residency(), resident);
    for _ in 0..2 {
        share(2, &Raster::new(&bound, plane), &mut output);
        for (y, row) in output.as_chunks::<40>().0.iter().enumerate() {
            for (x, word) in row[..37].iter().enumerate() {
                assert_eq!(f32::from_bits(*word), (x + y + 1) as f32);
            }
            assert_eq!(&row[37..], &[u32::MAX; 3]);
        }
    }
}

#[test]
fn an_open_argument_crosses_an_image_open() {
    use crate::{Lattice, Uniform, lattice::manifold::image};
    static POSE: pixelflow_ir::arena::Parameter = pixelflow_ir::arena::Parameter {
        of: "hero",
        name: "pose",
        admits: pixelflow_ir::arena::Admits::Finite,
    };
    let (pose, glow) = (Uniform::open(&POSE), Uniform::new(4.));
    let field = crate::Kernel::x().add(&pose.kernel()).add(&glow.kernel());
    let bytes = image::encode_pixels(&field, &[], [3, 2]).bytes;
    let restored = image::Drawing::new(&bytes).capture();
    let program = Lattice::index(3).compile(&restored);
    let mut block = program.block();
    assert!(block.values().is_err());
    let defaults: Vec<_> = restored.uniforms().iter().map(|u| u.default).collect();
    assert_eq!(defaults.iter().flatten().collect::<Vec<_>>(), [&4.]);
    block.set_declared([1., 4.]).expect("two arguments");
    assert!(block.values().is_ok());
}

/// A value outside an argument's range is refused by a restored image, and by
/// a program compiled from what it captures.
#[test]
fn a_range_crosses_an_image() {
    use crate::{Lattice, Uniform, lattice::manifold::image};
    static PULSE: pixelflow_ir::arena::Parameter = pixelflow_ir::arena::Parameter {
        of: "hero",
        name: "pulse",
        admits: pixelflow_ir::arena::Admits::Within([1., 2.]),
    };
    let field = crate::Kernel::x().add(&Uniform::open(&PULSE).kernel());
    let bytes = image::encode_pixels(&field, &[], [3, 2]).bytes;
    let mut drawing = image::Drawing::new(&bytes);
    let captured = drawing.capture();
    let mut block = Lattice::index(3).compile(&captured).block();
    assert!(block.set_declared([9.]).is_err());
    let _bound = drawing.bind([3, 2], &[2.]);
    let refused = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        drop(drawing.bind([3, 2], &[9.]));
    }))
    .expect_err("no pulse");
    let message = refused
        .downcast_ref::<std::string::String>()
        .expect("a formatted panic");
    assert!(message.contains("which is in 1..=2"), "{message}");
}

#[test]
fn long_single_row_preserves_centres_and_padding() {
    let width = 4 * Manifold::SPAN_WORDS + 7;
    let field = crate::Kernel::x().add(&crate::Kernel::y());
    let program = Manifold::compile_pixel_bands(&field, [width as u32, 1], 8);
    let pitch = width + 13;
    let raster = Raster::new(
        &program,
        PitchedPlane {
            width,
            height: 1,
            pitch,
        },
    );
    assert_eq!(raster.bands().count(), 5);
    let mut pixels = vec![u32::MAX; pitch];
    share(4, &raster, &mut pixels);
    for (x, &pixel) in pixels[..width].iter().enumerate() {
        assert_eq!(f32::from_bits(pixel), x as f32 + 1.);
    }
    assert_eq!(pixels[width..], [u32::MAX; 13]);
}
#[test]
fn flat_interval_covers_partial_rows_around_a_complete_band() {
    let field = crate::Kernel::x().add(&crate::Kernel::y().mul(&crate::Kernel::constant(7.)));
    let program = Manifold::compile(&field, [7, 4]);
    let mut words = [f32::NAN; 21];
    Raster::dense(&program, IndexRange::new(0, 0, 7, 4)).fill(3, &mut words);
    for (i, word) in words.into_iter().enumerate() {
        assert_eq!(word, (i + 3) as f32);
    }
}

#[test]
fn periodic_interval_keeps_global_origin_and_wraps_multiple_times() {
    let field = crate::Kernel::x().add(&crate::Kernel::y().mul(&crate::Kernel::constant(10.)));
    let program = Manifold::compile(&field, [7, 4]);
    let mut out = [f32::NAN; 31];
    crate::Lattice::collapse_periodic(
        &program,
        IndexRange::new(2, 1, 5, 2),
        u64::MAX - 6,
        &mut out,
    );
    for (i, word) in out.into_iter().enumerate() {
        let index = (9 + i) % 10;
        assert_eq!(word, (12 + index % 5 + 10 * (index / 5)) as f32);
    }
}

#[test]
fn a_shallow_dense_plane_divides_into_spans() {
    let width = 16 * Manifold::SPAN_WORDS;
    let field = crate::Kernel::x().add(&crate::Kernel::y().mul(&crate::Kernel::constant(0.5)));
    let program = Manifold::compile_pixel_bands(&field, [width as u32, 3], 8);
    let plane = PitchedPlane {
        width,
        height: 3,
        pitch: width,
    };
    let raster = Raster::new(&program, plane);
    assert_eq!(raster.bands().count(), 3 * 16);
    let mut pixels = vec![u32::MAX; 3 * width];
    share(4, &raster, &mut pixels);
    for (i, &pixel) in pixels.iter().enumerate() {
        let [x, y] = [i % width, i / width].map(|n| n as f32 + 0.5);
        assert_eq!(f32::from_bits(pixel), x + 0.5 * y);
    }
}
