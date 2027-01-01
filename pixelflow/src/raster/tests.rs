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
    let oy = crate::Uniform::new(0.0);
    let field = crate::Kernel::y()
        .add(&oy.kernel())
        .add(&crate::Kernel::constant(0.5));
    for height in [2, 31, 32, 33] {
        let program = Manifold::compile(&field, [5, height as u32]);
        let mut pixels = vec![u32::MAX; 7 * height];
        let plane = PitchedPlane {
            width: 5,
            height,
            pitch: 7,
        };
        share(
            4,
            &Raster::new(&program, plane).with_origin(None, Some(oy)),
            &mut pixels,
        );
        for (y, line) in pixels.as_chunks::<7>().0.iter().enumerate() {
            let y = (y as f32 + 0.5).to_bits();
            assert_eq!(*line, [y, y, y, y, y, u32::MAX, u32::MAX]);
        }
    }
}

#[test]
fn long_single_row_preserves_centres_and_padding() {
    let width = 4 * Manifold::SPAN_WORDS + 7;
    let ox = crate::Uniform::new(0.0);
    let field = crate::Kernel::x()
        .add(&ox.kernel())
        .add(&crate::Kernel::constant(0.5))
        .add(&crate::Kernel::y().add(&crate::Kernel::constant(0.5)));
    let program = Manifold::compile(&field, [width as u32, 1]);
    let pitch = width + 13;
    let raster = Raster::new(
        &program,
        PitchedPlane {
            width,
            height: 1,
            pitch,
        },
    )
    .with_origin(Some(ox), None);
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
    let ox = crate::Uniform::new(0.0);
    let oy = crate::Uniform::new(0.0);
    let field = crate::Kernel::x().add(&ox.kernel()).add(
        &crate::Kernel::y()
            .add(&oy.kernel())
            .mul(&crate::Kernel::constant(7.)),
    );
    let program = Manifold::compile(&field, [7, 4]);
    let mut words = [f32::NAN; 21];
    Raster::dense(&program, IndexRange::new(0, 0, 7, 4))
        .with_origin(Some(ox), Some(oy))
        .fill(3, &mut words);
    for (i, word) in words.into_iter().enumerate() {
        assert_eq!(word, (i + 3) as f32);
    }
}

#[test]
fn a_shallow_dense_plane_divides_into_spans() {
    let width = 16 * Manifold::SPAN_WORDS;
    let ox = crate::Uniform::new(0.0);
    let oy = crate::Uniform::new(0.0);
    let field = crate::Kernel::x()
        .add(&ox.kernel())
        .add(&crate::Kernel::constant(0.5))
        .add(
            &crate::Kernel::y()
                .add(&oy.kernel())
                .add(&crate::Kernel::constant(0.5))
                .mul(&crate::Kernel::constant(0.5)),
        );
    let program = Manifold::compile(&field, [width as u32, 3]);
    let plane = PitchedPlane {
        width,
        height: 3,
        pitch: width,
    };
    let raster = Raster::new(&program, plane).with_origin(Some(ox), Some(oy));
    assert_eq!(raster.bands().count(), 3 * 16);
    let mut pixels = vec![u32::MAX; 3 * width];
    share(4, &raster, &mut pixels);
    for (i, &pixel) in pixels.iter().enumerate() {
        let [x, y] = [i % width, i / width].map(|n| n as f32 + 0.5);
        assert_eq!(f32::from_bits(pixel), x + 0.5 * y);
    }
}
