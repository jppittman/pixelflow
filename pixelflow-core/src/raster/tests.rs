use super::*;
use alloc::vec;
use std::thread;

#[test]
fn persistent_workers_cover_each_row_once_across_passes() {
    thread::scope(|scope| {
        let mut team = Rasterizers::new(4, scope);
        for (height, band) in [(0, 8), (1, 8), (257, 8), (97, 3), (512, 1), (33, 16)]
            .into_iter()
            .cycle()
            .take(100)
        {
            let hits: Vec<_> = (0..height).map(|_| AtomicUsize::new(0)).collect();
            team.run(height, band, |range| {
                assert!(!range.is_empty() && range.len() <= band);
                for y in range {
                    hits[y].fetch_add(1, Ordering::Relaxed);
                }
            });
            assert!(hits.iter().all(|n| n.load(Ordering::Relaxed) == 1));
        }
    });
}

#[test]
fn one_worker_keeps_its_identity_across_frames() {
    thread::scope(|scope| {
        let mut team = Rasterizers::new(1, scope);
        let caller = thread::current().id();
        let id = std::sync::OnceLock::new();
        for _ in 0..32 {
            team.run(3, 2, |_| {
                let here = thread::current().id();
                assert_ne!(here, caller);
                assert_eq!(*id.get_or_init(|| here), here);
            });
        }
    });
}

#[test]
fn reuse_pitched_outputs_with_short_last_bands() {
    thread::scope(|scope| {
        let mut team = Rasterizers::new(4, scope);
        for height in [2, 31, 32, 33] {
            let mut pixels = vec![usize::MAX; 7 * height];
            team.render(&mut pixels, 7, 8, |rows, words| {
                for (y, line) in rows.zip(words.as_chunks_mut::<7>().0.iter_mut()) {
                    line[..5].fill(y);
                }
            });
            for (y, line) in pixels.as_chunks::<7>().0.iter().enumerate() {
                assert_eq!(*line, [y, y, y, y, y, usize::MAX, usize::MAX]);
            }
        }
    });
}

#[test]
fn extracted_producers_share_the_team_and_publish_before_sampling() {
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
    thread::scope(|scope| {
        let mut team = Rasterizers::new(2, scope);
        let mut output = vec![u32::MAX; 40 * 29];
        team.pixels(&bound, &mut output, 37, 40);
        assert_eq!(drawing.residency(), [2, 2 * 37 * 29, 2 * 37 * 29]);
        let _closed = drawing.capture(|_, _| panic!("resident tiles scheduled twice"));
        for _ in 0..2 {
            team.pixels(&bound, &mut output, 37, 40);
            for (y, row) in output.as_chunks::<40>().0.iter().enumerate() {
                for (x, word) in row[..37].iter().enumerate() {
                    assert_eq!(f32::from_bits(*word), (x + y + 1) as f32);
                }
                assert_eq!(&row[37..], &[u32::MAX; 3]);
            }
        }
    });
}

#[test]
fn long_single_row_preserves_centres_and_padding() {
    let width = 4 * Manifold::SPAN_WORDS + 7;
    let field = crate::Kernel::x().add(&crate::Kernel::y());
    let program = Manifold::compile_pixel_bands(&field, [width as u32, 1], 8);
    assert_eq!(Rasterizers::pixel_claims(&program, width, width, 1), 5);
    thread::scope(|scope| {
        let mut team = Rasterizers::new(4, scope);
        let pitch = width + 13;
        let mut pixels = vec![u32::MAX; pitch];
        team.pixels(&program, &mut pixels, width, pitch);
        for (x, &pixel) in pixels[..width].iter().enumerate() {
            assert_eq!(f32::from_bits(pixel), x as f32 + 1.);
        }
        assert_eq!(pixels[width..], [u32::MAX; 13]);
    });
}
#[test]
fn flat_interval_covers_partial_rows_around_a_complete_band() {
    let field = crate::Kernel::x().add(&crate::Kernel::y().mul(&crate::Kernel::constant(7.)));
    let program = Manifold::compile(&field, [7, 4]);
    let mut words = [f32::NAN; 21];
    Raster::new(&program, 7, 7, 4).fill(3, &mut words);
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
fn resident_row_prefixes_wrap_at_the_logical_period_before_host_overflow() {
    let program = Manifold::compile_regions(
        &crate::Kernel::x(),
        [16, 1],
        [[1, 1], [2, 1], [4, 1], [8, 1]],
    );
    for (width, rows, tail) in [
        (65535, 65537, 1),
        (65535, 65537, 3),
        (65537, 65535, 1),
        (65536, 65535, 2),
    ] {
        let grid = IndexRange::new(0, 0, width, rows);
        let mut out = [f32::NAN; 10];
        crate::Lattice::collapse_periodic(&program, grid, (width * rows - tail) as u64, &mut out);
        for (i, v) in out.into_iter().enumerate() {
            assert_eq!(v, ((width - tail + i) % width) as f32);
        }
    }
}
