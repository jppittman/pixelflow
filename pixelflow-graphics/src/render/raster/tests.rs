use super::*;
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
    use pixelflow_core::{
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
