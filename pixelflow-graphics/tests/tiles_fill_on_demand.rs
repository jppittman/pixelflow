//! A frame computes the atlas tiles it draws, and draws the same pixels as one
//! whose tiles were computed beforehand.
#![cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[path = "../../pixelflow-core/tests/support/allocations.rs"]
mod allocations;
use actor_scheduler::{Message, RunQueue};
use allocations::allocations_during;
use pixelflow_core::{IndexRange, Lattice, TileTable};
use pixelflow_graphics::fonts::{Font, GlyphAtlas};
use pixelflow_graphics::render::cell_grid::{
    CELL_STRIDE, CellAtlas, CellGridMetrics, CellGridPackedFrame, CellGridShape, CellGridSnapshot,
    CellGridView, GridCell,
};
use pixelflow_graphics::render::color::PlatformPixel;
use pixelflow_graphics::render::frame::Frame;
use pixelflow_graphics::render::renderer::{self, RenderRequest};
use pixelflow_graphics::render::scene::{Scene, compile_platform_cell_grid};
use std::sync::{Arc, Barrier, mpsc};

const FONT: &[u8] = include_bytes!("../assets/DejaVuSansMono-Fallback.ttf");
const BORDER: [f32; 4] = [0.1, 0.2, 0.3, 1.];
const COLS: usize = 19;
const ROWS: usize = 5;

/// A grid of text, and the size it is drawn at.
#[derive(Clone, Copy)]
struct Page {
    text: &'static str,
    cell: [f32; 2],
    scale: f32,
}

const ASCII: &str = " !\"#$%&'()*+,-./0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_`\
                     abcdefghijklmnopqrstuvwxyz{|}~";
const PAGE: Page = Page {
    text: ASCII,
    cell: [10., 16.],
    scale: 1.,
};

impl Page {
    fn atlas(self) -> GlyphAtlas {
        GlyphAtlas::new(self.cell[1], self.scale, 128)
    }

    fn cells(self, atlas: &mut GlyphAtlas, font: &Font) -> Arc<Vec<f32>> {
        let mut out = vec![0.; COLS * ROWS * CELL_STRIDE];
        let text: Vec<char> = self.text.chars().cycle().take(COLS * ROWS).collect();
        for (row, line) in out
            .as_chunks_mut::<{ COLS * CELL_STRIDE }>()
            .0
            .iter_mut()
            .zip(text.chunks(COLS))
        {
            GridCell::write_row(
                row,
                line.iter().map(|&ch| GridCell {
                    origin: atlas.uv(font, ch),
                    foreground: [1., 0.8, 0.6, 1.],
                    background: [0., 0.1, 0.2, 1.],
                }),
            );
        }
        Arc::new(out)
    }

    fn shape(self, atlas: &GlyphAtlas) -> CellGridShape {
        let px = |cells: usize, cell: f32| (cells as f32 * cell * self.scale).ceil() as u32 + 3;
        CellGridShape {
            cols: COLS as u32,
            rows: ROWS as u32,
            atlas_width: atlas.width() as u32,
            atlas_height: atlas.height() as u32,
            frame_w: px(COLS, self.cell[0]),
            frame_h: px(ROWS, self.cell[1]),
        }
    }

    fn metrics(self, atlas: &GlyphAtlas) -> CellGridMetrics {
        CellGridMetrics {
            cell_w: self.cell[0],
            cell_h: self.cell[1],
            density: self.scale,
            scale: self.scale,
            tile_w: atlas.tile_px() as u32,
            tile_h: atlas.tile_px() as u32,
        }
    }

    fn frame(self, atlas: &GlyphAtlas, snapshot: CellGridSnapshot) -> Drawable {
        let shape = self.shape(atlas);
        Drawable {
            frame: CellGridView::default().frame(shape, self.metrics(atlas), snapshot),
            extent: [shape.frame_w as usize, shape.frame_h as usize],
        }
    }

    /// A frame whose tiles nobody has computed.
    fn cold(self, font: &Font) -> Drawable {
        let mut atlas = self.atlas();
        let cells = self.cells(&mut atlas, font);
        let atlas_table = atlas.table().into();
        self.frame(
            &atlas,
            CellGridSnapshot {
                cells,
                atlas: atlas_table,
                border: BORDER,
            },
        )
    }

    /// The pixels of this page over an atlas baked at pixel centers.
    fn eager(self, font: &Font) -> Vec<u32> {
        self.eager_bands(font, 16)
    }

    /// The pixels of this page over an eager atlas, collapsed in bands of `rows`.
    fn eager_bands(self, font: &Font, rows: usize) -> Vec<u32> {
        let mut atlas = self.atlas();
        let cells = self.cells(&mut atlas, font);
        let (width, tile) = (atlas.width(), atlas.tile_px());
        let mut texels = vec![0.; width * atlas.height()];
        for ch in self.text.chars() {
            let (u, v) = atlas.uv(font, ch);
            let glyph = font
                .glyph_kernel_scaled(ch, tile as f32)
                .expect("a glyph for every character");
            let baked = Lattice::frame(tile, tile).bake(
                &pixelflow_graphics::render::at_pixel_centers(&glyph.kernel()),
            );
            for (row, line) in baked.buffer().chunks_exact(tile).enumerate() {
                let at = (v as usize + row) * width + u as usize;
                texels[at..at + tile].copy_from_slice(line);
            }
        }
        let atlas_table = CellAtlas::Texels(Arc::new(texels));
        let drawable = self.frame(
            &atlas,
            CellGridSnapshot {
                cells,
                atlas: atlas_table,
                border: BORDER,
            },
        );
        drawable.bands(rows)
    }
}

struct Drawable {
    frame: CellGridPackedFrame,
    extent: [usize; 2],
}

impl Drawable {
    /// Draw `rows` at a time on this thread, from the bottom up.
    fn bands(&self, rows: usize) -> Vec<u32> {
        let [w, h] = self.extent;
        let mut out = vec![0; w * h];
        for (i, band) in out.chunks_mut(w * rows).enumerate().rev() {
            let y0 = i * rows;
            let band_rows = band.len() / w;
            self.frame.prepare_rows(y0, band_rows);
            pixelflow_core::Lattice::from_buffer(IndexRange::new(0, 0, w, band_rows), band)
                .collapse(&self.frame.manifold_at(y0));
        }
        out
    }

    fn scene(self, threads: usize) -> Vec<u32> {
        let [w, h] = self.extent.map(|n| n as u32);
        let (reply, drawn) = mpsc::channel();
        let (renderer, _seat) = renderer::start(RunQueue::shared(), threads, reply);
        renderer
            .send(Message::Data(RenderRequest {
                scene: Scene::from(self.frame),
                frame: Frame::<PlatformPixel>::new(w, h),
                meta: (),
            }))
            .expect("a renderer");
        let mut out = drawn.recv().expect("a frame").frame;
        out.as_u32_slice_mut().to_vec()
    }
}

// The code cache and the allocator are counted across the process, so these
// run one after another.
#[test]
fn frames_compute_the_tiles_they_draw() {
    let font = Font::parse(FONT).expect("parse font");
    every_way_of_drawing_fills_first(&font);
    any_band_fills_the_cells_it_samples(&font);
    many_threads_draw_one_cold_frame(&font);
    glyphs_added_and_growth_during_a_frame(&font);
    a_ready_frame_allocates_nothing(&font);
}

fn every_way_of_drawing_fills_first(font: &Font) {
    let expected = PAGE.eager(font);
    for threads in [1, 4] {
        assert!(PAGE.cold(font).scene(threads) == expected, "{threads}");
    }
    assert!(PAGE.cold(font).bands(16) == expected, "one band at a time");

    let mut atlas = PAGE.atlas();
    let cells = PAGE.cells(&mut atlas, font);
    let shape = PAGE.shape(&atlas);
    let animated = compile_platform_cell_grid(shape, BORDER);
    let params = animated.params(&PAGE.metrics(&atlas));
    let frame = animated.frame(&params, cells, atlas.table());
    let extent = [shape.frame_w as usize, shape.frame_h as usize];
    assert!(Drawable { frame, extent }.bands(16) == expected, "uniforms");
}

fn any_band_fills_the_cells_it_samples(font: &Font) {
    for (cell, scale) in [([9.7, 7.3], 1.25), ([5., 11.], 1.), ([6.1, 5.9], 1.7)] {
        let page = Page {
            cell,
            scale,
            ..PAGE
        };
        for rows in [1, 7] {
            let expected = page.eager_bands(font, rows);
            assert!(
                page.cold(font).bands(rows) == expected,
                "{rows} rows at a time, cells of {cell:?} at {scale}"
            );
        }
    }
}

fn many_threads_draw_one_cold_frame(font: &Font) {
    const THREADS: usize = 8;
    // A size of its own, so the code is cold as well.
    let page = Page {
        cell: [8., 13.],
        ..PAGE
    };
    let cold = page.cold(font);
    let start = Barrier::new(THREADS);
    let drawn: Vec<_> = std::thread::scope(|scope| {
        let threads: Vec<_> = (0..THREADS)
            .map(|_| {
                scope.spawn(|| {
                    start.wait();
                    cold.bands(16)
                })
            })
            .collect();
        threads.into_iter().map(|t| t.join().unwrap()).collect()
    });
    let expected = page.eager(font);
    assert!(drawn.into_iter().all(|pixels| pixels == expected));
}

fn glyphs_added_and_growth_during_a_frame(font: &Font) {
    let mut atlas = GlyphAtlas::new(16., 1., 16);
    let first = Page {
        text: "abcdefg",
        ..PAGE
    };
    let later = Page {
        text: "hijklmno",
        ..PAGE
    };
    let grown = Page {
        text: "abcABCDEFGHIJKLMNOPQRSTUVWXYZ",
        ..PAGE
    };
    let show = |page: Page, atlas: &mut GlyphAtlas| {
        let cells = page.cells(atlas, font);
        let table: Arc<TileTable> = atlas.table();
        let snapshot = CellGridSnapshot {
            cells,
            atlas: table.into(),
            border: BORDER,
        };
        page.frame(atlas, snapshot)
    };
    let expected = [first, later, grown].map(|page| page.eager(font));
    let start = Barrier::new(3);
    let frame = show(first, &mut atlas);
    std::thread::scope(|scope| {
        for _ in 0..2 {
            scope.spawn(|| {
                start.wait();
                for _ in 0..20 {
                    assert!(frame.bands(16) == expected[0], "a frame in flight changed");
                }
            });
        }
        start.wait();
        let epoch = atlas.epoch();
        let held = atlas.table();
        let added = show(later, &mut atlas);
        assert!(Arc::ptr_eq(&held, &atlas.table()) && atlas.epoch() == epoch);
        let larger = show(grown, &mut atlas);
        assert!(!Arc::ptr_eq(&held, &atlas.table()) && atlas.epoch() > epoch);
        assert!(larger.bands(16) == expected[2], "after growth");
        assert!(added.bands(16) == expected[1], "the table before growth");
    });
}

fn a_ready_frame_allocates_nothing(font: &Font) {
    let drawable = PAGE.cold(font);
    let expected = drawable.bands(16);
    let [w, h] = drawable.extent;
    let mut out = vec![0; w * h];
    let counted = allocations_during(|| {
        for (i, band) in out.chunks_mut(w * 16).enumerate() {
            let y0 = i * 16;
            let band_rows = band.len() / w;
            drawable.frame.prepare_rows(y0, band_rows);
            pixelflow_core::Lattice::from_buffer(IndexRange::new(0, 0, w, band_rows), band)
                .collapse(&drawable.frame.manifold_at(y0));
        }
    });
    assert_eq!(counted, 0);
    assert!(out == expected);

    // Binding the next frame's cells to the same table is free as well.
    let mut atlas = PAGE.atlas();
    let cells = PAGE.cells(&mut atlas, font);
    let (shape, metrics) = (PAGE.shape(&atlas), PAGE.metrics(&atlas));
    let mut fixed = CellGridView::default();
    let animated = compile_platform_cell_grid(shape, BORDER);
    let params = animated.params(&metrics);
    let mut bind = || {
        let snapshot = CellGridSnapshot {
            cells: Arc::clone(&cells),
            atlas: atlas.table().into(),
            border: BORDER,
        };
        drop(fixed.frame(shape, metrics, snapshot));
        drop(animated.frame(&params, Arc::clone(&cells), atlas.table()));
    };
    bind();
    assert_eq!(allocations_during(bind), 0);
}
