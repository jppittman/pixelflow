//! Cold / zoom / re-warm cost of warming printable ASCII into a `GlyphAtlas`,
//! the measurement behind `docs/results/2026-10-26-font-reuse-policy.md`, or
//! the cost of a first frame that computes the same 95 tiles itself.
//!
//! Run: `cargo run --release -p pixelflow-graphics --example glyph_reuse_probe -- [density] [threads]`
//!
//! With `threads` it draws a 200×60 grid of ASCII on that many threads, whose
//! grid program is already compiled, and prints the first frame, a frame with
//! every tile ready, and a ready frame whose atlas has a tile nobody drew.
//! Compare the first frame with a process that warms the atlas instead.

use actor_scheduler::{Message, RunQueue};
use pixelflow_graphics::fonts::{Font, GlyphAtlas};
use pixelflow_graphics::render::cell_grid::{CELL_STRIDE, CellGridMetrics, CellGridShape};
use pixelflow_graphics::render::color::PlatformPixel;
use pixelflow_graphics::render::frame::Frame;
use pixelflow_graphics::render::renderer::{self, RenderRequest};
use pixelflow_graphics::render::scene::{Scene, compile_platform_cell_grid};
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

const COLS: u32 = 200;
const ROWS: u32 = 60;
const CELL: [f32; 2] = [10., 16.];
const READY_FRAMES: usize = 60;

fn main() {
    let font = Font::parse(include_bytes!("../assets/DejaVuSansMono-Fallback.ttf")).unwrap();
    let mut args = std::env::args().skip(1);
    let density: f32 = args.next().map_or(1.0, |s| s.parse().unwrap());
    match args.next() {
        None => warm(&font, density),
        Some(threads) => first_frame(&font, density, threads.parse().unwrap()),
    }
}

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1e3
}

fn warm(font: &Font, density: f32) {
    let t = Instant::now();
    let mut a = GlyphAtlas::new(16.0, density, 128);
    a.warm(font, ' '..='~');
    let cold = t.elapsed();
    let t = Instant::now();
    let mut b = GlyphAtlas::new(16.0, density * 1.125, 128);
    b.warm(font, ' '..='~');
    let zoom = t.elapsed();
    let t = Instant::now();
    let mut c = GlyphAtlas::new(16.0, density, 128);
    c.warm(font, ' '..='~');
    let rewarm = t.elapsed();
    println!(
        "cold {:.1} ms  zoom {:.1} ms  rewarm {:.1} ms",
        ms(cold),
        ms(zoom),
        ms(rewarm)
    );
}

fn first_frame(font: &Font, density: f32, threads: usize) {
    let mut atlas = GlyphAtlas::new(CELL[1], density, 128);
    let shape = CellGridShape {
        cols: COLS,
        rows: ROWS,
        atlas_width: atlas.width() as u32,
        atlas_height: atlas.height() as u32,
        frame_w: (COLS as f32 * CELL[0] * density) as u32,
        frame_h: (ROWS as f32 * CELL[1] * density) as u32,
    };
    let program = compile_platform_cell_grid(shape, [0., 0., 0., 1.]);
    let params = program.params(&CellGridMetrics {
        cell_w: CELL[0],
        cell_h: CELL[1],
        density,
        scale: density,
        tile_w: atlas.tile_px() as u32,
        tile_h: atlas.tile_px() as u32,
    });
    let scene = |atlas: &GlyphAtlas, mut uv: Box<dyn FnMut(usize) -> (f32, f32) + '_>| {
        let mut cells = vec![0.5; shape.cells_len()];
        for (i, cell) in cells
            .as_chunks_mut::<CELL_STRIDE>()
            .0
            .iter_mut()
            .enumerate()
        {
            (cell[0], cell[1]) = uv(i);
        }
        Scene::from(program.frame(&params, Arc::new(cells), atlas.table()))
    };
    let (reply, drawn) = mpsc::channel();
    let (renderer, _seat) = renderer::start(RunQueue::shared(), threads, reply);
    let mut spare = Some(Frame::<PlatformPixel>::new(shape.frame_w, shape.frame_h));
    let mut draw = |scene: &Scene| {
        let request = RenderRequest {
            scene: scene.clone(),
            frame: spare.take().expect("the last frame came back"),
            meta: (),
        };
        renderer.send(Message::Data(request)).expect("a renderer");
        spare = Some(drawn.recv().expect("a frame").frame);
    };
    let blank = atlas.blank_uv();
    let empty = scene(&atlas, Box::new(|_| blank));
    for _ in 0..3 {
        draw(&empty);
    }

    let t = Instant::now();
    let origins: Vec<_> = (' '..='~').map(|ch| atlas.uv(font, ch)).collect();
    let assign = t.elapsed();
    let text = scene(&atlas, Box::new(|i| origins[i % origins.len()]));
    let t = Instant::now();
    draw(&text);
    let first = t.elapsed();
    let mut ready = || {
        let mut times: Vec<_> = (0..READY_FRAMES)
            .map(|_| {
                let t = Instant::now();
                draw(&text);
                t.elapsed()
            })
            .collect();
        times.sort();
        ms(times[READY_FRAMES / 2])
    };
    let complete = ready();
    let _undrawn = atlas.uv(font, 'é');
    println!(
        "assign {:.2} ms  first {:.1} ms  ready {complete:.3} ms  ready with a tile undrawn {:.3} ms",
        ms(assign),
        ms(first),
        ready()
    );
}
