//! Release benchmark on the actual drawable storage, without presentation or vsync.
use super::game::{Bend, Game};
use super::*;
use actor_scheduler::{Message, RunQueue};
use pixelflow_graphics::render::Frame;
use pixelflow_graphics::render::renderer::{self, RenderRequest};
use pixelflow_graphics::render::scene::Scene;
use pixelflow_runtime::{
    api::public::ColorSpace,
    platform::{PlatformFrame, PlatformMemory},
};
use std::time::Duration;
use std::time::Instant;

const WARMUP: usize = 30;
const TRACE: usize = 300;
const FRAMES: usize = 3 * TRACE;

fn samples(label: &str, mut times: Vec<Duration>) {
    times.sort_unstable();
    let ms = |n: usize| times[(times.len() * n).div_ceil(100) - 1].as_secs_f64() * 1000.;
    eprintln!("{label}: median {:.4} ms, p95 {:.4} ms", ms(50), ms(95));
}

fn surface([w, h]: [u32; 2]) -> PlatformFrame {
    let (data, pitch) = PlatformMemory::new(w, h, ColorSpace::Srgb);
    Frame::from_memory(data, w, h, pitch)
}

fn advance(game: &mut Game, i: usize) {
    if i.is_multiple_of(100) {
        *game = Game::new(i / 100);
    }
    game.bend = [Bend::Flat, Bend::Up, Bend::Down][(i / 25) % 3];
    if i.is_multiple_of(40) {
        game.hop(1);
    }
    game.step();
    game.step();
}

#[test]
#[ignore = "release benchmark on a physical Metal device"]
fn foldlight_backend_bench() {
    let workers = EngineConfig::default().performance.render_threads;
    let (reply, frames) = std::sync::mpsc::channel();
    let (renderer, _seat) = renderer::start(RunQueue::shared(), workers, reply);
    let render = |scene, frame| -> PlatformFrame {
        let request = RenderRequest {
            scene,
            frame,
            meta: (),
        };
        let sent = renderer.send(Message::Data(request));
        sent.expect("the renderer is running");
        frames.recv().expect("the frame comes back").frame
    };
    for extent in [SIZE, SIZE.map(|v| v * 2)] {
        eprintln!("{extent:?}, {workers} CPU workers, {FRAMES} frames");
        let start = Instant::now();
        let (color, params) = field(extent);
        let build = start.elapsed();
        let lattice = Lattice::new(extent);
        let start = Instant::now();
        let mut cpu = Shader {
            program: lattice.compile_scene(&color, params).expect("CPU compile"),
            extent,
        };
        let cpu_setup = start.elapsed();
        let start = Instant::now();
        let mut gpu = Shader {
            program: lattice
                .on(pixelflow_core::Metal)
                .compile_scene(&color, params)
                .expect("Metal compile"),
            extent,
        };
        eprintln!(
            "field {build:?}, CPU compile {cpu_setup:?}, Metal compile and tables {:?}",
            start.elapsed()
        );
        let mut a = surface(extent);
        let mut b = surface(extent);
        let trace = (0..WARMUP).chain((0..FRAMES).map(|i| i % TRACE));
        let mut game = Game::new(0);
        let mut cpu_times = Vec::with_capacity(FRAMES);
        let mut gpu_times = Vec::with_capacity(FRAMES);
        let mut execution = Vec::with_capacity(FRAMES);
        for (j, i) in trace.clone().enumerate() {
            advance(&mut game, i);
            let start = Instant::now();
            a = render(cpu.draw(&game), a);
            let wall = start.elapsed();
            if j == 0 {
                eprintln!("first CPU {wall:?}");
            }
            if j >= WARMUP {
                cpu_times.push(wall);
            }
        }
        for (j, i) in trace.enumerate() {
            advance(&mut game, i);
            let start = Instant::now();
            let Scene::Metal(frame) = gpu.draw(&game) else {
                panic!("expected a Metal scene")
            };
            let (data, timing) = b
                .data
                .render_metal(&mut frame.program())
                .expect("Metal dispatch");
            b.data = data;
            drop(frame);
            let gpu_wall = start.elapsed();
            if j == 0 {
                eprintln!("first Metal {gpu_wall:?}");
            }
            if j < WARMUP {
                continue;
            }

            gpu_times.push(gpu_wall);
            execution.push(timing.execution);
        }
        // Checkpoints run outside both timing loops, including CPU access to GPU output.
        for i in 0..TRACE {
            advance(&mut game, i);
            if i.is_multiple_of(50) {
                a = render(cpu.draw(&game), a);
                b = render(gpu.draw(&game), b);
                assert_colors(a.as_bytes(), a.pitch(), b.as_bytes(), b.pitch(), a.width);
            }
        }
        samples("CPU wall", cpu_times);
        samples("Metal wall", gpu_times);
        samples("GPU execution", execution);
    }
}

fn assert_colors(a: &[u8], ap: usize, b: &[u8], bp: usize, width: usize) {
    assert_eq!(a.len() / ap, b.len() / bp);
    for (row, (x, y)) in a
        .chunks_exact(4 * ap)
        .zip(b.chunks_exact(4 * bp))
        .enumerate()
    {
        for (i, (u, v)) in x[..4 * width].iter().zip(y).enumerate() {
            // Allow a rounding boundary in conversion to 8-bit color.
            assert!(
                u.abs_diff(*v) <= 1,
                "pixel ({}, {row}) channel {}: CPU {u}, Metal {v}",
                i / 4,
                i % 4
            );
        }
    }
}

#[test]
fn metal_surface_matches_cpu() {
    for extent in [SIZE, SIZE.map(|n| n * 2), [1000, 640]] {
        compare_surfaces(extent);
    }
}

fn compare_surfaces(extent: [u32; 2]) {
    use pixelflow_graphics::render::{Frame, color::PlatformPixel, scene::RenderTarget};
    use pixelflow_runtime::{api::public::ColorSpace, platform::PlatformMemory};
    let [w, h] = extent;
    let mut cpu = Shader::new(Lattice::new(extent));
    let mut gpu = Shader::new(Lattice::new(extent).on(pixelflow_core::Metal));
    let mut pixels = Frame::<PlatformPixel>::new(w, h);
    let (memory, pitch) = PlatformMemory::new(w, h, ColorSpace::Srgb);
    let mut surface = Frame::from_memory(memory, w, h, pitch);
    let mut game = Game::new(0);
    let first = gpu.draw(&game);
    game.offset = 12.;
    game.time = 1.5;
    let second = gpu.draw(&game);
    for (state, scene) in [(Game::new(0), first), (game, second)] {
        cpu.draw(&state).render(&mut pixels);
        surface = PlatformMemory::render_scene(surface, &scene);
        assert_colors(
            pixels.as_bytes(),
            pixels.pitch(),
            surface.as_bytes(),
            surface.pitch(),
            w as usize,
        );
    }
}
