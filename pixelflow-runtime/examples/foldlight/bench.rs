//! Release benchmark on the actual drawable storage, without presentation or vsync.
use super::*;
use pixelflow_graphics::render::{Frame, scene::RenderTarget};
use pixelflow_runtime::{
    api::public::ColorSpace,
    platform::{PlatformFrame, PlatformMemory},
};
use std::time::Duration;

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
            a = PlatformMemory::render_scene(a, &cpu.draw(&game), workers);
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
                a = PlatformMemory::render_scene(a, &cpu.draw(&game), workers);
                b = PlatformMemory::render_scene(b, &gpu.draw(&game), workers);
                assert_colors(a.as_bytes(), a.pitch(), b.as_bytes(), b.pitch(), a.width);
            }
        }
        samples("CPU wall", cpu_times);
        samples("Metal wall", gpu_times);
        samples("GPU execution", execution);
    }
}
