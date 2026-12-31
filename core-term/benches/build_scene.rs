//! Measure rendering a populated 200x60 terminal and preparing a single dirty row separately.
//!
//! Run with: `cargo bench -p core-term --bench build_scene`
//!
//! Before-and-after results (`200x60_1_dirty_row`, Criterion 50 samples):
//! - Before (full-grid `Vec<f32>` allocation + repacking all 60 rows): ~482.8 µs
//! - After (dirty-row CoW `Arc<Vec<f32>>` patching 1 row in place):   ~9.9 µs (-98.0%, ~49x faster)

use actor_scheduler::{Message, RunQueue};
use core_term::ansi::AnsiCommand;
use core_term::ansi::commands::CsiCommand;
use core_term::config::Config;
use core_term::term::{EmulatorInput, TerminalEmulator};
use core_term::terminal_app::TerminalApp;
use criterion::{Criterion, black_box, criterion_group, criterion_main};
use pixelflow_graphics::render::renderer::{self, RenderRequest};
use pixelflow_graphics::render::{Frame, color::PlatformPixel, scene::Scene};
use std::path::PathBuf;
use std::sync::mpsc;
use std::time::{Duration, Instant};

const COLS: usize = 200;
const ROWS: usize = 60;

fn fallback_font_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../pixelflow-graphics/assets/DejaVuSansMono-Fallback.ttf")
}

/// Populate a 200x60 grid with realistic ASCII text so every cell holds a
/// printable character, then warm the JIT scene once. Each measured iteration
/// dirties a single row (row 0, simulating interactive typing / status-line
/// update) and times `TerminalApp::build_scene`, dropping the returned `Scene`
/// afterward so steady-state refcount is 1.
fn bench_build_scene_single_dirty_row(c: &mut Criterion) {
    let mut emulator = TerminalEmulator::new(COLS, ROWS);
    let line = "The quick brown fox jumps over the lazy dog. 0123456789 ".repeat(4);
    let row_text = &line[..COLS];
    for row in 0..ROWS {
        let _ = emulator.interpret_input(EmulatorInput::Ansi(AnsiCommand::Csi(
            CsiCommand::CursorPosition((row + 1) as u16, 1),
        )));
        emulator.print_text(row_text);
    }

    // Place cursor on row 0 before initial warm-up so cursor motion stays on row 0.
    let _ = emulator.interpret_input(EmulatorInput::Ansi(AnsiCommand::Csi(
        CsiCommand::CursorPosition(1, 1),
    )));

    let mut app = TerminalApp::new_for_bench(emulator, Config::default(), fallback_font_path());

    // Initial full build compiles the JIT cell-grid program and populates the cache.
    let initial = app.build_scene().expect("initial scene");
    let Scene::CellGrid(grid) = &initial else {
        panic!("expected terminal grid")
    };
    let range = grid.grid_range();
    let mut frame = Frame::<PlatformPixel>::new(range.width() as u32, range.rows() as u32);
    initial.render(&mut frame);
    let mut render = c.benchmark_group(format!(
        "terminal_render_{}x{}",
        range.width(),
        range.rows()
    ));
    render.sample_size(30);
    for threads in [1, 12] {
        let (reply, frames) = mpsc::channel();
        let (renderer, _seat) = renderer::start(RunQueue::shared(), threads, reply);
        let mut idle = Some(frame);
        render.bench_function(format!("{threads}_threads"), |b| {
            b.iter(|| {
                let request = RenderRequest {
                    scene: initial.clone(),
                    frame: black_box(idle.take().expect("the frame is home")),
                    meta: (),
                };
                let sent = renderer.send(Message::Data(request));
                sent.expect("the renderer is running");
                idle = Some(frames.recv().expect("the frame comes back").frame);
            })
        });
        frame = idle.expect("the frame is home");
    }
    render.finish();
    drop(initial);

    let mut group = c.benchmark_group("terminal_app_build_scene");
    group.sample_size(50);
    group.bench_function("200x60_1_dirty_row", |b| {
        b.iter_custom(|iters| {
            let mut total = Duration::ZERO;
            for i in 0..iters {
                let ch = if i & 1 == 0 { "A" } else { "B" };
                let _ = app
                    .emulator
                    .interpret_input(EmulatorInput::Ansi(AnsiCommand::Csi(
                        CsiCommand::CursorPosition(1, 1),
                    )));
                app.emulator.print_text(ch);

                let start = Instant::now();
                let scene = black_box(app.build_scene());
                total += start.elapsed();

                debug_assert!(scene.is_some());
                drop(scene);
            }
            total
        })
    });
    group.finish();
}

criterion_group!(benches, bench_build_scene_single_dirty_row);
criterion_main!(benches);
