//! Release-only measurement of alternative traversals of a real terminal snapshot.
use super::*;
use crate::ansi::{AnsiCommand, commands::CsiCommand};
use actor_scheduler::{Message, RunQueue};
use pixelflow_codegen::emit::CompiledKernel;
use pixelflow_codegen::jit_cache::FrameImages;
use pixelflow_graphics::render::renderer::{self, RenderRequest};
use pixelflow_graphics::render::{Frame, Pixel, color::PlatformPixel, packed::packed_kernel};
use pixelflow_ir::{LatticeShape, OpKind};
use pixelflow_search::runtime::tiles::{TilePlan, applications};
use std::time::Instant;

const COLS: usize = 200;
const ROWS: usize = 60;

struct Traversal<'a> {
    code: CompiledKernel,
    block: [usize; 2],
    inputs: [&'a [f32]; 2],
    axes: &'a [usize],
    pitch: usize,
    workers: usize,
}

impl Traversal<'_> {
    fn band(&self, band: &mut [u32], first: usize) {
        let [w, h] = self.block;
        let mut values = [0f32; 2];
        let mut origin = [0f32; 2];
        let pitch = self.pitch;
        for y in (0..band.len() / pitch).step_by(h) {
            for x in (0..pitch).step_by(w) {
                origin[0] = x as f32 + 0.5;
                origin[1] = (first + y) as f32 + 0.5;
                let index = [x / w, (first + y) / h];
                for (slot, &axis) in self.axes.iter().enumerate() {
                    values[slot] = index[axis] as f32;
                }
                let ctx = [
                    self.inputs[0].as_ptr(),
                    self.inputs[1].as_ptr(),
                    values.as_ptr(),
                    origin.as_ptr(),
                ];
                let dst = &mut band[y * pitch + x..][..(h - 1) * pitch + w];
                // SAFETY: the constructor checks both input lengths and slot
                // order. The block and origin live through the call. The
                // slice above contains every row of this compiled rectangle.
                unsafe { self.code.call(ctx.as_ptr(), dst.as_mut_ptr().cast(), pitch) }
            }
        }
    }
    fn render(&self, out: &mut [u32]) {
        if self.workers == 1 {
            return self.band(out, 0);
        }
        let size = out.len() / self.workers;
        std::thread::scope(|scope| {
            for (i, band) in out.chunks_mut(size).enumerate() {
                scope.spawn(move || self.band(band, i * size / self.pitch));
            }
        });
    }
}

#[test]
#[ignore = "terminal traversal benchmark, run with --release --ignored --nocapture"]
fn terminal_tile_search() {
    let mut emulator = TerminalEmulator::new(COLS, ROWS);
    let line = "The quick brown fox jumps over the lazy dog. 0123456789 ".repeat(4);
    for row in 0..ROWS {
        let _actions = emulator.interpret_input(EmulatorInput::Ansi(AnsiCommand::Csi(
            CsiCommand::CursorPosition((row + 1) as u16, 1),
        )));
        emulator.print_text(&line[..COLS]);
    }
    let config = Config::default();
    let [cw, ch] = [
        config.appearance.cell_width_px,
        config.appearance.cell_height_px,
    ];
    let mut app = TerminalApp::new_for_bench(
        emulator,
        config,
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../pixelflow-graphics/assets/DejaVuSansMono-Fallback.ttf"),
    );
    let scene = app.build_scene().expect("populated terminal");
    let [width, height] = [COLS * cw, ROWS * ch];
    let extent = [width as u32, height as u32];
    let mut reference = Frame::<PlatformPixel>::new(extent[0], extent[1]);
    scene.render(&mut reference);
    let cells = &app.cell_buffer.as_ref().expect("terminal cells").cells;
    let atlas = app.atlas.table().samples();
    let tile = app.atlas.tile_px() as u32;
    let shape = CellGridShape {
        cols: COLS as u32,
        rows: ROWS as u32,
        frame_w: extent[0],
        frame_h: extent[1],
        atlas_width: app.atlas.width() as u32,
        atlas_height: app.atlas.height() as u32,
    };
    let kernels = shape.specialized_channels(CellGridMetrics {
        scale: app.density,
        cell_w: cw as f32,
        cell_h: ch as f32,
        density: app.atlas.density(),
        tile_w: tile,
        tile_h: tile,
    });
    let kernel = packed_kernel(
        &kernels.channels.into(),
        PlatformPixel::packed_shifts().expect("packed terminal"),
    );
    #[cfg(feature = "metal-schedule-bench")]
    {
        let snapshot = kernels
            .inputs
            .cells
            .capture(kernel.clone(), cells.as_slice().into());
        let snapshot = kernels
            .inputs
            .atlas
            .capture(snapshot, atlas.as_slice().into());
        pixelflow_codegen::metal_bench::compare_pixels(
            "terminal",
            &snapshot,
            LatticeShape::new(extent),
        )
        .expect("terminal Metal schedule comparison");
    }
    let mut a = pixelflow_ir::ExprArena::new();
    let root = a.splice_term(kernel.term());
    let start = Instant::now();
    let alternatives = applications(&a, root, extent);
    let elapsed = start.elapsed();
    let plans: Vec<_> = alternatives
        .into_iter()
        .map(|choice| {
            if choice.plan.tile == extent {
                assert_eq!(choice.held, 0);
            }
            if choice.plan.tile == [cw as u32, ch as u32] {
                assert_eq!(choice.held, 10);
            }
            eprintln!(
                "{:?} retained {}/{} calls",
                choice.plan.tile, choice.held, choice.calls
            );
            choice.plan
        })
        .collect();
    eprintln!(
        "application search {} schedules {:?}, prior winner {:?}",
        plans.len(),
        elapsed,
        plans.iter().min_by_key(|p| p.cost).unwrap().tile
    );
    for plan in &plans {
        let TilePlan {
            work,
            tile,
            axes,
            cost,
            ..
        } = plan;
        // Keep the same [invocation, row, pixel] display as the old walk.
        let [constant, x, y, xy] =
            pixelflow_ir::operations::ROWS.map(|axes| work.counts().row(axes)[OpKind::Gather]);
        let gathers = [constant, y, x + xy];
        if *tile == [cw as u32, ch as u32] {
            assert_eq!(gathers, [10, 0, 4]);
        }
        eprintln!("tile {tile:?} axes {axes:?} gathers [outer,row,pixel]={gathers:?} cost={cost}");
    }
    assert!(
        plans
            .iter()
            .any(|p| p.tile == [cw as u32, ch as u32] && p.axes.len() == 2)
    );
    let mut shipping = Frame::<PlatformPixel>::new(extent[0], extent[1]);
    for workers in [1, 12] {
        let (reply, frames) = std::sync::mpsc::channel();
        let (renderer, _seat) = renderer::start(RunQueue::shared(), workers, reply);
        let draw = |frame| {
            let request = RenderRequest {
                scene: scene.clone(),
                frame,
                meta: (),
            };
            let sent = renderer.send(Message::Data(request));
            sent.expect("the renderer is running");
            frames.recv().expect("the frame comes back").frame
        };
        shipping = draw(shipping);
        assert_eq!(shipping.as_bytes(), reference.as_bytes());
        let runs = plans
            .iter()
            .map(|p| {
                let inputs = p
                    .arena
                    .buffers()
                    .iter()
                    .map(|d| {
                        let data = if kernels.inputs.cells.matches(d) {
                            cells.as_slice()
                        } else {
                            assert!(kernels.inputs.atlas.matches(d));
                            atlas.as_slice()
                        };
                        assert_eq!(data.len(), d.width as usize * d.height as usize);
                        data
                    })
                    .collect::<Vec<_>>()
                    .try_into()
                    .expect("two buffer slots");
                assert_eq!(p.axes.len(), p.arena.uniforms().len());
                assert!(p.axes.len() <= 2);
                let [w, h] = p.tile.map(|n| n as usize);
                let h = h.min(height / workers);
                assert_eq!(height % (workers * h), 0);
                assert_eq!(width % w, 0);
                let emitted = FrameImages::new(None)
                    .profile_extracted(
                        p.arena.term(p.root),
                        LatticeShape::new([w as u32, h as u32]),
                    )
                    .expect("emit tile");
                Traversal {
                    code: emitted.code,
                    inputs,
                    axes: &p.axes,
                    pitch: width,
                    block: [w, h],
                    workers,
                }
            })
            .collect::<Vec<_>>();
        let mut output = vec![0u32; width * height];
        for run in &runs {
            output.fill(0);
            run.render(&mut output);
            let bytes = reference
                .as_bytes()
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(u32::from_ne_bytes);
            let errors = bytes.zip(&output).filter(|(a, b)| a != *b).count();
            assert_eq!(
                errors, 0,
                "mismatched pixels {:?} {workers} workers",
                run.block
            );
        }
        let mut times = vec![vec![]; runs.len() + 1];
        for round in 0..40 {
            for step in 0..times.len() {
                let i = (round + step) % times.len();
                let start = Instant::now();
                if i == runs.len() {
                    shipping = draw(std::hint::black_box(shipping));
                } else {
                    runs[i].render(std::hint::black_box(&mut output));
                }
                times[i].push(start.elapsed());
            }
        }
        let mut baseline = times.pop().expect("shipping samples");
        baseline.sort();
        eprintln!(
            "{workers} workers shipping median {:?} p10 {:?} p90 {:?}",
            baseline[20], baseline[4], baseline[36]
        );
        for (p, mut samples) in plans.iter().zip(times) {
            samples.sort();
            eprintln!(
                "{workers} workers {:?} median {:?} p10 {:?} p90 {:?}",
                p.tile, samples[20], samples[4], samples[36]
            );
        }
    }
}
