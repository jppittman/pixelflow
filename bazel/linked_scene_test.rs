//! Keep this test alone in its process. Compiler counters are global.
use pixelflow_graphics::render::{
    Frame,
    color::PlatformPixel,
    scene::{CpuScene, Scene, SceneProgram},
};
use std::sync::Arc;

fn requests() -> [u64; 5] {
    let search = pixelflow_search::runtime::saturation_cache_stats();
    let jit = pixelflow_codegen::jit_cache::stats();
    [
        search.hits,
        search.misses as u64,
        jit.hits as u64,
        jit.misses as u64,
        pixelflow_codegen::emit::emission_count() as u64,
    ]
}

pub(crate) fn tables(ink: f32) -> [Arc<Vec<f32>>; 2] {
    [Arc::new(vec![0.25; 2]), Arc::new(vec![ink; 4])]
}

pub(crate) fn bind(
    program: &mut dyn SceneProgram<2>,
    values: [f32; 2],
    tables: &[Arc<Vec<f32>>; 2],
) -> Scene {
    let [mask, ink] = program.inputs() else {
        panic!("expected mask and ink");
    };
    let args = [
        ink.snapshot(Arc::clone(&tables[1])),
        mask.snapshot(Arc::clone(&tables[0])),
    ];
    program.bind_with_inputs(values, &args)
}

fn render(scene: &Scene, size: [u32; 2]) -> Vec<PlatformPixel> {
    let mut frame = Frame::new(size[0], size[1]);
    scene.render(&mut frame, 2);
    frame.as_slice().to_vec()
}

fn draw(program: &mut CpuScene<2>, size: [u32; 2], args: [f32; 2]) -> Vec<PlatformPixel> {
    render(&bind(program, args, &tables(0.125)), size)
}

fn check_ink_pass() {
    use pixelflow_core::{DiscreteParam, Lattice, Uniform};

    let source = DiscreteParam::new([64, 32]);
    let gain = Uniform::new(1.);
    let [pass, folded] =
        ink_pass::link(&[gain], &[source], |_| panic!("unexpected capture")).unwrap();
    let frame = |ink, scale| {
        let mut args = pass.block();
        args.set(gain, scale).unwrap();
        pass.with_inputs(&[source.snapshot(Arc::new(vec![ink; 64 * 32]))])
            .with_uniforms(&args)
    };
    let held = frame(0.25, 0.5);
    let changed = frame(0.5, 2.);
    let grid = Lattice::new([64, 32]);
    assert_eq!(grid.collapse(&changed).buffer(), &[1.; 64 * 32]);
    assert_eq!(grid.collapse(&held).buffer(), &[0.125; 64 * 32]);
    for scale in [0.25, 1.5] {
        let mut args = folded.block();
        args.set(gain, scale).unwrap();
        let result = grid.collapse(&folded.with_uniforms(&args));
        for (j, &sample) in result.buffer().iter().enumerate() {
            let x = (j % 64) as f32 + 0.5 + scale;
            let y = (j / 64) as f32 + 0.5;
            let wave = |v: f32| v.sin().sin().sin();
            let expected = (0..8)
                .map(|i| wave(x - i as f32) * wave(y - i as f32))
                .sum::<f32>();
            assert!((sample - expected).abs() < 0.001, "{sample} vs {expected}");
        }
    }
}

fn check_controls() {
    use pixelflow_graphics::ui::{Hit, Id};

    let button = super::button();
    let before = requests();
    let picker = controls::link(0, &button).unwrap();
    let hit = Hit::Button(Id::new(7));
    assert_eq!(picker.sample(&[[0., 0.], [3., 0.]]), [hit, Hit::Pass]);
    assert_eq!(picker.sample(&[[0., 2.], [1., 0.]]), [Hit::Pass, hit]);
    assert_eq!(requests(), before);
}

fn check_soundtrack() {
    use pixelflow_runtime::audio::Start;
    use std::time::Instant;

    let start = Start::whole();
    let score = super::score(&start);
    let before = requests();
    let linked = soundtrack::link(score).unwrap();
    let now = Instant::now();
    start.play_at(now);
    for hz in [44_100_u32, 48_000, 96_000] {
        let mut sink = linked.prepare(hz.try_into().unwrap());
        // Cross a full audio block and a short tail at every device rate.
        let mut output = [0.; 259];
        sink.render(now, &mut output);
        for (index, sample) in output.into_iter().enumerate() {
            let expected = index as f32 / hz as f32;
            assert!(
                (sample - expected).abs() <= 1e-7,
                "rate {hz} sample {index}: {sample}"
            );
        }
        assert_eq!(requests(), before, "audio at {hz} Hz");
    }
}

#[cfg_attr(test, test)]
#[unsafe(no_mangle)]
pub extern "C" fn link_resize_change_count_and_animate_without_compiling() {
    let before = requests();
    let registry = pixelflow_codegen::linker::LinkRegistry::global();
    let installed = registry.len();
    check_ink_pass();
    check_controls();
    check_soundtrack();
    let fixed = fixed_scene::link().unwrap();
    let adaptive = adaptive_scene::link().unwrap();
    let size = [129, 7];
    assert!(fixed.schedule([130, 7]).is_err());
    assert!(adaptive.schedule(size).is_err());
    assert!(adaptive.schedule_with(size, &[(1, 2.)]).is_err());
    assert!(adaptive.schedule_with([0, 7], &[(0, 2.)]).is_err());
    let mut original = fixed.schedule(size).unwrap();
    let mut resized = adaptive.schedule_with(size, &[(0, 2.)]).unwrap();
    let initial = draw(&mut original, size, [2., 0.]);
    assert!(initial == draw(&mut resized, size, [2., 0.]));
    assert_eq!(initial[0].g(), 31);
    let fit = fit_scene::link().unwrap();
    let mut scaled = fit.schedule_with([258, 14], &[(0, 2.)]).unwrap();
    let pixels = draw(&mut scaled, [258, 14], [2., 0.]);
    // The last pixel in each row crosses a page boundary. Scale around
    // pixel centers rather than snapping to the reference pixel grid.
    for (i, pixel) in pixels.iter().enumerate() {
        let x = (i % 258) as f32 * 0.5 + 0.25;
        let y = (i / 258) as f32 * 0.5 + 0.25;
        assert_eq!(pixel.r(), ((2. * x + 1.) * 255. / 1024.) as u8);
        assert_eq!(pixel.b(), (y * 255. / 32.) as u8);
    }
    for scene in [&mut original, &mut resized] {
        let held = bind(scene, [2., 0.], &tables(0.125));
        let changed = bind(scene, [2., 0.], &tables(0.5));
        assert_eq!(render(&changed, size)[0].g(), 127);
        assert!(render(&held, size) == initial);
    }
    let next = draw(&mut resized, size, [2., 1.]);
    assert!(next != initial);
    assert!(next == draw(&mut original, size, [2., 1.]));
    for extent in [[257, 15], [63, 3], size] {
        let mut program = adaptive.schedule_with(extent, &[(0, 4.)]).unwrap();
        let pixels = draw(&mut program, extent, [4., 0.]);
        let stride = extent[0] as usize;
        for (i, pixel) in pixels.iter().enumerate() {
            let x = i % stride;
            let y = i / stride;
            // Pixel centers give sum(x + 0.5 + i, i = 0..4) = 4x + 8.
            let red = ((4 * x + 8) * 255 / 1024).min(255) as u8;
            assert_eq!(pixel.r(), red, "x={x}, y={y}");
            assert_eq!(pixel.b(), ((2 * y + 1) * 255 / 64) as u8);
        }
    }
    assert!(initial == draw(&mut resized, size, [2., 0.]));
    // A second copy cannot replace entries in a retained schedule.
    let second = adaptive_scene::link().unwrap();
    let mut other = second.schedule_with(size, &[(0, 2.)]).unwrap();
    assert!(initial == draw(&mut other, size, [2., 0.]));
    assert!(next == draw(&mut resized, size, [2., 1.]));
    assert_eq!(registry.len(), installed);
    assert_eq!(requests(), before);
}

#[cfg(target_arch = "wasm32")]
mod canvas {
    use super::*;
    use pixelflow_codegen::webgpu::{Program, Surface};

    // A missing capture must be rejected even if the browser has no device.
    #[unsafe(no_mangle)]
    pub extern "C" fn reject_invalid_surface_capture() {
        let captures = [std::sync::Arc::from([1.0_f32])];
        for (index, len) in [(1, 1), (0, 2)] {
            let image = [0_u32, 0, index, len].map(u32::to_le_bytes);
            let Err(error) = Program::resident(image.as_flattened(), &[], &captures) else {
                panic!("invalid surface capture accepted")
            };
            assert_eq!(error.to_string(), "invalid surface capture");
        }
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn raster_only_frame() {
        let library = adaptive_scene::link().unwrap();
        let mut raster = library
            .schedule_with([129, 7], &[(0, 4.)])
            .unwrap()
            .raster_only();
        let scene = bind(&mut raster, [4., 0.], &tables(0.125));
        let Scene::Packed(frame) = &scene else {
            panic!()
        };
        assert!(!frame.present(&mut Surface::new()));
        assert_eq!(render(&scene, [129, 7])[0].g(), 31);
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn canvas_frames() -> u32 {
        present(adaptive_scene::link().unwrap())
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn fitted_frames() -> u32 {
        present(fit_scene::link().unwrap())
    }

    fn present(library: pixelflow_graphics::render::scene::SceneLibrary<2>) -> u32 {
        let before = requests();
        let mut target = Surface::new();
        let mut draws = 0;
        let base = tables(0.125);
        let edit = [base[0].clone(), Arc::new(vec![0.5; 4])];
        for extent in [[129, 7], [257, 15]] {
            let mut scene = library.schedule_with(extent, &[(0, 4.)]).unwrap();
            let owners = Arc::strong_count(&base[1]);
            let held = bind(&mut scene, [4., 0.], &base);
            // One immutable snapshot. No additional copy per CPU page until
            // a memory destination actually requests this frame.
            assert_eq!(Arc::strong_count(&base[1]), owners + 1);
            let tick = bind(&mut scene, [4., 1.], &base);
            let changed = bind(&mut scene, [4., 1.], &edit);
            // Test the first fallback with the scheduler still live as well
            // as a retained submission that outlives the scheduler.
            if extent == [257, 15] {
                drop(scene);
            }
            for (scene, expected) in [
                (&held, 0.125),
                (&tick, 0.375),
                (&changed, 0.75),
                (&held, 0.125),
            ] {
                let Scene::Packed(frame) = scene else {
                    panic!()
                };
                if frame.present(&mut target) {
                    draws += 1;
                    continue;
                }
                // The same frame must be usable after a failed device probe,
                // even after newer arguments or a change in schedule lifetime.
                let pixels = render(scene, extent);
                assert_eq!(pixels[0].g(), (expected * 255.) as u8);
                assert!(pixels == render(&scene.clone(), extent));
            }
        }
        assert_eq!(requests(), before);
        draws
    }
}
