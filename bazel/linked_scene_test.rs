//! Keep this test alone in its process. Compiler counters are global.
use pixelflow_graphics::render::{
    Frame,
    color::PlatformPixel,
    scene::{CpuScene, Scene},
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

fn render(scene: &Scene, size: [u32; 2]) -> Vec<PlatformPixel> {
    let mut frame = Frame::new(size[0], size[1]);
    scene.render(&mut frame, 2);
    frame.as_slice().to_vec()
}

fn draw(program: &mut CpuScene<2>, size: [u32; 2], args: [f32; 2]) -> Vec<PlatformPixel> {
    render(&program.bind_with_inputs(args, &tables(0.125)), size)
}

#[cfg_attr(test, test)]
#[unsafe(no_mangle)]
pub extern "C" fn link_resize_change_count_and_animate_without_compiling() {
    let before = requests();
    let registry = pixelflow_codegen::linker::LinkRegistry::global();
    let installed = registry.len();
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
    for scene in [&mut original, &mut resized] {
        let held = scene.bind_with_inputs([2., 0.], &tables(0.125));
        let changed = scene.bind_with_inputs([2., 0.], &tables(0.5));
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
    pub extern "C" fn canvas_frames() -> u32 {
        let before = requests();
        let library = adaptive_scene::link().unwrap();
        let mut target = Surface::new();
        let mut draws = 0;
        let base = tables(0.125);
        let edit = [base[0].clone(), Arc::new(vec![0.5; 4])];
        for extent in [[129, 7], [257, 15]] {
            let schedule = || library.schedule_with(extent, &[(0, 4.)]).unwrap();
            let Scene::Packed(raster) = schedule().raster_only().bind_with_inputs([4., 0.], &base)
            else {
                panic!()
            };
            assert!(!raster.present(&mut target));
            let mut scene = schedule();
            let held = scene.bind_with_inputs([4., 0.], &base);
            let tick = scene.bind_with_inputs([4., 1.], &base);
            let changed = scene.bind_with_inputs([4., 1.], &edit);
            for scene in [&held, &tick, &changed, &held] {
                let Scene::Packed(frame) = scene else {
                    panic!()
                };
                draws += u32::from(frame.present(&mut target));
            }
        }
        assert_eq!(requests(), before);
        draws
    }
}
