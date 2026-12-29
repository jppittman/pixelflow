//! Keep this test alone in its process. Compiler counters are global.
use pixelflow_graphics::render::{
    Frame,
    color::PlatformPixel,
    scene::{CpuScene, SceneProgram},
};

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

fn draw(program: &mut CpuScene<2>, size: [u32; 2], args: [f32; 2]) -> Vec<PlatformPixel> {
    let mut frame = Frame::new(size[0], size[1]);
    program.bind(args).render(&mut frame, 2);
    frame.as_slice().to_vec()
}

#[test]
fn link_resize_change_count_and_animate_without_compiling() {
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
