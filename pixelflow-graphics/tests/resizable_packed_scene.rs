//! A resizable packed scene compiles once and renders matching pixels across
//! arbitrary window resizes without recompiling.

use pixelflow_core::Kernel;
use pixelflow_graphics::{
    Frame,
    colors::Rgba,
    render::{
        color::PlatformPixel,
        psychedelic,
        scene::{Scene, compile_platform_packed, compile_platform_packed_resizable},
    },
};

#[test]
fn resizable_psychedelic_scene_matches_fixed_compile_across_resizes() {
    let width_u = Kernel::input(64.0);
    let height_u = Kernel::input(32.0);
    let time_u = Kernel::input(0.0);
    let color = Rgba::from(psychedelic::channels_for_viewport(
        [width_u.clone(), height_u.clone()],
        time_u.clone(),
    ));
    let resizable = compile_platform_packed_resizable(&color, 64);
    let mut block = resizable.block();

    for (w, h, t) in [
        (129u32, 7u32, 0.25f32),
        (64, 8, 1.0),
        (13, 17, 2.5),
        (191, 5, 3.75),
        (1, 1, 0.0),
    ] {
        block.set(&width_u, w as f32).unwrap();
        block.set(&height_u, h as f32).unwrap();
        block.set(&time_u, t).unwrap();
        let mut got = Frame::<PlatformPixel>::new(w, h);
        Scene::from(resizable.frame_with(&block)).render(&mut got);

        let ref_time = Kernel::input(t);
        let ref_color = Rgba::from(psychedelic::channels(w, h, ref_time.clone()));
        let fixed = compile_platform_packed(&ref_color, [w, h]);
        let mut ref_block = fixed.block();
        ref_block.set(&ref_time, t).unwrap();
        let mut want = Frame::<PlatformPixel>::new(w, h);
        Scene::from(fixed.frame_with(&ref_block)).render(&mut want);

        for (i, (a, b)) in got.data.iter().zip(want.data.iter()).enumerate() {
            let diff = |x: u8, y: u8| x.abs_diff(y);
            assert!(
                diff(a.r(), b.r()) <= 1
                    && diff(a.g(), b.g()) <= 1
                    && diff(a.b(), b.b()) <= 1
                    && diff(a.a(), b.a()) <= 1,
                "pixel {i} at {w}x{h} (t={t}): resizable={a:?} vs fixed={b:?}"
            );
        }
    }
}
