//! The sprite plus HUD regression. Measure submission and the JIT call,
//! independently of window management and worker thread creation.
#![cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[path = "../../pixelflow-core/tests/support/allocations.rs"]
mod allocations;
use allocations::allocations_during;
use pixelflow_core::{DiscreteManifold, Lattice, PlaneRegion, Uniform};
use pixelflow_graphics::{
    render::{
        Pixel,
        color::PlatformPixel,
        scene::{Scene, SceneLattice, SceneProgram},
    },
    scene3d::Rgba,
};

#[test]
fn scene_submission_and_execution_without_allocations() {
    // The allocator counts across the entire process.
    animated_sprite_and_hud_share_resident_tables();
    switching_camera_schedules_keeps_snapshots_and_allocates_nothing();
}

fn animated_sprite_and_hud_share_resident_tables() {
    const W: usize = 17;
    let x = Uniform::new(0.);
    let u = pixelflow_core::Kernel::x().sub(&x.kernel());
    let plane = |value| {
        DiscreteManifold::new(vec![value; W * 2], W, 2)
            .bilinear()
            .kernel()
            .at(&u, pixelflow_core::Kernel::y())
    };
    let [r, g, b, a] = [1., 0., 0., 1.].map(plane);
    let hud =
        DiscreteManifold::new((0..W * 2).map(|n| f32::from(n % W == 0)).collect(), W, 2).kernel();
    let sprite = Rgba::new(r, g, b, 1.).mix(a, &Rgba::rgb(0));
    let mask = hud.at(&u, pixelflow_core::Kernel::y());
    let field = Rgba::rgb(0x0000ff).mix(mask, &sprite);
    let mut scene = Lattice::new([W as u32, 2])
        .compile_scene(&field, [x])
        .unwrap();
    drop(field);
    let [red, _, blue, alpha] = PlatformPixel::packed_shifts().unwrap();
    let mut words = [0u32; W * 2];

    for n in 0..3 {
        assert_eq!(
            allocations_during(|| {
                let Scene::Packed(frame) = scene.bind([n as f32]) else {
                    panic!("expected CPU scene")
                };
                frame.collapse_rows(PlaneRegion::rows(W, 0, 2), &mut words, W);
            }),
            0
        );
        for (i, word) in words.iter().enumerate() {
            let shift = if i % W <= n { blue } else { red };
            assert_eq!(*word, (255u32 << shift) | (255u32 << alpha));
        }
    }
}

fn switching_camera_schedules_keeps_snapshots_and_allocates_nothing() {
    use pixelflow_core::Kernel;
    use pixelflow_graphics::render::scene::compile_platform_packed;

    let extent = [17, 3];
    let offset = Uniform::new(0.);
    let light = Uniform::new(0.);
    let x = Kernel::x().sub(&offset.kernel());
    let xy = x.mul(&Kernel::y()).add(&x);
    let pattern = (0..12).fold(xy, |v, _| v.sin());
    let color = Rgba::new(pattern.add(&light.kernel()), light.kernel(), 0., 1.);
    let direct = compile_platform_packed(&color, extent);
    let mut scheduled = Lattice::new(extent)
        .compile_scene(&color, [light, offset])
        .unwrap();
    let rows = PlaneRegion::rows(17, 0, 3);
    for (level, dx) in [
        (0.25, 0.),
        (0.5, 0.125),
        (0.75, -1.),
        (0.5, 0.),
        (0.25, -0.),
    ] {
        let mut expected = [0u32; 51];
        let mut block = direct.block();
        block.set(offset, dx).unwrap();
        block.set(light, level).unwrap();
        direct
            .frame_with(&block)
            .collapse_rows(rows, &mut expected, 17);
        let mut actual = [0u32; 51];
        assert_eq!(
            allocations_during(|| {
                let Scene::Packed(frame) = scheduled.bind([level, dx]) else {
                    panic!("expected CPU scene")
                };
                frame.collapse_rows(rows, &mut actual, 17);
            }),
            0
        );
        for (a, b) in actual.into_iter().zip(expected) {
            assert!(
                a.to_ne_bytes()
                    .into_iter()
                    .zip(b.to_ne_bytes())
                    .all(|(x, y)| x.abs_diff(y) <= 1)
            );
        }
    }
    // Holding an older frame exercises copy-on-write separately from serial reuse.
    let saved = scheduled.bind([0.25, 0.]);
    let mut first = [0u32; 51];
    let Scene::Packed(snapshot) = saved else {
        panic!("expected CPU scene")
    };
    snapshot.collapse_rows(rows, &mut first, 17);
    drop(scheduled.bind([0.5, 0.125]));
    drop(scheduled.bind([0.75, 0.]));
    let mut replay = [0u32; 51];
    snapshot.collapse_rows(rows, &mut replay, 17);
    assert_eq!(first, replay);
}
