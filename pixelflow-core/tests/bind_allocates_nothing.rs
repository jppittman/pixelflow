//! A single test binary counts allocations during CPU argument updates
//! and collapse. Setup, compilation and overlapping frames are separate.
#![cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]

use std::sync::Arc;

use pixelflow_core::DiscreteParam;
use pixelflow_core::{DiscreteManifold, Kernel, Manifold, PlaneRegion, Uniform};

#[path = "support/allocations.rs"]
mod allocations;
use allocations::allocations_during;

/// `gather(buf, x) · scale + cx`, over one buffer and (optionally) two
/// uniforms — the terminal's shape and a moving scene's, in one kernel.
fn kernel(buffer: DiscreteParam, with_uniforms: bool) -> Kernel {
    let read = buffer.nearest().at(Kernel::x(), Kernel::constant(0.0));
    if with_uniforms {
        read.mul(&Uniform::new(2.0).kernel())
            .add(&Uniform::new(0.5).kernel())
    } else {
        read.mul(&Kernel::constant(2.0)).add(&Kernel::constant(0.5))
    }
}

#[test]
fn binding_and_collapsing_allocate_nothing_per_frame() {
    for with_uniforms in [false, true] {
        let buffer = DiscreteParam::new([4, 1]);
        let program = Manifold::compile(&kernel(buffer, with_uniforms), [4, 2]);
        let data = Arc::new(vec![1.0f32, 2.0, 3.0, 4.0]);
        let mut out = vec![0.0f32; 8];
        let block = program.block();
        // Warm anything lazy (nothing is expected to be), then count.
        program
            .with_inputs(&[buffer.snapshot(Arc::clone(&data))])
            .with_uniforms(&block)
            .collapse_rows(PlaneRegion::rows(4, 0, 2), &mut out, 4);
        let allocations = allocations_during(|| {
            let bound = program
                .with_inputs(&[buffer.snapshot(Arc::clone(&data))])
                .with_uniforms(&block);
            bound.collapse_rows(PlaneRegion::rows(4, 0, 2), &mut out, 4);
        });
        assert_eq!(
            allocations, 0,
            "discrete application + uniform update + collapse allocated (uniforms: {with_uniforms})"
        );
        assert_eq!(&out[..4], &[2.5, 4.5, 6.5, 8.5]);
    }
    cold_and_resident_planes_allocate_nothing();
    closed_tables_allocate_nothing();
    mixed_tables_reuse_their_directory();
    setting_a_sole_holders_block_allocates_nothing();
    rebinding_a_sole_holders_block_by_position_allocates_nothing();

    let bound = Manifold::compile_regions(&Kernel::x(), [512, 1], [[257, 1]]);
    let mut block = [0.; 257];
    let region = pixelflow_core::IndexRange::new(17, 0, 257, 1);
    assert_eq!(
        allocations_during(|| bound.collapse_rows(region.into(), &mut block, 257)),
        0
    );
    assert_eq!(block[256], 273.);
}

/// Setting a value while no frame holds the previous ones writes in place:
/// a consumer that drops last frame's bound manifold first allocates nothing
/// per frame. (Setting while a frame still holds them copies — that is the
/// price of two frames in flight, paid once per set, never per stripe.)
///
/// Called from the one `#[test]` above rather than being one itself: the
/// counter is process-global, and two tests in one binary would count each
/// other's compiles.
fn setting_a_sole_holders_block_allocates_nothing() {
    let buffer = DiscreteParam::new([4, 1]);
    let cx = Uniform::new(0.5);
    let k = buffer
        .nearest()
        .at(Kernel::x(), Kernel::constant(0.0))
        .add(&cx.kernel());
    let program = Manifold::compile(&k, [4, 1]);
    let mut block = program.block();
    let data = Arc::new(vec![1.0f32; 4]);
    let mut out = vec![0.0f32; 4];
    for frame in 0..3 {
        let allocations = allocations_during(|| {
            block.set(cx, frame as f32).expect("argument");
            program
                .with_inputs(&[buffer.snapshot(Arc::clone(&data))])
                .with_uniforms(&block)
                .collapse_rows(PlaneRegion::rows(4, 0, 1), &mut out, 4);
        });
        assert_eq!(allocations, 0, "frame {frame} allocated");
        assert_eq!(out, [1.0 + frame as f32; 4]);
    }
}

/// The per-call path of a program compiled once (a `kernel!` entry's `Args`,
/// docs/language/2026-09-25-the-language-is-kernel.md §1.4): every declared
/// argument set by position into a block the caller keeps, which allocates
/// nothing once the block is the sole holder of its values — one call per
/// cell per frame is the shape a text frame takes.
fn rebinding_a_sole_holders_block_by_position_allocates_nothing() {
    let buffer = DiscreteParam::new([4, 1]);
    let (scale, offset) = (Uniform::new(1.0), Uniform::new(0.0));
    let k = buffer
        .nearest()
        .at(Kernel::x(), Kernel::constant(0.0))
        .mul(&scale.kernel())
        .add(&offset.kernel());
    let program = Manifold::compile(&k, [4, 1]);
    let mut block = program.block();
    let data = Arc::new(vec![1.0f32; 4]);
    let mut out = vec![0.0f32; 4];
    block.set_declared([1.0, 0.0]).expect("scale and offset");
    for call in 0..3 {
        let allocations = allocations_during(|| {
            block
                .set_declared([2.0, call as f32])
                .expect("scale and offset");
            program
                .with_inputs(&[buffer.snapshot(Arc::clone(&data))])
                .with_uniforms(&block)
                .collapse_rows(PlaneRegion::rows(4, 0, 1), &mut out, 4);
        });
        assert_eq!(allocations, 0, "call {call} allocated");
        assert_eq!(out, [2.0 + call as f32; 4]);
    }
}

fn closed_tables_allocate_nothing() {
    let gain = Uniform::new(1.);
    let field = (1..=16)
        .map(|n| {
            DiscreteManifold::new(vec![n as f32; 17 * 3], 17, 3)
                .bilinear()
                .kernel()
        })
        .reduce(|a, b| a.add(&b))
        .unwrap()
        .mul(&gain.kernel());
    let program = Manifold::compile(&field, [17, 3]);
    drop(field);
    let mut block = program.block();

    let mut out = [0.; 51];
    for n in 1..=3 {
        assert_eq!(
            allocations_during(|| {
                block.set(gain, n as f32).unwrap();
                program.with_uniforms(&block).collapse_rows(
                    PlaneRegion::rows(17, 0, 3),
                    &mut out,
                    17,
                );
            }),
            0
        );
        assert_eq!(out, [136. * n as f32; 51]);
    }
}

fn mixed_tables_reuse_their_directory() {
    let params = [(); 6].map(|_| DiscreteParam::new([4, 1]));
    let fixed = DiscreteManifold::new(vec![10.; 4], 4, 1).kernel();
    let field = params.iter().fold(fixed, |sum, p| sum.add(&p.nearest()));
    let mut program = Manifold::compile(&field, [4, 1]);
    let values = |n: f32| params.map(|p| p.snapshot(Arc::new(vec![n; 4])));
    let first = values(1.);
    let second = values(2.);
    program.set_inputs(&first);
    let old = program.clone();
    program.set_inputs(&second);
    let mut out = [0.; 4];
    old.collapse_rows(PlaneRegion::rows(4, 0, 1), &mut out, 4);
    assert_eq!(out, [16.; 4]);
    for (args, expected) in [(&second, 22.), (&first, 16.)] {
        assert_eq!(
            allocations_during(|| {
                program.set_inputs(args);
                program
                    .clone()
                    .collapse_rows(PlaneRegion::rows(4, 0, 1), &mut out, 4);
            }),
            0
        );
        assert_eq!(out, [expected; 4]);
    }
}

fn cold_and_resident_planes_allocate_nothing() {
    use pixelflow_core::lattice::materialize::{Automatic, Plan};
    let pose = Uniform::new(0.);
    let [x, y] = [Kernel::x(), Kernel::y()];
    let ink = (0..16).fold(x.mul(&y), |v, _| v.sin());
    let u = x.add(&pose.kernel());
    let crop = |v: &Kernel| v.sub(&Kernel::constant(4.)).abs().lt(&Kernel::constant(4.));
    let masked = crop(&u).and(&crop(&y)).select(ink.at(&u, &y), 0.);
    let field = pose.kernel().lt(&Kernel::constant(1.)).select(masked, 0.);
    let (open, plan) = Plan::repeated(
        &field,
        [8; 2],
        &[pose],
        Automatic {
            frames: 120.try_into().unwrap(),
        },
    )
    .unwrap();
    assert_eq!(plan.planes.len(), 1);
    // Exclude thread startup and teardown from the process-wide counter.
    // All workers demand the same cold tile and then read it again.
    let shared = plan.prepare();
    let parallel = Manifold::compile(&open, [8; 2]).with_cache(&shared);
    let rendezvous = std::sync::Barrier::new(5);
    let mut results = [[0.; 64]; 4];
    std::thread::scope(|scope| {
        for out in &mut results {
            let gate = &rendezvous;
            let frame = &parallel;
            scope.spawn(move || {
                gate.wait();
                for _ in 0..2 {
                    gate.wait();
                    frame.collapse_rows(PlaneRegion::rows(8, 0, 8), out, 8);
                    gate.wait();
                }
                gate.wait();
            });
        }
        rendezvous.wait();
        let counts = [(); 2].map(|_| {
            allocations_during(|| {
                rendezvous.wait();
                rendezvous.wait();
            })
        });
        rendezvous.wait();
        assert_eq!(counts, [0, 0], "concurrent cold and warm collapse");
    });
    assert_eq!(shared.samples(), (64, 64));
    assert!(results[0].iter().any(|&v| v != 0.));
    assert!(results.iter().all(|out| out == &results[0]));

    let cache = plan.prepare();
    let program = Manifold::compile(&open, [8; 2]).with_cache(&cache);
    let mut block = program.block();
    let mut out = [0.; 64];
    for (value, want) in [(2., 0), (0., 1), (0., 1), (2., 1)] {
        assert_eq!(
            allocations_during(|| {
                block.set(pose, value).unwrap();
                program.with_uniforms(&block).collapse_rows(
                    PlaneRegion::rows(8, 0, 8),
                    &mut out,
                    8,
                );
            }),
            0,
            "value {value} resident {}",
            cache.resident()
        );
        assert_eq!(cache.resident(), want);
        assert_eq!(out.iter().any(|&v| v != 0.), value < 1.);
    }
}
