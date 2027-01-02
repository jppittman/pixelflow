//! A single test binary counts allocations during CPU argument updates
//! and collapse. Setup, compilation and overlapping frames are separate.
#![cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]

use std::sync::Arc;

use pixelflow_core::DiscreteParam;
use pixelflow_core::{DiscreteManifold, IndexRange, Kernel, Lattice};

#[path = "support/allocations.rs"]
mod allocations;
use allocations::allocations_during;

/// `gather(buf, x) · scale + cx`, over one buffer.
fn kernel(buffer: DiscreteParam, scale: &Kernel, cx: &Kernel) -> Kernel {
    let read = buffer.nearest().at([Kernel::x(), Kernel::constant(0.0)]);
    read.mul(scale).add(cx)
}

#[test]
fn binding_and_collapsing_allocate_nothing_per_frame() {
    // The terminal's shape, and a moving scene's.
    let argument = |v| Kernel::input(v);
    for (label, lift) in [
        ("constants", &Kernel::constant as &dyn Fn(f32) -> Kernel),
        ("uniforms", &argument),
    ] {
        let buffer = DiscreteParam::new([4, 1]);
        let program = pixelflow_core::Lattice::new([4, 2]).compile(&kernel(buffer, &lift(2.0), &lift(0.5)));
        let data = Arc::new(vec![1.0f32, 2.0, 3.0, 4.0]);
        let mut out = vec![0.0f32; 8];
        let block = program.block();
        // Warm anything lazy (nothing is expected to be), then count.
        let bound = program
            .with_inputs(&[buffer.snapshot(Arc::clone(&data))])
            .with_uniforms(&block);
        Lattice::from_buffer(IndexRange::new(0, 0, 4, 2), &mut out).collapse(&bound);
        let allocations = allocations_during(|| {
            let bound = program
                .with_inputs(&[buffer.snapshot(Arc::clone(&data))])
                .with_uniforms(&block);
            Lattice::from_buffer(IndexRange::new(0, 0, 4, 2), &mut out).collapse(&bound);
        });
        assert_eq!(
            allocations, 0,
            "discrete application + uniform update + collapse allocated ({label})"
        );
        assert_eq!(&out[..4], &[2.5, 4.5, 6.5, 8.5]);
    }
    closed_tables_allocate_nothing();
    mixed_tables_reuse_their_directory();
    setting_a_sole_holders_block_allocates_nothing();
    rebinding_a_sole_holders_block_by_position_allocates_nothing();

    let ox = Kernel::input(0.0);
    let program = pixelflow_core::Lattice::new([512, 1]).compile(&Kernel::x().add(&ox.clone()));
    let mut ub = program.block();
    ub.set(&ox, 17.0).unwrap();
    let bound = program.with_uniforms(&ub);
    let mut block = [0.; 257];
    let region = IndexRange::new(0, 0, 257, 1);
    assert_eq!(
        allocations_during(|| Lattice::from_buffer(region, &mut block).collapse(&bound)),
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
    let cx = Kernel::input(0.5);
    let k = buffer
        .nearest()
        .at([Kernel::x(), Kernel::constant(0.0)])
        .add(&cx.clone());
    let program = pixelflow_core::Lattice::new([4, 1]).compile(&k);
    let mut block = program.block();
    let data = Arc::new(vec![1.0f32; 4]);
    let mut out = vec![0.0f32; 4];
    for frame in 0..3 {
        let allocations = allocations_during(|| {
            block.set(&cx, frame as f32).expect("argument");
            let bound = program
                .with_inputs(&[buffer.snapshot(Arc::clone(&data))])
                .with_uniforms(&block);
            Lattice::from_buffer(IndexRange::new(0, 0, 4, 1), &mut out).collapse(&bound);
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
    let (scale, offset) = (Kernel::input(1.0), Kernel::input(0.0));
    let k = buffer
        .nearest()
        .at([Kernel::x(), Kernel::constant(0.0)])
        .mul(&scale.clone())
        .add(&offset.clone());
    let program = pixelflow_core::Lattice::new([4, 1]).compile(&k);
    let mut block = program.block();
    let data = Arc::new(vec![1.0f32; 4]);
    let mut out = vec![0.0f32; 4];
    block.set_declared([1.0, 0.0]).expect("scale and offset");
    for call in 0..3 {
        let allocations = allocations_during(|| {
            block
                .set_declared([2.0, call as f32])
                .expect("scale and offset");
            let bound = program
                .with_inputs(&[buffer.snapshot(Arc::clone(&data))])
                .with_uniforms(&block);
            Lattice::from_buffer(IndexRange::new(0, 0, 4, 1), &mut out).collapse(&bound);
        });
        assert_eq!(allocations, 0, "call {call} allocated");
        assert_eq!(out, [2.0 + call as f32; 4]);
    }
}

fn closed_tables_allocate_nothing() {
    let gain = Kernel::input(1.);
    let field = (1..=16)
        .map(|n| {
            DiscreteManifold::new(vec![n as f32; 17 * 3], 17, 3)
                .bilinear()
                .kernel()
        })
        .reduce(|a, b| a.add(&b))
        .unwrap()
        .mul(&gain.clone());
    let program = pixelflow_core::Lattice::new([17, 3]).compile(&field);
    drop(field);
    let mut block = program.block();

    let mut out = [0.; 51];
    for n in 1..=3 {
        assert_eq!(
            allocations_during(|| {
                block.set(&gain, n as f32).unwrap();
                let bound = program.with_uniforms(&block);
                Lattice::from_buffer(IndexRange::new(0, 0, 17, 3), &mut out).collapse(&bound);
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
    let mut program = pixelflow_core::Lattice::new([4, 1]).compile(&field);
    let values = |n: f32| params.map(|p| p.snapshot(Arc::new(vec![n; 4])));
    let first = values(1.);
    let second = values(2.);
    program.set_inputs(&first);
    let old = program.clone();
    program.set_inputs(&second);
    let mut out = [0.; 4];
    Lattice::from_buffer(IndexRange::new(0, 0, 4, 1), &mut out).collapse(&old);
    assert_eq!(out, [16.; 4]);
    for (args, expected) in [(&second, 22.), (&first, 16.)] {
        assert_eq!(
            allocations_during(|| {
                program.set_inputs(args);
                Lattice::from_buffer(IndexRange::new(0, 0, 4, 1), &mut out)
                    .collapse(&program.clone());
            }),
            0
        );
        assert_eq!(out, [expected; 4]);
    }
}
