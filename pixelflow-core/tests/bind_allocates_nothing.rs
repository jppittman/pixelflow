//! CLAUDE.md: "Zero allocations — no per-frame heap allocation." `bind` and
//! `collapse_rows` are the per-frame steps (the cell grid binds four
//! manifolds a frame), so they must allocate nothing — with or without
//! uniforms. Counted with a wrapping global allocator; this binary holds
//! nothing else, so the count is this test's alone.

#![cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use pixelflow_core::{DiscreteManifold, Kernel, Manifold, PlaneRegion, Uniform};
use pixelflow_ir::arena::BufferIdentity;

struct Counting;

static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);

// SAFETY: forwards every call to `System` unchanged; the counter is the only
// addition and touches no allocator state.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

fn allocations_during(f: impl FnOnce()) -> usize {
    let before = ALLOCATIONS.load(Ordering::Relaxed);
    f();
    ALLOCATIONS.load(Ordering::Relaxed) - before
}

/// `gather(buf, x) · scale + cx`, over one buffer and (optionally) two
/// uniforms — the terminal's shape and a moving scene's, in one kernel.
fn kernel(buffer: BufferIdentity, with_uniforms: bool) -> Kernel {
    let read = DiscreteManifold::kernel_for(buffer, 4, 1).at(Kernel::x(), Kernel::constant(0.0));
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
        let buffer = BufferIdentity::mint();
        let program = Manifold::compile(&kernel(buffer, with_uniforms), [4, 2]);
        let data = Arc::new(vec![1.0f32, 2.0, 3.0, 4.0]);
        let mut out = vec![0.0f32; 8];
        let block = program.block();
        // Warm anything lazy (nothing is expected to be), then count.
        program
            .bind(&[(buffer, Arc::clone(&data))])
            .with_uniforms(&block)
            .collapse_rows(PlaneRegion::rows(4, 0, 2), &mut out, 4);
        let allocations = allocations_during(|| {
            let bound = program
                .bind(&[(buffer, Arc::clone(&data))])
                .with_uniforms(&block);
            bound.collapse_rows(PlaneRegion::rows(4, 0, 2), &mut out, 4);
        });
        assert_eq!(
            allocations, 0,
            "bind + with_uniforms + collapse allocated (uniforms: {with_uniforms})"
        );
        assert_eq!(&out[..4], &[2.5, 4.5, 6.5, 8.5]);
    }
    closed_tables_allocate_nothing();
    setting_a_sole_holders_block_allocates_nothing();
    rebinding_a_sole_holders_block_by_position_allocates_nothing();

    let bound = Manifold::compile_regions(&Kernel::x(), [512, 1], [[257, 1]]).bind(&[]);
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
    let buffer = BufferIdentity::mint();
    let cx = Uniform::new(0.5);
    let k = DiscreteManifold::kernel_for(buffer, 4, 1)
        .at(Kernel::x(), Kernel::constant(0.0))
        .add(&cx.kernel());
    let program = Manifold::compile(&k, [4, 1]);
    let mut block = program.block();
    let data = Arc::new(vec![1.0f32; 4]);
    let mut out = vec![0.0f32; 4];
    // First set copies out of the manifold's shared defaults; after that the
    // block is the sole holder between frames.
    block.set(cx, 1.0).expect("argument");
    for frame in 0..3 {
        let allocations = allocations_during(|| {
            block.set(cx, frame as f32).expect("argument");
            program
                .bind(&[(buffer, Arc::clone(&data))])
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
    let buffer = BufferIdentity::mint();
    let (scale, offset) = (Uniform::new(1.0), Uniform::new(0.0));
    let k = DiscreteManifold::kernel_for(buffer, 4, 1)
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
                .bind(&[(buffer, Arc::clone(&data))])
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

    block.set(gain, 1.).unwrap();
    let mut out = [0.; 51];
    for n in 1..=3 {
        assert_eq!(
            allocations_during(|| {
                block.set(gain, n as f32).unwrap();
                program.bind(&[]).with_uniforms(&block).collapse_rows(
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
