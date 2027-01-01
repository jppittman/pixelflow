//! The same packed field and frame bindings on every lattice.
use pixelflow_core::{IndexRange, Kernel, Lattice, LatticeBackend, Manifold, Pixels, Uniform};

fn prepare<B: LatticeBackend>(grid: Lattice<B>) -> Manifold<B> {
    let offset = Uniform::new(3.);
    let field = Kernel::x()
        .add(&Kernel::y())
        .add(&offset.kernel())
        .trunc_to_int()
        .into_kernel();
    let mut compiled: Manifold<B> = grid.compile(&Pixels(&field)).unwrap();
    assert_eq!(compiled.extent(), grid.extent);
    assert_eq!(compiled.uniforms().len(), 1);
    let mut frame = compiled.block();
    frame.set(offset, 11.).unwrap();
    compiled.set_uniforms(&frame);
    frame.set(offset, 100.).unwrap();
    assert_eq!(compiled.block().get(offset).unwrap(), Some(11.));
    compiled
}

fn expected() -> Vec<u32> {
    (0..3)
        .flat_map(|y| (0..37).map(move |x| x + y + 12))
        .collect()
}

#[test]
fn packed_cpu_keeps_the_bound_snapshot() {
    let grid: Lattice = [37, 3].into();
    let field = prepare(grid);
    let mut pixels = vec![0u32; 37 * 3];
    Lattice::from_buffer(IndexRange::new(0, 0, 37, 3), &mut pixels).collapse(&field);
    assert_eq!(pixels, expected());
}

#[cfg(any(all(feature = "metal", target_os = "macos"), target_arch = "wasm32"))]
mod device {
    use super::*;
    use pixelflow_core::PlatformGpu;

    #[test]
    fn packed_gpu_keeps_the_bound_snapshot() {
        let grid: Lattice<PlatformGpu> = [37, 3].into();
        let mut field = prepare(grid);
        assert_eq!(field.collapse().unwrap(), expected());
    }
}

#[test]
fn packed_fields_reject_empty_extents() {
    assert!(Lattice::frame(0, 1).compile(&Pixels(&Kernel::x())).is_err());
}

#[test]
fn baking_packed_words_preserves_pixel_centers() {
    let field = Kernel::x()
        .add(&Kernel::y())
        .add(&Kernel::constant(11.))
        .trunc_to_int()
        .into_kernel();
    let grid: Lattice = [37, 3].into();
    assert_eq!(grid.bake(&Pixels(&field)).unwrap(), expected());
}

#[test]
#[should_panic(expected = "the block was laid out for a different program")]
fn rejects_an_unrelated_snapshot() {
    let grid: Lattice = [37, 3].into();
    let mut left = prepare(grid);
    let right = prepare(grid);
    left.set_uniforms(&right.block());
}
