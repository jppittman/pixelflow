//! Only symbol, ABI and machine images cross this boundary. A compiler
//! invocation at runtime would need a source body the application lacks.
use pixelflow::{IndexRange, Lattice};

#[test]
fn bind_and_resize_a_body_free_kernel() {
    let field = linked_fixture::field!();
    let [offset] = field.discrete_inputs()[..] else {
        panic!("expected one discrete input")
    };
    let mut cpu = Lattice::new([37, 11]).compile(&field).unwrap();
    #[cfg(any(feature = "metal", target_arch = "wasm32"))]
    let mut gpu = Lattice::new([37, 11])
        .on(pixelflow::PlatformGpu)
        .compile(&field)
        .unwrap();
    for [w, h] in [[37, 11], [64, 16], [1, 1], [1047, 5]] {
        let inputs = [offset.snapshot(std::sync::Arc::new(vec![3., w as f32]))];
        cpu.set_inputs(&inputs);
        let mut args = cpu.block();
        args.set_declared([7.]).unwrap();
        cpu.set_uniforms(&args);
        cpu.set_extent([w, h]).unwrap();
        let mut out = vec![0u32; (w * h) as usize];
        let range = IndexRange::new(0, 0, w as usize, h as usize);
        Lattice::from_buffer(range, &mut out).collapse(&cpu);
        for (i, word) in out.iter().enumerate() {
            assert_eq!(
                *word,
                i as u32 % w + (i as u32 / w) * 11 + 7 + if i as u32 % w == 0 { 3 } else { w }
            );
        }
        #[cfg(any(feature = "metal", target_arch = "wasm32"))]
        {
            gpu.set_inputs(&inputs).unwrap();
            let mut args = gpu.block();
            args.set_declared([7.]).unwrap();
            gpu.set_uniforms(&args);
            gpu.set_extent([w, h]).unwrap();
            assert_eq!(gpu.collapse().unwrap(), out);
        }
    }
}

#[test]
fn bind_and_resize_a_captured_scalar() {
    let field = linked_fixture::scalar!();
    assert!(field.discrete_inputs().is_empty());
    let mut cpu = Lattice::new([2, 1]).compile(&field);
    #[cfg(any(feature = "metal", target_arch = "wasm32"))]
    let mut gpu = Lattice::new([2, 1])
        .on(pixelflow::PlatformGpu)
        .compile(&field)
        .unwrap();
    for [w, h] in [[3, 7], [1, 1], [1043, 3]] {
        cpu.set_extent([w, h]).unwrap();
        let mut out = vec![0.; (w * h) as usize];
        Lattice::from_buffer(IndexRange::new(0, 0, w as usize, h as usize), &mut out)
            .collapse(&cpu);
        for (i, &v) in out.iter().enumerate() {
            assert_eq!(
                v,
                (i as u32 / w) as f32 + if i as u32 % w == 0 { 3. } else { 19. }
            );
        }
        #[cfg(any(feature = "metal", target_arch = "wasm32"))]
        {
            gpu.set_extent([w, h]).unwrap();
            assert_eq!(gpu.collapse().unwrap(), out);
        }
    }
}

#[path = "support/record.rs"]
mod record;

#[test]
fn bind_and_resize_a_linked_record() {
    linked_fixture::coordinates!();
    let field = record::field();
    for [w, h] in [[1, 1], [37, 21], [1025, 7]] {
        let grid = Lattice::new([w, h]);
        let program = grid.compile(&field);
        let table = grid.collapse(&program);
        for (k, name) in ["x", "y", "alias"].into_iter().enumerate() {
            let plane = table.project(pixelflow::RecordField::new(k));
            for (i, &v) in plane.buffer().iter().enumerate() {
                let i = i as u32;
                assert_eq!(
                    v,
                    if name == "y" {
                        (i / w) as f32
                    } else {
                        (i % w + 43) as f32
                    }
                );
            }
        }
    }
}
