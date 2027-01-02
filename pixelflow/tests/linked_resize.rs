//! Exercise direct execution and composition of build-time artifacts.
use pixelflow::{IndexRange, Lattice};

#[test]
fn bind_and_resize_a_linked_kernel() {
    let field = pixelflow::platform_kernel!(linked_fixture::field);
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
    let field = pixelflow::platform_kernel!(linked_fixture::scalar);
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
    pixelflow::platform_kernel!(linked_fixture::coordinates);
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

#[test]
fn composed_arguments_survive_static_linking_and_resize() {
    let field = pixelflow::platform_kernel!(linked_fixture::moving);
    for [w, h] in [[3, 2], [37, 11], [1047, 1]] {
        let grid = Lattice::new([w, h]);
        let cpu = grid.compile(&field).unwrap();
        for values in [[3., 99., 7.], [9., 2., 1.]] {
            let mut block = cpu.block();
            assert!(block.snapshot([w, h], &values, &[]).is_empty());
            let mut out = vec![0u32; (w * h) as usize];
            let range = IndexRange::new(0, 0, w as usize, h as usize);
            Lattice::from_buffer(range, &mut out).collapse(&cpu.with_uniforms(&block));
            for (i, &word) in out.iter().enumerate() {
                let x = i as u32 % w;
                let y = i as u32 / w;
                assert_eq!(
                    word,
                    x + values[2] as u32 + 10 * (y + values[0] as u32) + w + 100 * h
                );
            }
            #[cfg(any(feature = "metal", target_arch = "wasm32"))]
            {
                let mut gpu = Lattice::new([w, h])
                    .on(pixelflow::PlatformGpu)
                    .compile(&field)
                    .unwrap();
                let mut block = gpu.block();
                assert!(block.snapshot([w, h], &values, &[]).is_empty());
                gpu.set_uniforms(&block);
                assert_eq!(gpu.collapse().unwrap(), out);
            }
        }
    }
}

#[test]
#[should_panic(expected = "undeclared scalar input")]
fn a_snapshot_cannot_omit_an_open_argument() {
    static GAIN: pixelflow::Parameter = pixelflow::Parameter {
        of: "shade",
        name: "gain",
        admits: pixelflow::Admits::Finite,
        stage: pixelflow::BindingStage::Frame,
    };
    let field = pixelflow::Kernel::x().mul(&pixelflow::Kernel::open(&GAIN));
    let _ = field.arguments(&[], [], &[]);
}

#[test]
fn compose_resident_definitions_at_schedule_time() {
    use pixelflow::Kernel;
    let a = pixelflow::platform_kernel!(linked_fixture::scalar);
    let b = pixelflow::platform_kernel!(linked_fixture::scalar);
    let sum = a.add(&b.at([Kernel::y(), Kernel::x()]));
    let grid = Lattice::new([7, 3]);
    let mut program = grid.compile(&sum);
    for [w, h] in [[7, 3], [11, 4]] {
        program.set_extent([w, h]).unwrap();
        let mut out = vec![0.; (w * h) as usize];
        let range = IndexRange::new(0, 0, w as usize, h as usize);
        Lattice::from_buffer(range, &mut out).collapse(&program);
        #[cfg(any(feature = "metal", target_arch = "wasm32"))]
        {
            let mut gpu = Lattice::new([w, h])
                .on(pixelflow::PlatformGpu)
                .compile(&sum)
                .unwrap();
            assert_eq!(gpu.collapse().unwrap(), out);
        }
        for (i, value) in out.into_iter().enumerate() {
            let [x, y] = [i as u32 % w, i as u32 / w];
            let sample = |n| if n == 0 { 3. } else { 19. };
            assert_eq!(value, sample(x) + sample(y) + (x + y) as f32);
        }
    }
}

#[test]
fn schedule_a_moving_import_after_swapping_axes() {
    use pixelflow::Kernel;
    let field = pixelflow::platform_kernel!(linked_fixture::moving);
    let placed = field.at([Kernel::y(), Kernel::x()]);
    let cpu = Lattice::new([3, 2]).compile(&placed).unwrap();
    let mut block = cpu.block();
    assert!(block.snapshot([3, 2], &[3., 99., 7.], &[]).is_empty());
    let mut out = [0u32; 6];
    Lattice::from_buffer(IndexRange::new(0, 0, 3, 2), &mut out[..])
        .collapse(&cpu.with_uniforms(&block));
    assert_eq!(out, [240, 250, 260, 241, 251, 261]);
}

#[test]
fn composed_imports_preserve_independent_snapshots_and_shared_placements() {
    use pixelflow::Kernel;
    let instance = || pixelflow::platform_kernel!(linked_fixture::moving).int().to_real();
    let a = instance();
    let b = instance();
    let sum = a.add(&b.by_ref()).add(&a.at([Kernel::y(), Kernel::x()]));
    let cpu = Lattice::new([3, 2]).compile(&sum);
    let mut block = cpu.block();
    assert!(block.snapshot([3, 2], &[3., 99., 7., 1., 87., 2.], &[]).is_empty());
    let mut out = [0.; 6];
    Lattice::from_buffer(IndexRange::new(0, 0, 3, 2), &mut out[..])
        .collapse(&cpu.with_uniforms(&block));
    assert_eq!(out, [695., 707., 719., 716., 728., 740.]);
}

#[test]
fn imported_derivative_observes_the_final_lattice_map_after_resize() {
    use pixelflow::Kernel;
    let field = pixelflow::platform_kernel!(linked_fixture::derivative);
    let x = Kernel::x();
    let y = Kernel::y();
    let mapped = field.at([x.add(&x).add(&y), y]);
    let mut program = Lattice::new([7, 3]).compile(&mapped);
    for [w, h] in [[7, 3], [11, 4]] {
        program.set_extent([w, h]).unwrap();
        let mut out = vec![0.; (w * h) as usize];
        let range = IndexRange::new(0, 0, w as usize, h as usize);
        Lattice::from_buffer(range, &mut out).collapse(&program);
        for (i, value) in out.into_iter().enumerate() {
            let x = (i as u32 % w) as f32;
            let y = (i as u32 / w) as f32;
            // d/dx (2x + y)² + y
            let expected = 8. * x + 5. * y;
            assert!((value - expected).abs() < 1e-5, "{x},{y}: {value} vs {expected}");
        }
    }
}
