#![cfg(all(feature = "metal", target_os = "macos"))]
use pixelflow_codegen::{jit_cache, metal::Program};
use pixelflow_ir::{Kernel, LatticeShape, Uniform};

#[test]
fn metal_matches_cpu_at_each_point_after_rebinding() {
    let shape = LatticeShape::new([37, 11]);
    let offset = Uniform::new(3.);
    let x = Kernel::x();
    let y = Kernel::y();
    let slope = x.mul(&x).dx();
    let field = x
        .gt(&y)
        .and(&x.lt(&Kernel::constant(26.)))
        .select(slope.add(&offset.kernel()), &y);
    let sum = Kernel::sum_over(97, |i| x.add(i).min(&y));
    let minimum = Kernel::min_over(17, |i| x.sub(i).abs());
    let inside = Kernel::any_over(9, |i| x.lt(i)).select(&x, &y);
    for kernel in [field, sum, minimum, inside] {
        let cpu = jit_cache::compile(&kernel, shape).unwrap();
        let mut gpu = Program::compile(&kernel, shape).unwrap();
        let mut address = None;
        for value in [3., -5.] {
            if !cpu.uniforms.is_empty() {
                gpu.set(offset, value).unwrap();
            }
            let origin = [0f32; 2];
            let args = [value];
            let context = [args.as_ptr(), origin.as_ptr()];
            let mut expected = vec![0f32; 37 * 11];
            // SAFETY: neither kernel reads a table, at most one uniform
            // precedes the origin, and output covers the compiled grid.
            unsafe { cpu.kernel.call(context.as_ptr(), expected.as_mut_ptr(), 37) }
            let actual = gpu.collapse().unwrap();
            assert_eq!(*address.get_or_insert(actual.as_ptr()), actual.as_ptr());
            for (i, (a, b)) in actual.iter().zip(expected).enumerate() {
                assert_eq!(*a, b, "sample {i}")
            }
        }
    }
}

#[test]
fn refuses_a_mask_as_a_real_output() {
    let mask = Kernel::x().gt(&Kernel::y());
    let Err(error) = Program::compile(&mask, LatticeShape::new([2, 2])) else {
        panic!("accepted a mask as real")
    };
    assert!(error.to_string().contains("expected Real"), "{error}");
}

#[test]
fn pixel_runs_preserve_coordinates_and_caller_uniforms() {
    let offset = Uniform::new(3.);
    let x = Kernel::x();
    let y = Kernel::y();
    let cell = y.mul(&Kernel::constant(0.125)).floor();
    let field = cell
        .mul(&Kernel::constant(100.))
        .add(&offset.kernel())
        .add(&x)
        .add(&y)
        .trunc_to_int()
        .into_kernel();
    for height in [24, 23] {
        let mut gpu = Program::pixels(&field, LatticeShape::new([37, height])).unwrap();
        assert_eq!(gpu.tile(), (height == 24).then_some([37, 8]));
        for v in [3u32, 17] {
            gpu.set(offset, v as f32).unwrap();
            let pixels = gpu.collapse().unwrap();
            for y in 0..height {
                for x in 0..37 {
                    assert_eq!(pixels[(y * 37 + x) as usize], (y / 8) * 100 + v + x + y + 1);
                }
            }
        }
    }
}

#[test]
fn vertical_runs_require_a_matching_y_partition() {
    let shape = LatticeShape::new([40, 24]);
    for field in [
        Kernel::x().mul(&Kernel::constant(0.125)).floor(),
        Kernel::y().mul(&Kernel::constant(1. / 6.)).floor(),
    ] {
        let field = field.trunc_to_int().into_kernel();
        let gpu = Program::pixels(&field, shape).unwrap();
        assert_eq!(gpu.tile(), None);
    }
}

#[test]
fn an_open_argument_is_refused_by_name_until_it_is_set() {
    static POSE: pixelflow_ir::arena::Parameter = pixelflow_ir::arena::Parameter {
        of: "hero",
        name: "pose",
        admits: pixelflow_ir::arena::Admits::Finite,
    };
    let pose = Uniform::open(&POSE);
    let field = Kernel::x().add(&pose.kernel());
    let mut gpu = Program::compile(&field, LatticeShape::new([2, 1])).unwrap();
    let error = gpu.collapse().expect_err("nobody set pose").to_string();
    assert!(error.contains("`hero.pose`"), "{error}");
    gpu.set(pose, 0.).unwrap();
    assert_eq!(gpu.collapse().unwrap()[..2], [0., 1.]);
}
