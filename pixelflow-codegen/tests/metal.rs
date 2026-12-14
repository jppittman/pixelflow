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
        .select(&slope.add(&offset.kernel()), &y);
    let sum = Kernel::sum_over(97, |i| x.add(i).min(&y));
    for kernel in [field, sum] {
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
