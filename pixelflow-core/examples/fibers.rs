//! Measure a weighted finite sum before and after extraction. The scalar
//! reference below only verifies the outputs of the compiled lattice.
use pixelflow_core::{DiscreteManifold as D, Kernel as K, Lattice};
use pixelflow_ir::{LatticeShape, OpKind};
use pixelflow_search::runtime::optimize_runtime;
fn main() {
    for n in [4, 17, 64, 127] {
        let z = K::constant(0.);
        let x = K::x();
        let a = D::new((0..n).map(|i| (i % 7) as f32).collect(), n, 1).kernel();
        let b = D::new((0..n).map(|i| (i % 5) as f32).collect(), n, 1).kernel();
        let k = K::sum_over(n as u32, |i| {
            K::sum_over(n as u32, |j| {
                let s = i.add(j);
                s.le(&x)
                    .and(&s.ge(&x))
                    .select(a.at(i, &z).mul(&b.at(j, &z)), &z)
            })
        })
        .linked();
        let size = 2 * n + 1;
        let p = optimize_runtime(k.term(), LatticeShape::new([size as u32, 1])).unwrap();
        let ops = p.0.dag().iter().map(|node| node.kind()).collect::<Vec<_>>();
        let result = Lattice::index(size).bake(&k);
        for (t, &v) in result.buffer().iter().enumerate() {
            let expected: usize = (0..n)
                .filter(|&i| i <= t && t - i < n)
                .map(|i| (i % 7) * ((t - i) % 5))
                .sum();
            assert_eq!(v, expected as f32, "n={n} k={t}");
        }
        let mut dst = vec![0.; size];
        let program = pixelflow_core::Manifold::compile(&k, [size as u32, 1]);
        let start = std::time::Instant::now();
        for _ in 0..100 {
            Lattice::from_buffer(pixelflow_core::IndexRange::new(0, 0, size, 1), &mut dst)
                .collapse(&program);
        }
        assert_eq!(dst, result.buffer());
        println!(
            "n={n} nodes={} folds={} elapsed={:?}",
            ops.len(),
            ops.iter().filter(|o| **o == OpKind::Reduce).count(),
            start.elapsed()
        );
    }
}
