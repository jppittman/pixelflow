use pixelflow_core::{DiscreteParam, IndexRange, Kernel as K, Lattice};
use std::{sync::Arc, time::Instant};
fn main() {
    for n in [
        17usize, 128, 512, 1024, 2048, 4096, 8192, 16384, 65536, 262144,
    ] {
        let p = DiscreteParam::new([n as u32, 1]);
        let y = K::constant(0.);
        let x = K::x();
        let k = K::sum_over(n as u32, |i| i.lt(&x).select(p.nearest().at(i, &y), &y));
        let t = Instant::now();
        let plan = Lattice::new([u32::try_from(n).unwrap(), 1])
            .prepare_product(&k)
            .unwrap()
            .expect("factor");
        let prep = t.elapsed();
        let values: Vec<_> = (0..n).map(|i| (i % 13) as f32 - 6.).collect();
        let mut total = 0.;
        let expected: Vec<_> = values
            .iter()
            .map(|v| {
                let a = total;
                total += v;
                a
            })
            .collect();
        let args = [p.snapshot(Arc::new(values))];
        let mut times = vec![];
        for _ in 0..11 {
            let start = Instant::now();
            let out = plan.collapse(&args);
            times.push(start.elapsed().as_secs_f64() * 1e6);
            assert_eq!(out.buffer(), expected);
        }
        times.sort_by(f64::total_cmp);
        let mut direct = vec![];
        if n <= 16384 {
            let original = pixelflow_core::Lattice::new([n as u32, 1])
                .compile(&k)
                .with_inputs(&args);
            let mut dst = vec![0.; n];
            for _ in 0..5 {
                let t = Instant::now();
                Lattice::from_buffer(IndexRange::new(0, 0, n, 1), &mut dst).collapse(&original);
                direct.push(t.elapsed().as_secs_f64() * 1e6);
                assert_eq!(dst, expected);
            }
            direct.sort_by(f64::total_cmp);
        }
        println!(
            "{n} {} stages {} points prep={prep:?} factored={:.2}us direct={:?}us",
            plan.stages(),
            plan.points(),
            times[5],
            direct.get(2)
        );
    }
}
