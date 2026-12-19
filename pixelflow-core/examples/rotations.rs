//! Compare an ordinary lattice tabulation with a prepared product.
//! Only the oracle in field.rs uses scalar complex arithmetic.
#[path = "rotations/field.rs"]
mod field;
use field::{Rotation, check_rotation, input};
use pixelflow_core::{
    DiscreteParam, Kernel as K, Lattice,
    lattice::quotient::{ProductField, action::Weighted},
};
use std::{hint::black_box, sync::Arc, time::Instant};

fn main() {
    for n in [12, 35, 60, 64, 127, 256, 1024] {
        let p = DiscreteParam::new([n, 2]);
        let grid = Lattice::index2(n as usize, 2);
        let product = Weighted::new(p.nearest(), &K::x().mul(&K::y()), Rotation(n)).unwrap();
        let values = Arc::new(input(n as usize, 1));
        let args = [p.snapshot(values.clone())];
        let now = Instant::now();
        let direct = grid.compile(&product.direct(grid.extent));
        let direct_setup = now.elapsed();
        let now = Instant::now();
        let plan = grid.compile(&product).unwrap();
        let setup = now.elapsed();
        let mut times = [vec![], vec![]];
        for round in 0..12 {
            for step in 0..2 {
                let i = (step + round) % 2;
                let start = Instant::now();
                let result = black_box(if i == 0 {
                    grid.collapse(&direct.with_inputs(&args))
                } else {
                    plan.collapse(&args)
                });
                let elapsed = start.elapsed();
                if round == 0 {
                    check_rotation(&values, result.buffer(), n, -1.);
                } else {
                    times[i].push(elapsed);
                }
            }
        }
        let [a, b] = times.map(|mut samples| {
            samples.sort_unstable();
            samples[samples.len() / 2]
        });
        println!(
            "n={n} order={:?} setup={direct_setup:?}/{setup:?} pull={a:?}/{b:?}",
            plan.radices()
        );
    }
}
