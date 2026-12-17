//! Run one sample per process, including compilation. "direct" is the
//! pre-experiment bake path. Both use the same lattice and bound table.
use pixelflow_core::{DiscreteManifold, Kernel, Lattice};
fn main() {
    let mut args = std::env::args().skip(1);
    let mode = args.next().expect("direct or auto");
    let width: usize = args.next().expect("width").parse().unwrap();
    let seed: Vec<f32> = (0..width).map(|i| (i % 19) as f32 - 9.).collect();
    let a = DiscreteManifold::new(seed.clone(), width, 1).kernel();
    let zero = Kernel::constant(0.);
    let k = Kernel::sum_over(width as u32, |i| {
        i.lt(&Kernel::x()).select(a.at(i, &zero), &zero)
    });
    let grid = Lattice::index(width);
    let t = std::time::Instant::now();
    let v = match mode.as_str() {
        "direct" => grid.collapse(&grid.compile(&k)),
        "auto" => grid.bake(&k),
        _ => panic!("expected direct or auto"),
    };
    let ms = t.elapsed().as_secs_f64() * 1e3;
    let mut acc = 0.;
    for (&observed, value) in v.buffer().iter().zip(seed) {
        assert_eq!(observed, acc);
        acc += value;
    }
    println!("{ms}");
}
