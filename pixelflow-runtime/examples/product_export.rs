//! Compile a single real field on the host for browser validation.
use pixelflow_core::{DiscreteParam, Kernel as K, Lattice, lattice::quotient::web::WebGpu};
use std::{env, fs, path::Path};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = env::args().skip(1);
    let dir = args.next().expect("output directory");
    let n: u32 = args.next().expect("width").parse()?;
    if args.next().is_some() || !(2..=1 << 24).contains(&n) {
        return Err("expected output directory and a width in 2..=16777216".into());
    }
    let p = DiscreteParam::new([n, 1]);
    let z = K::constant(0.);
    let k = K::sum_over(n, |i| i.le(&K::x()).select(p.nearest().at(i, &z), &z));
    let graph = Lattice::index(n as usize).on(WebGpu).compute(&k, &[p])?;
    println!("{n} {:?}", graph.radices);
    let dir = Path::new(&dir);
    pixelflow_runtime::platform::export::compute(dir, &graph)?;
    for (name, bytes) in [
        ("gpu.js", include_str!("../web/gpu.js")),
        ("compute.js", include_str!("../web/compute.js")),
        ("index.html", include_str!("../web/compute.test.html")),
    ] {
        fs::write(dir.join(name), bytes)?;
    }
    Ok(())
}
