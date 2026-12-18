//! Verify the contract seen by the WebGPU driver before allocating any GPU storage.
use pixelflow_core::{
    DiscreteManifold, DiscreteParam, Kernel as K, Lattice, Uniform,
    lattice::quotient::{ProductCost, web::WebGpu},
};

#[test]
fn shared_product_has_only_backward_edges_and_the_original_demand() {
    let n = 44_100;
    let p = DiscreteParam::new([n, 1]);
    let z = K::constant(0.);
    let k = K::sum_over(n, |i| i.le(&K::x()).select(p.nearest().at(i, &z), &z));
    let grid = Lattice::index(n as usize).on(WebGpu);
    let graph = grid.compute(&k, &[p]).unwrap();
    assert!(graph.radices.len() > 1);
    assert_eq!(graph.parameters, [[n, 1]]);
    assert!(graph.tables.is_empty());
    assert_eq!(graph.dispatches.last().unwrap().field.extent, [n, 1]);
    for (i, step) in graph.dispatches.iter().enumerate() {
        assert!(step.inputs.iter().all(|&input| input < i + 1));
        assert_eq!(step.inputs.len(), step.field.inputs.len());
        assert!(step.field.source.contains("@compute"));
    }
    struct Direct;
    impl ProductCost for Direct {
        fn direct(&self) -> Option<u64> {
            Some(0)
        }
        fn factor(&self, _: u32, _: u32, _: u32) -> u64 {
            1
        }
    }
    let one = grid.price_compute(&k, &[p], &Direct).unwrap();
    assert_eq!(one.dispatches.len(), 1);
    assert!(one.radices.is_empty());
}

#[test]
fn first_unused_slot_cannot_be_replaced_by_a_different_parameter() {
    let grid = Lattice::index2(37, 11).on(WebGpu);
    let p = DiscreteParam::new([37, 11]);
    let q = DiscreteParam::new([37, 11]);
    let c = DiscreteParam::new([37, 11]);
    let data = DiscreteManifold::new(vec![2.; 37 * 11], 37, 11).kernel();
    let u = Uniform::new(3.5);
    let k = p
        .nearest()
        .mul(&data)
        .sub(&q.nearest())
        .add(&K::x())
        .add(&K::y().mul(&K::constant(7.)))
        .add(&u.kernel());
    for wrong in [vec![], vec![q], vec![p, p], vec![q, c], vec![p, q, c]] {
        assert!(grid.compute(&k, &wrong).is_err());
    }
    let graph = grid.compute(&k, &[q, p]).unwrap();
    assert_eq!(graph.parameters, [[37, 11], [37, 11]]);
    assert_eq!(graph.tables.len(), 1);
    let job = &graph.dispatches[0];
    assert_eq!(job.field.defaults, [3.5]);
    assert_eq!(job.field.groups, [7, 1]);
    for (decl, slot) in job.field.inputs.iter().zip(&job.inputs) {
        let expected = if p.matches(decl) {
            1
        } else if q.matches(decl) {
            0
        } else {
            2
        };
        assert_eq!(expected, *slot);
    }
    let fixed = p.capture(k, vec![1.; 37 * 11].into());
    assert!(grid.compute(&fixed, &[p, q]).is_err());
    assert!(grid.compute(&fixed, &[q]).is_ok());
}

#[test]
fn dispatch_padding_and_large_rows_preserve_the_domain() {
    for n in [
        1,
        63,
        64,
        65,
        65535 * 64,
        65535 * 64 + 1,
        1 << 24,
        (1 << 24) + 1,
    ] {
        let graph = Lattice::index(n).on(WebGpu).compute(&K::x(), &[]).unwrap();
        let [x, y] = graph.dispatches[0].field.groups;
        assert!(x <= 65535 && y <= 65535);
        let padded = (x * y * 64) as usize;
        assert!(padded >= n && padded < n + 64 * y as usize);
    }
    for extent in [
        [1, 0],
        [0, 1],
        [1 << 22, 1 << 22],
        [(1 << 24) + 2, 1],
        [1, (1 << 24) + 2],
    ] {
        assert!(
            Lattice::new(extent)
                .on(WebGpu)
                .compute(&K::x(), &[])
                .is_err()
        );
    }
}
