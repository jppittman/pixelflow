extern crate proc_macro;
use pixelflow::{kernel_author, Kernel, Lattice};

mod record;

kernel_author!(field, Lattice::new([32, 16]) => {
    let x = Kernel::x();
    let y = Kernel::y().mul(&Kernel::constant(11.));
    let offset = pixelflow::DiscreteParam::new([2, 1]);
    x
        .add(&y)
        .add(&offset.nearest())
        .add(&Kernel::input(2.))
        .trunc_to_int()
});

kernel_author!(scalar, Lattice::new([10, 10]) => {
    let plane = pixelflow::DiscreteParam::new([2, 1]);
    plane
        .capture(plane.nearest(), std::sync::Arc::from([3., 19.]))
        .add(&Kernel::y())
});

kernel_author!(coordinates, |lattice| {
    let fields = lattice(Lattice::new([32, 16]))
        .compile(&record::field())
        .expect("compile record");
    assert_eq!(fields.len(), 2);
    fields
});

kernel_author!(moving, Lattice::new([32, 16]) => {
    let [dx, unused, dy] = [1., 8., 2.].map(Kernel::input);
    let [width, height] = [32, 16].map(pixelflow::ScheduleParam::new);
    let x = Kernel::x();
    let y = Kernel::y();
    let value = x
        .add(&y.mul(&Kernel::input(10.)))
        .by_ref()
        .at([x.add(&dx), y.clone()])
        .at([x, y.add(&dy)])
        .add(&width.kernel())
        .add(&height.kernel().mul(&Kernel::constant(100.)))
        .trunc_to_int();
    value.arguments(&[dy, unused, dx], [width, height], &[])
});

kernel_author!(derivative, Lattice::new([32, 16]) => {
    let x = Kernel::x();
    let square = x.mul(&x).by_ref();
    square.dx().by_ref().add(&Kernel::y())
});
