extern crate proc_macro;
use pixelflow::{__private::aot::Targets, Kernel, Lattice, Uniform};

#[proc_macro]
pub fn field(input: proc_macro::TokenStream) -> proc_macro::TokenStream {
    assert!(input.is_empty());
    let x = Kernel::x();
    let y = Kernel::y().mul(&Kernel::constant(11.));
    let offset = pixelflow::DiscreteParam::new([2, 1]);
    let field = x
        .add(&y)
        .add(&offset.nearest())
        .add(&Uniform::new(2.).kernel())
        .trunc_to_int();
    Lattice::new([32, 16])
        .on(Targets)
        .compile(&field)
        .expect("compile build-time fixture")
        .static_kernel()
        .into()
}

#[proc_macro]
pub fn scalar(input: proc_macro::TokenStream) -> proc_macro::TokenStream {
    assert!(input.is_empty());
    let plane = pixelflow::DiscreteParam::new([2, 1]);
    let field = plane
        .capture(plane.nearest(), std::sync::Arc::from([3., 19.]))
        .add(&Kernel::y());
    Lattice::new([10, 10])
        .on(Targets)
        .compile(&field)
        .expect("compile captured scalar")
        .static_kernel()
        .into()
}

mod record;
#[proc_macro]
pub fn coordinates(input: proc_macro::TokenStream) -> proc_macro::TokenStream {
    assert!(input.is_empty());
    let fields = Lattice::new([32, 16])
        .on(Targets)
        .compile(&record::field())
        .expect("compile record");
    assert_eq!(fields.len(), 2);
    pixelflow::__private::aot::Artifact::static_units(&fields).into()
}
