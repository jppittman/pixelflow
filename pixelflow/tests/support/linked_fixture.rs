extern crate proc_macro;
use pixelflow::{__private::aot::Platform, Kernel, Lattice};

#[proc_macro]
pub fn field(input: proc_macro::TokenStream) -> proc_macro::TokenStream {
    let (platform, input) = Platform::request(input.into());
    assert!(input.is_empty());
    let x = Kernel::x();
    let y = Kernel::y().mul(&Kernel::constant(11.));
    let offset = pixelflow::DiscreteParam::new([2, 1]);
    let field = x
        .add(&y)
        .add(&offset.nearest())
        .add(&Kernel::input(2.))
        .trunc_to_int();
    Lattice::new([32, 16])
        .on(platform)
        .compile(&field)
        .expect("compile build-time fixture")
        .static_kernel()
        .into()
}

#[proc_macro]
pub fn scalar(input: proc_macro::TokenStream) -> proc_macro::TokenStream {
    let (platform, input) = Platform::request(input.into());
    assert!(input.is_empty());
    let plane = pixelflow::DiscreteParam::new([2, 1]);
    let field = plane
        .capture(plane.nearest(), std::sync::Arc::from([3., 19.]))
        .add(&Kernel::y());
    Lattice::new([10, 10])
        .on(platform)
        .compile(&field)
        .expect("compile captured scalar")
        .static_kernel()
        .into()
}

mod record;
#[proc_macro]
pub fn coordinates(input: proc_macro::TokenStream) -> proc_macro::TokenStream {
    let (platform, input) = Platform::request(input.into());
    assert!(input.is_empty());
    let fields = Lattice::new([32, 16])
        .on(platform)
        .compile(&record::field())
        .expect("compile record");
    assert_eq!(fields.len(), 2);
    pixelflow::__private::aot::Artifact::static_units(&fields).into()
}

#[proc_macro]
pub fn moving(input: proc_macro::TokenStream) -> proc_macro::TokenStream {
    let (platform, input) = Platform::request(input.into());
    assert!(input.is_empty());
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
    let value = value.arguments(&[dy, unused, dx], [width, height], &[]);
    Lattice::new([32, 16])
        .on(platform)
        .compile(&value)
        .expect("compile moving coordinates")
        .static_kernel()
        .into()
}

#[proc_macro]
pub fn derivative(input: proc_macro::TokenStream) -> proc_macro::TokenStream {
    let (platform, input) = Platform::request(input.into());
    assert!(input.is_empty());
    let x = Kernel::x();
    let square = x.mul(&x).by_ref();
    let field = square.dx().by_ref().add(&Kernel::y());
    Lattice::new([32, 16])
        .on(platform)
        .compile(&field)
        .expect("compile nested derivative")
        .static_kernel()
        .into()
}
