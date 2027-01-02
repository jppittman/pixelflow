use pixelflow::{
    __private::ir::{ExprArena, OpKind},
    Record, RecordKernel,
};

#[derive(Clone, Copy)]
pub struct Coordinates;

impl Record for Coordinates {
    const FIELDS: &'static [&'static str] = &["x", "y", "alias"];
}

pub fn field() -> RecordKernel<Coordinates> {
    let mut a = ExprArena::new();
    let x = a.push_var(0);
    let y = a.push_var(1);
    let offset = a.push_const(43.);
    let x = a.push_binary(OpKind::Add, x, offset);
    RecordKernel::from_record(a, &[x, y, x])
}
