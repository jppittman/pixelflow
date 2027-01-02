//! External field types own their value representation and literal conversions.
use pixelflow_compiler::kernel;
use pixelflow_core::{Kernel, Lattice};

#[derive(Clone)]
pub struct Pair(Kernel, Kernel);
impl From<u32> for Pair {
    fn from(n: u32) -> Self {
        Self((n as f32).into(), (-(n as f32)).into())
    }
}
impl From<f32> for Pair {
    fn from(v: f32) -> Self {
        Self(v.into(), v.into())
    }
}
impl Pair {
    fn at(&self, x: &Kernel, y: &Kernel) -> Self {
        Self(self.0.at([x, y]), self.1.at([x, y]))
    }

    fn select(&self, mask: &Kernel, other: &Self) -> Self {
        Self(
            mask.select(&self.0, &other.0),
            mask.select(&self.1, &other.1),
        )
    }
}

kernel! {
    fn choose(test:bool, a:Pair, b:Pair)->Pair {
        if test { a } else { b }
    }
    pub fn pair(x:f32) -> Pair { choose(x < 1., 7, 0.25) }
    pub fn pick(a:Pair,b:Pair)->Pair { (X < 2.).select(a,b) }
    pub fn place(a:Pair,b:Pair,u:f32)->Pair { pick(a,b).at(u, Y + 1.) }
    fn shifted(f:impl Fn(f32,f32)->f32,x:f32)->f32 { f(x+1.,0.) }
    pub fn scalar(f:impl Fn(f32,f32)->f32)->f32 { shifted(f,X)+shifted(0.5,X) }
}

#[test]
fn conversions_belong_to_the_result_type() {
    let Pair(x, y) = pair(Kernel::x());
    let lattice = Lattice::frame(2, 1);
    assert_eq!(lattice.bake(&x).buffer(), &[7., 0.25]);
    assert_eq!(lattice.bake(&y).buffer(), &[-7., 0.25]);
    assert_eq!(lattice.bake(&scalar(0.25)).buffer(), &[0.75, 0.75]);
}

#[test]
fn a_library_field_places_its_choice_and_channels_with_a_captured_table() {
    let grid = Lattice::index(4);
    let reversed = grid.bake(&Kernel::constant(3.).sub(&Kernel::x()));
    let field = place(Pair(Kernel::x(), Kernel::y()), 7, reversed.kernel());
    assert_eq!(grid.bake(&field.0).buffer(), &[7., 7., 1., 0.]);
    assert_eq!(grid.bake(&field.1).buffer(), &[-7., -7., 1., 1.]);
}
