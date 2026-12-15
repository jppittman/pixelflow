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
