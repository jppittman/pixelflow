use crate::lattice::quotient::Rates;

/// Relative compilation and tabulation prices for this raster target.
pub(crate) const PRODUCT_RATES: Rates = Rates::SIMD;

use super::{Expression, Lower};
use crate::{
    Kernel,
    codegen::aot::{Artifact, Driver, Linker, Output},
};
impl<T: Output, D: Driver> Lower<T, Expression> for Linker<D>
where
    crate::Cpu: Lower<T, Expression>,
{
    type Program = Result<Artifact, Box<dyn std::error::Error>>;
    type Table = <crate::Cpu as Lower<T, Expression>>::Table;
    fn lower(grid: &crate::Lattice<Self>, body: &Expression) -> Self::Program {
        grid.backend.emit(&Kernel::<T>::from_body(body.clone()))
    }
    fn evaluate(grid: &crate::Lattice<Self>, body: &Expression) -> Self::Table {
        <crate::Cpu as Lower<T, Expression>>::evaluate(&crate::Lattice::new(grid.extent), body)
    }
}
