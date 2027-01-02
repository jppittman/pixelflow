//! A sampled product preserves the schema of the source record.
use super::DiscreteManifold;
pub use crate::ir::record::{Record,RecordField,RecordKernel};
pub(crate) use crate::ir::record::Product;

/// The tabulated record. Each distinct field is an ordinary scalar plane.
pub type RecordTable<R> = Product<R, DiscreteManifold>;

impl From<&DiscreteManifold> for crate::Kernel {
    fn from(plane:&DiscreteManifold)->Self {plane.kernel()}
}
