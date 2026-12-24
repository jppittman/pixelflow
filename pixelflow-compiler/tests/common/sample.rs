//! A kernel read as one number.
//!
//! One sample cannot establish structural sharing, or agreement over the
//! domain. A test of either makes its own checks.

use pixelflow_core::{Kernel, Lattice};

/// The sample the values are read at: `X = 3`, `Y = 5`, so every binding in a
/// body has a distinct value.
pub const AT: (f32, f32) = (3.0, 5.0);

/// A kernel's value at [`AT`].
pub fn bake(k: &Kernel) -> f32 {
    Lattice::eval_at(k, AT.0, AT.1)
}
