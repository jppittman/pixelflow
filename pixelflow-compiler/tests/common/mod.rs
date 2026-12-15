//! What several integration tests read the same way.
//!
//! Each test binary uses a subset, so an unused helper is not a defect here.
#![allow(dead_code)]

use pixelflow_core::{Kernel, Lattice};

/// The sample the values are read at: `X = 3`, `Y = 5`, so every binding in a
/// body has a distinct value.
pub const AT: (f32, f32) = (3.0, 5.0);

/// A kernel's value at [`AT`].
pub fn bake(k: &Kernel) -> f32 {
    Lattice::eval_at(k, AT.0, AT.1)
}

pub fn x() -> Kernel {
    Kernel::x()
}

pub fn y() -> Kernel {
    Kernel::y()
}

/// Compare the canonical expressions after linking call boundaries. The tables beside it say which argument each slot
/// binds, and two instances of one argument are two identities.
pub fn assert_same_program(written: &Kernel, built: &Kernel) {
    let (written, built) = (written.linked(), built.linked());
    assert_eq!(
        written.term().canonical().key,
        built.term().canonical().key,
        "written and built are different programs",
    );
}
