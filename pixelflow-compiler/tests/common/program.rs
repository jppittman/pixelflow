//! Two kernels read as programs.
//!
//! Equal keys say nothing about captured data or default values, and unequal
//! ones do not mean the expressions differ algebraically.

use pixelflow_core::Kernel;

/// Compare the canonical expressions after linking call boundaries. The
/// tables beside the key say which argument each slot binds, and two instances of one argument are two identities.
pub fn assert_same_program(written: &Kernel, built: &Kernel) {
    let (written, built) = (written.linked(), built.linked());
    assert_eq!(
        written.term().canonical().key,
        built.term().canonical().key,
        "written and built are different programs",
    );
}
