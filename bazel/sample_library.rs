//! A family of linked scalar passes.
use pixelflow_core::{Kernel, Lattice, Manifold, lattice::manifold::archive::Loader};

/// Restore build-time computations with this application's table slots.
///
/// # Errors
/// Rejects an incompatible executable image.
///
/// # Panics
/// A changed field, shape or argument layout requires a new build.
pub fn link(
    grid: &Lattice,
    fields: &[Kernel; PASSES],
) -> Result<[Manifold; PASSES], pixelflow_codegen::linker::LinkerError> {
    // SAFETY: the build generated this directory alongside the text. The
    // loader checks each submitted field and region before binding its code.
    unsafe {
        let image = link_image()?;
        let resolve = |i, n| image.resolve(i, n);
        Ok(Loader::new(include_bytes!("scene.bin"), &[], &resolve).samples(grid, fields))
    }
}
