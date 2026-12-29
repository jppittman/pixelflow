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
    // SAFETY: the build generated this directory alongside its text.
    let image = unsafe { link_image()? };
    Ok(restore(&image, 0, Sample { grid, fields }))
}

/// Link the selected variant without constructing any of its siblings.
///
/// # Errors
/// Rejects an incompatible image or missing variant.
///
/// # Panics
/// A changed field, shape or input layout requires a new build.
pub fn link_at(
    index: usize,
    grid: &Lattice,
    fields: &[Kernel; PASSES],
) -> Result<[Manifold; PASSES], String> {
    if index >= OFFSETS.len() - 1 {
        return Err("unknown sample variant".into());
    }
    static IMAGE: std::sync::OnceLock<Result<Image, String>> = std::sync::OnceLock::new();
    // SAFETY: the directory and the image are generated together.
    let image = IMAGE
        .get_or_init(|| unsafe { link_image() }.map_err(|e| e.to_string()))
        .as_ref()
        .map_err(Clone::clone)?;
    Ok(restore(image, index, Sample { grid, fields }))
}

fn restore(image: &Image, index: usize, sample: Sample<'_>) -> [Manifold; PASSES] {
    let resolve = |i, n| image.resolve(i, n);
    let layout = &include_bytes!("scene.bin")[OFFSETS[index]..OFFSETS[index + 1]];
    // SAFETY: this range and its ordered calls were sealed in the same build.
    unsafe { Loader::new(layout, &[], &resolve).samples(sample.grid, sample.fields) }
}
struct Sample<'a> {
    grid: &'a Lattice,
    fields: &'a [Kernel; PASSES],
}
