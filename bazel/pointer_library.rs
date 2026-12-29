//! Pointer programs for a set of related surfaces.
use pixelflow_core::lattice::manifold::archive::Loader;
use pixelflow_graphics::ui::{Picker, Surface};

/// Bind a surface to its build-time projection.
///
/// # Errors
/// Rejects an incompatible executable image.
///
/// # Panics
/// An unknown index, changed field or input layout requires a new build.
pub fn link(index: usize, surface: &Surface) -> Result<Picker, String> {
    static IMAGE: std::sync::OnceLock<Result<Image, String>> = std::sync::OnceLock::new();
    // SAFETY: the directory and executable are generated together by the
    // target linker. Each projection checks its own contract at binding.
    let image = IMAGE
        .get_or_init(|| unsafe { link_image() }.map_err(|error| error.to_string()))
        .as_ref()
        .map_err(Clone::clone)?;
    let resolve = |i, n| image.resolve(i, n);
    let layout = &include_bytes!("scene.bin")[OFFSETS[index]..OFFSETS[index + 1]];
    let mut loader = unsafe { Loader::new(layout, &[], &resolve) };
    let picker = surface.link_pointers(COUNT, &mut loader);
    loader.finish();
    Ok(picker)
}
