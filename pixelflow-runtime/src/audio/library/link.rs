//! A linked mono signal with its device rate open.
use pixelflow_core::lattice::manifold::archive::Loader;
use pixelflow_runtime::audio::AudioScene;

/// Link the signal with the application's live starts and sampled windows.
///
/// # Errors
/// Returns a linker error for an incompatible image.
pub fn link(scene: AudioScene) -> Result<AudioScene, pixelflow_codegen::linker::LinkerError> {
    // SAFETY: the generated linker seals the manifest and call directory together.
    unsafe {
        let image = link_image()?;
        let resolve = |i, n| image.resolve(i, n);
        Ok(scene.with_library(Loader::new(include_bytes!("scene.bin"), &[], &resolve)))
    }
}
