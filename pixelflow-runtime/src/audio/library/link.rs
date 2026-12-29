//! Audio programs and their sample clocks, generated together at build time.
use pixelflow_runtime::audio::AudioScene;

const DATA: &[u8] = include_bytes!("scene.bin");

/// Use the application's live bindings with this build's audio programs.
///
/// # Errors
/// Returns a linker error for an incompatible image.
pub fn link(scene: AudioScene) -> Result<AudioScene, pixelflow_codegen::linker::LinkerError> {
    // SAFETY: the build sealed these extracted fields and rate schedules
    // in the same invocation as the executable call directory.
    unsafe {
        let image = link_image()?;
        Ok(scene.with_library(&DATA[..FIELDS], RATES, image))
    }
}
