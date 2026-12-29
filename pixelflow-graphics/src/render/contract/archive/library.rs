//! A closed scene and its schedule, generated together at build time.
use pixelflow_graphics::render::scene::SceneLibrary;

/// Link once and retain the library across schedule changes.
///
/// # Errors
/// Returns a linker error if the image is incompatible.
pub fn link() -> Result<SceneLibrary<INPUTS>, pixelflow_codegen::linker::LinkerError> {
    let (layout, tables) = include_bytes!("scene.bin")[..CPU_LEN].split_at(LAYOUT_LEN);
    // SAFETY: the build sealed this layout and capture dictionary with
    // the exact ordered calls resolved below.
    unsafe {
        let image = link_image()?;
        let library =
            SceneLibrary::link([(EXTENT, layout)], tables, move |i, n| image.resolve(i, n));
        Ok(attach(library))
    }
}

/// Select a schedule from the process-wide linked library.
///
/// # Errors
/// Reports an incompatible image, unsupported extent or invalid loop bindings.
pub fn schedule(
    extent: [u32; 2],
) -> Result<pixelflow_graphics::render::scene::CpuScene<INPUTS>, String> {
    schedule_with(extent, &[])
}

/// Schedule for this extent and the values of the loop-bound inputs.
///
/// # Errors
/// As for [`schedule`]. Each bound must be supplied exactly once.
pub fn schedule_with(
    extent: [u32; 2],
    bounds: &[(usize, f32)],
) -> Result<pixelflow_graphics::render::scene::CpuScene<INPUTS>, String> {
    static LIBRARY: std::sync::OnceLock<Result<SceneLibrary<INPUTS>, String>> =
        std::sync::OnceLock::new();
    LIBRARY
        .get_or_init(|| link().map_err(|e| e.to_string()))
        .as_ref()
        .map_err(Clone::clone)?
        .schedule_with(extent, bounds)
}
