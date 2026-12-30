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
