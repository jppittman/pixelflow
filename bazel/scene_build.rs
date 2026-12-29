//! Pass the declared output path to the scene compiler.
use pixelflow_graphics::render::scene::SceneField;
pub use pixelflow_graphics::render::scene::Geometry;
use std::{env, error::Error, path::PathBuf};

/// Bake the field into the outputs declared by `pixelflow_scene`.
/// Call once from the exporter binary's main function.
///
/// # Errors
/// Rejects missing outputs, unsupported fields and failed writes.
pub fn write<const N: usize>(
    field: SceneField<'_, N>,
    geometry: Geometry,
) -> Result<(), Box<dyn Error>> {
    let path = PathBuf::from(
        env::args_os()
            .nth(1)
            .ok_or("expected scene.rs output path")?,
    );
    if path.file_name() != Some("scene.rs".as_ref()) {
        return Err("expected scene.rs output path".into());
    }
    field.export(geometry, path.parent().ok_or("missing output directory")?)
}
