//! Host side of the native PixelFlow scene rule.
use pixelflow_core::{Lattice, lattice::manifold::archive::Archive};
use pixelflow_graphics::render::scene::{CpuField, SceneLattice, Viewport};
use std::{env, error::Error, fs, io::Write, path::PathBuf};

/// Which loop bounds are known to the build.
pub enum Geometry {
    /// Compile the exact lattice, including its choice of materializations.
    Fixed([u32; 2]),
    /// Keep the viewport and fold counts open for scheduling.
    Adaptive(Viewport),
}

/// Bake the field into the output pair declared by `pixelflow_scene`.
/// Call once from the exporter binary's main function.
///
/// # Errors
/// Rejects missing outputs, unsupported fields and failed writes.
pub fn write<const N: usize>(
    field: CpuField<'_, N>,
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
    let mut archive = Archive::default();
    let (extent, layout) = match geometry {
        Geometry::Fixed(size) => {
            if size.contains(&0) {
                return Err("empty scene".into());
            }
            let scene =
                Lattice::new(size).compile_scene_with(field.color, field.params, field.sampling)?;
            (size, scene.archive(&mut archive))
        }
        Geometry::Adaptive(view) => {
            let (Viewport::Pixels(size) | Viewport::Fit(size)) = view;
            (size, field.bake(view, &mut archive)?)
        }
    };
    let (tables, text) = archive.finish();
    let mut image = fs::File::create(path.with_extension("bin"))?;
    image.write_all(&layout)?;
    image.write_all(&tables)?;
    let mut source = fs::File::create(&path)?;
    source.write_all(include_bytes!("scene_link.rs"))?;
    writeln!(
        source,
        r#"
#[cfg(not(all(target_os = "{os}", target_arch = "{arch}")))]
mod incompatible_target {{
    compile_error!("scene exporter must run on the target platform");
}}

const INPUTS: usize = {N};
const EXTENT: [u32; 2] = {extent:?};
const SLOT: usize = {slot};
const LAYOUT_LEN: usize = {layout};
static CODE: &[StaticKernel] = &["#,
        os = env::consts::OS,
        arch = env::consts::ARCH,
        slot = pixelflow_codegen::aot::host_slot(),
        layout = layout.len(),
    )?;
    let mut executable = fs::File::create(path.with_extension("text"))?;
    let mut offset = 0;
    for kernel in text {
        executable.write_all(&kernel)?;
        writeln!(source, "    entry!({offset}, {}),", kernel.len())?;
        offset += kernel.len();
    }
    writeln!(source, "];")?;
    Ok(())
}
