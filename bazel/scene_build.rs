//! Pass the declared output path to the scene compiler.
use pixelflow_core::lattice::manifold::archive::Archive;
pub use pixelflow_core::lattice::manifold::archive::Samples;
pub use pixelflow_graphics::render::scene::Geometry;
use pixelflow_graphics::render::scene::SceneField;
use std::{
    env,
    error::Error,
    fs::File,
    io::{self, Write},
    path::{Path, PathBuf},
};

/// Bake the field into the outputs declared by `pixelflow_scene`.
/// Call once from the exporter binary's main function.
///
/// # Errors
/// Rejects missing outputs, unsupported fields and failed writes.
pub fn write<const N: usize>(
    field: SceneField<'_, N>,
    geometry: Geometry,
) -> Result<(), Box<dyn Error>> {
    write_with_inputs(field, geometry, &[])
}

/// Bake the field with discrete arguments in the order supplied at frame binding.
///
/// # Errors
/// Propagates invalid declarations, compilation errors and output errors.
pub fn write_with_inputs<const N: usize>(
    field: SceneField<'_, N>,
    geometry: Geometry,
    inputs: &[pixelflow_core::DiscreteParam],
) -> Result<(), Box<dyn Error>> {
    let path = PathBuf::from(
        env::args_os()
            .nth(1)
            .ok_or("expected scene.rs output path")?,
    );
    if path.file_name() != Some("scene.rs".as_ref()) {
        return Err("expected scene.rs output path".into());
    }
    field.export_with_inputs(
        geometry,
        path.parent().ok_or("missing output directory")?,
        inputs,
    )
}

/// Dispatch one output of `pixelflow_application` to the application builder.
/// Each program is built in its own directory for the consuming target.
///
/// # Errors
/// Reports malformed invocations or the application's build error.
pub fn run(
    build: impl FnOnce(&str, &std::path::Path) -> Result<(), Box<dyn Error>>,
) -> Result<(), Box<dyn Error>> {
    let mut args = env::args_os().skip(1);
    let path = PathBuf::from(args.next().ok_or("missing build output")?);
    let entry = args.next().ok_or("missing build entry")?;
    if args.next().is_some() {
        return Err("unexpected argument to scene builder".into());
    }
    let dir = if path.file_name() == Some("scene.rs".as_ref()) {
        path.parent().ok_or("missing scene directory")?
    } else {
        &path
    };
    build(entry.to_str().ok_or("invalid build entry")?, dir)
}

/// Build a family of pixel-centered scalar passes with late-bound tables.
///
/// # Errors
/// Propagates target linking and file errors.
pub fn pixels<const N: usize>(
    directory: &std::path::Path,
    grid: &pixelflow_core::Lattice,
    samples: Samples<N>,
) -> std::io::Result<()> {
    sample_library(directory, grid, [samples])
}

/// Seal related sample programs with one shared dictionary of executable
/// code. Entries are linked on first use with their own argument identities.
///
/// # Errors
/// Propagates target linking and file errors.
pub fn sample_library<const N: usize>(
    directory: &Path,
    grid: &pixelflow_core::Lattice,
    variants: impl IntoIterator<Item = Samples<N>>,
) -> io::Result<()> {
    library(
        directory,
        include_bytes!("sample_library.rs"),
        |archive, source, data| {
            writeln!(source, "const PASSES: usize = {N};")?;
            writeln!(source, "const OFFSETS: &[usize] = &[0,")?;
            let mut offset = 0;
            for samples in variants {
                archive.samples(grid, samples);
                let layout = archive.take_layout();
                data.write_all(&layout)?;
                offset += layout.len();
                writeln!(source, "{offset},")?;
            }
            writeln!(source, "];")
        },
    )
}

/// Compile one pointer projection per surface, sharing identical code.
/// The surfaces retain their own actions and their late-bound inputs.
///
/// # Errors
/// Propagates target linking and file errors.
pub fn pointers<'a>(
    directory: &Path,
    count: usize,
    surfaces: impl IntoIterator<Item = &'a pixelflow_graphics::ui::Surface>,
) -> io::Result<()> {
    library(
        directory,
        include_bytes!("pointer_library.rs"),
        |archive, source, data| {
            let mut offset = 0;
            writeln!(source, "const COUNT: usize = {count};")?;
            writeln!(source, "const OFFSETS: &[usize] = &[0,")?;
            for surface in surfaces {
                surface.export_pointers(count, archive);
                let layout = archive.take_layout();
                data.write_all(&layout)?;
                offset += layout.len();
                writeln!(source, "{offset},")?;
            }
            writeln!(source, "];")
        },
    )
}

fn library(
    directory: &Path,
    template: &[u8],
    record: impl FnOnce(&mut Archive, &mut File, &mut File) -> io::Result<()>,
) -> io::Result<()> {
    let mut source = File::create(directory.join("scene.rs"))?;
    let mut data = File::create(directory.join("scene.bin"))?;
    source.write_all(template)?;
    let ((), tables, object) = Archive::object(|archive| record(archive, &mut source, &mut data))?;
    assert!(
        pixelflow_core::lattice::manifold::archive::Loader::tables(&tables).is_empty(),
        "late-bound library captured static tables"
    );
    object.write(source, File::create(directory.join("scene.text"))?)
}
