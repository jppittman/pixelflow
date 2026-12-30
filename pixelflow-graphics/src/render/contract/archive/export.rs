//! Build the same closed programs that the scene loader consumes.
use super::{Archive, CpuField, CpuScene, Geometry, Projection, Viewport};
use pixelflow_core::{DiscreteParam, Lattice};
use std::{error::Error, fs, io::Write, path::Path};

impl<const N: usize> CpuField<'_, N> {
    /// Write the Rust scene library and its two sibling data files.
    ///
    /// # Errors
    /// Propagates layout, compilation and output errors.
    pub fn export(&self, geometry: Geometry, directory: &Path) -> Result<(), Box<dyn Error>> {
        self.export_with_inputs(geometry, directory, &[])
    }

    /// Export a scene with replaceable tables. The caller supplies their
    /// snapshots using the identities returned by [super::SceneProgram::inputs].
    ///
    /// # Errors
    /// Propagates build errors and rejects missing or ambiguous table declarations.
    pub fn export_with_inputs(
        &self,
        geometry: Geometry,
        directory: &Path,
        inputs: &[DiscreteParam],
    ) -> Result<(), Box<dyn Error>> {
        let output = self.output();
        super::check_inputs(&output.words, inputs)?;
        let ((extent, layout, attach, surface), tables, object) = Archive::object(|archive| {
            archive.set_inputs(inputs);
            let (layout, projection) = match geometry {
                Geometry::Fixed(size) => {
                    if size.contains(&0) {
                        return Err("empty scene".into());
                    }
                    let scene =
                        CpuScene::compile_output(&Lattice::new(size), &output, inputs, None)?;
                    let projection = Projection {
                        words: output.words,
                        params: output.params.to_vec(),
                        view: Viewport::Pixels(size),
                    };
                    (scene.archive(archive), projection)
                }
                Geometry::Adaptive(view) => output.bake(view, archive, None)?,
            };
            let (attach, surface) = super::surface::prepare(&projection, archive)?;
            Ok::<_, Box<dyn Error>>((projection.view.size(), layout, attach, surface))
        })?;
        let path = directory.join("scene.rs");
        let mut image = fs::File::create(path.with_extension("bin"))?;
        image.write_all(&layout)?;
        image.write_all(&tables)?;
        let mut source = fs::File::create(&path)?;
        image.write_all(&surface)?;
        source.write_all(include_bytes!("library.rs"))?;
        writeln!(
            source,
            "fn attach(library: SceneLibrary<INPUTS>) -> SceneLibrary<INPUTS> {{ library{attach} }}"
        )?;
        writeln!(
            source,
            "const CPU_LEN: usize = {};",
            layout.len() + tables.len()
        )?;
        writeln!(source, "const INPUTS: usize = {N};")?;
        writeln!(source, "const EXTENT: [u32; 2] = {extent:?};")?;
        writeln!(source, "const LAYOUT_LEN: usize = {};", layout.len())?;
        drop(image);
        object.write(source, directory)?;
        Ok(())
    }
}
