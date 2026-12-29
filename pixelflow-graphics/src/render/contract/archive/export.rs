//! Build the same closed programs that the scene loader consumes.
use super::{Archive, CpuField, Geometry, SceneLattice};
use pixelflow_core::Lattice;
use std::{error::Error, fs, io::Write, path::Path};

impl<const N: usize> CpuField<'_, N> {
    /// Write the Rust scene library and its two sibling data files.
    ///
    /// # Errors
    /// Propagates layout, compilation and output errors.
    pub fn export(&self, geometry: Geometry, directory: &Path) -> Result<(), Box<dyn Error>> {
        let ((extent, layout, attach, surface), tables, object) = Archive::object(|archive| {
            let (extent, layout) = match geometry {
                Geometry::Fixed(size) => {
                    if size.contains(&0) {
                        return Err("empty scene".into());
                    }
                    let scene = Lattice::new(size).compile_scene_with(
                        self.color,
                        self.params,
                        self.sampling,
                    )?;
                    (size, scene.archive(archive))
                }
                Geometry::Adaptive(view) => (view.size(), self.bake(view, archive)?),
            };

            let mut surface = Vec::new();
            let attach = super::surface::prepare(self, geometry, archive, &mut surface)?;
            Ok::<_, Box<dyn Error>>((extent, layout, attach, surface))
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
        object.write(source, fs::File::create(path.with_extension("text"))?)?;
        Ok(())
    }
}
