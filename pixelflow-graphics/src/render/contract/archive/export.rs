//! Build the same closed programs that the scene loader consumes.
use super::{Archive, CpuField, Geometry, SceneLattice};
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

    /// Compile a fixed lattice with the same table declarations as an exported scene.
    ///
    /// # Errors
    /// Rejects ambiguous or missing tables and propagates scheduling errors.
    pub fn compile_with_inputs(
        &self,
        lattice: &Lattice,
        inputs: &[DiscreteParam],
    ) -> Result<super::CpuScene<N>, Box<dyn Error>> {
        self.check_inputs(inputs)?;
        let mut scene = lattice.compile_scene_with(self.color, self.params, self.sampling)?;
        scene.inputs = inputs.to_vec();
        Ok(scene)
    }

    fn check_inputs(&self, inputs: &[DiscreteParam]) -> Result<(), Box<dyn Error>> {
        let kernel = super::cpu_scene_kernel(self.color);
        let signature = kernel.link_signature();
        let slots = &signature.expanded.buffers;
        let captured = |id| kernel.buffer_data().any(|(key, _)| key == id);
        for (i, input) in inputs.iter().enumerate() {
            if inputs[..i].contains(input) {
                return Err("duplicate scene table".into());
            }
            if !slots.iter().any(|d| input.matches(d) && !captured(d.id)) {
                return Err("unknown or captured scene table".into());
            }
        }
        if slots
            .iter()
            .any(|d| !captured(d.id) && !inputs.iter().any(|p| p.matches(d)))
        {
            return Err("missing scene table".into());
        }
        Ok(())
    }

    /// Export a scene with replaceable tables. The caller supplies their
    /// samples in this order to [super::CpuScene::bind_with_inputs].
    ///
    /// # Errors
    /// Propagates build errors and rejects missing or ambiguous table declarations.
    pub fn export_with_inputs(
        &self,
        geometry: Geometry,
        directory: &Path,
        inputs: &[DiscreteParam],
    ) -> Result<(), Box<dyn Error>> {
        if matches!(geometry, Geometry::Adaptive(_)) {
            self.check_inputs(inputs)?;
        }
        let ((extent, layout, attach, surface), tables, object) = Archive::object(|archive| {
            archive.set_inputs(inputs);
            let (extent, layout) = match geometry {
                Geometry::Fixed(size) => {
                    if size.contains(&0) {
                        return Err("empty scene".into());
                    }
                    let scene = self.compile_with_inputs(&Lattice::new(size), inputs)?;
                    (size, scene.archive(archive))
                }
                Geometry::Adaptive(view) => (view.size(), self.bake(view, archive)?),
            };

            let (attach, surface) = super::surface::prepare(self, geometry, archive)?;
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
