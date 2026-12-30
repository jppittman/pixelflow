//! The same extracted signal serves every sink. The clock and starts are
//! ordinary inputs, so linking a library needs no rate directory or fallback.
use super::{AudioScene, BLOCK_SAMPLES, Kernel, Lattice, Manifold};
use pixelflow_core::lattice::manifold::archive::{Archive, Loader};
use std::{
    fs,
    io::{self, Write},
    path::Path,
};

#[derive(Clone)]
pub(super) enum Source {
    Live,
    Extracted(&'static [u8]),
    Linked(Manifold),
}

impl Source {
    pub(super) fn program(&self, signal: &Kernel) -> Manifold {
        let image = match self {
            Self::Live => None,
            Self::Extracted(bytes) => Some(*bytes),
            Self::Linked(program) => return program.clone(),
        };
        Lattice::compile_row(signal, BLOCK_SAMPLES as u32, image)
    }
}

impl AudioScene {
    /// Prepare the signal once with the device rate open.
    ///
    /// # Errors
    /// Propagates file and target linker errors.
    pub fn export_library(&self, directory: &Path) -> io::Result<()> {
        let (layout, tables, object) = Archive::object(|archive| {
            archive.row(&self.signal, BLOCK_SAMPLES as u32);
            Ok::<_, io::Error>(archive.take_layout())
        })?;
        assert!(
            Loader::tables(&tables).is_empty(),
            "signal tables must stay open"
        );
        fs::write(directory.join("scene.bin"), layout)?;
        let mut source = fs::File::create(directory.join("scene.rs"))?;
        source.write_all(include_bytes!("library/link.rs"))?;
        object.write(source, directory)
    }

    /// Attach code from the generated linker to this scene's own starts and samples.
    #[doc(hidden)]
    #[must_use]
    pub fn with_library(mut self, loader: Loader<'_>) -> Self {
        self.source = Source::Linked(loader.row(&self.signal, BLOCK_SAMPLES as u32));
        self
    }
}
