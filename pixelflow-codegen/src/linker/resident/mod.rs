//! Ordered private calls in a closed program. Text is shared by byte identity,
//! while a call keeps its own shape, contract and capture ABI.
use pixelflow_ir::Kernel;
use std::{
    fs,
    io::{self, Write},
    path::Path,
};

/// A binding at one site in a closed layout.
pub struct Call {
    text: usize,
    extent: [u32; 2],
    tables: usize,
    row: Option<Kernel>,
}

impl Call {
    /// Bind a row using the source kernel's expanded link signature.
    #[must_use]
    pub fn row(text: usize, extent: [u32; 2], kernel: &Kernel) -> Self {
        Self {
            text,
            extent,
            tables: kernel.link_signature().expanded.buffers.len(),
            row: Some(kernel.clone()),
        }
    }

    /// Bind a private traversal whose caller supplies an axis prefix.
    #[must_use]
    pub fn tile(text: usize, extent: [u32; 2], tables: usize) -> Self {
        Self {
            text,
            extent,
            tables,
            row: None,
        }
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
mod native;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub use native::Entry;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub use native::Image;

/// Calls retain their own ABI even when they share text.
pub struct Object {
    calls: Vec<Call>,
    text: Vec<Vec<u8>>,
}

impl Object {
    /// Version of the layout, surface payload and executable directory
    /// consumed together by a generated program.
    #[doc(hidden)]
    pub const FORMAT: u64 = 1;

    /// Finish a generated `scene.rs` after writing `scene.bin` in `directory`.
    /// Check both sibling files while compiling the library, before any
    /// static code is used and without scanning captures at startup.
    ///
    /// # Errors
    /// Propagates invalid call contracts and file errors.
    pub fn write(self, mut source: impl Write, directory: &Path) -> io::Result<()> {
        self.place(&mut source, fs::File::create(directory.join("scene.text"))?)?;
        writeln!(
            source,
            "const _: () = assert!(pixelflow_codegen::linker::resident::Object::FORMAT == {}, \"incompatible linked program format\");",
            Self::FORMAT,
        )?;
        for file in ["scene.bin", "scene.text"] {
            let digest = crate::fnv1a64(&fs::read(directory.join(file))?);
            writeln!(
                source,
                "pixelflow_compiler::__verify_artifact!({file:?}, {digest});"
            )?;
        }
        Ok(())
    }

    /// Seal calls and their build-local dictionary in layout order.
    #[must_use]
    pub fn new(calls: Vec<Call>, text: Vec<Vec<u8>>) -> Self {
        Self { calls, text }
    }
}

#[cfg(target_arch = "wasm32")]
mod wasm;
#[cfg(target_arch = "wasm32")]
pub use wasm::Image;
