//! Ordered private calls in a closed program. Text is shared by byte identity,
//! while a call keeps its own shape, contract and capture ABI.
use pixelflow_ir::Kernel;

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
