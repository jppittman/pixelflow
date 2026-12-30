//! Each distinct SIMD module gets one worker cache key across all its calls.
use crate::{emit::CompiledKernel, linker::LinkerError};
use std::io::{self, Write};

/// Closed Wasm modules and the ordered call sites in their layout.
pub struct Image {
    modules: Vec<CompiledKernel>,
    calls: &'static [(usize, usize)],
}

impl Image {
    /// Bind the trusted build's dictionary to worker-local executable slots.
    ///
    /// # Errors
    /// Rejects invalid module ranges or missing entries.
    pub fn link(
        text: &'static [u8],
        lengths: &[usize],
        calls: &'static [(usize, usize)],
    ) -> Result<Self, LinkerError> {
        let invalid = LinkerError::InvalidNativeImpl("invalid resident module directory");
        let mut rest = text;
        let mut modules = Vec::with_capacity(lengths.len());
        for &len in lengths {
            let Some((bytes, tail)) = rest.split_at_checked(len) else {
                return Err(invalid);
            };
            if !bytes.starts_with(b"\0asm\x01\0\0\0") {
                return Err(invalid);
            }
            modules.push(CompiledKernel::new(bytes.into()));
            rest = tail;
        }
        if !rest.is_empty() || calls.iter().any(|&(i, _)| i >= modules.len()) {
            return Err(invalid);
        }
        Ok(Self { modules, calls })
    }

    /// Reuse the module identity when rescheduling.
    ///
    /// # Panics
    /// A mismatched private layout violates the exporter's ABI.
    pub fn resolve(&self, index: usize, tables: usize) -> CompiledKernel {
        let (module, expected) = self.calls[index];
        assert_eq!(tables, expected, "resident table ABI mismatch");
        self.modules[module].clone()
    }
}

impl super::Object {
    /// Write portable SIMD modules and their private call directory.
    ///
    /// # Errors
    /// Rejects invalid call contracts and propagates output errors.
    pub(super) fn place(self, mut source: impl Write, mut text: impl Write) -> io::Result<()> {
        let mut calls = Vec::new();
        for call in self.calls {
            if call.extent.contains(&0)
                || call
                    .row
                    .is_some_and(|k| k.link_signature().expanded.buffers.len() != call.tables)
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid scene call",
                ));
            }
            calls.push((call.text, call.tables));
        }
        let lengths: Vec<_> = self.text.iter().map(Vec::len).collect();
        for bytes in self.text {
            text.write_all(&bytes)?;
        }
        writeln!(
            source,
            r#"
use pixelflow_codegen::linker::resident::Image;
fn link_image() -> Result<Image, pixelflow_codegen::linker::LinkerError> {{
    Image::link(include_bytes!("scene.text"), &{lengths:?}, &{calls:?})
}}"#
        )
    }
}
