//! The native emitter owns the placement and target of its output.
use std::io::{self, Write};

/// Place each distinct program once, aligned by the platform's text macro.
/// Return the offset after the last program in the backing file.
pub(crate) fn place(
    kernels: Vec<Vec<u8>>,
    mut source: impl Write,
    mut text: impl Write,
) -> io::Result<usize> {
    writeln!(
        source,
        r#"
#[cfg(not(all(target_os = "{os}", target_arch = "{arch}")))]
mod incompatible_target {{
    compile_error!("exporter must run on the target platform");
}}
use pixelflow_codegen::emit::StaticKernel;
const SLOT: usize = {slot};
const TIER: pixelflow_codegen::linker::IsaTag = pixelflow_codegen::linker::IsaTag::{tier};
const TEXT: &[u8] = include_bytes!("scene.text");
static CODE: &[StaticKernel] = &["#,
        os = std::env::consts::OS,
        arch = std::env::consts::ARCH,
        slot = crate::aot::host_slot(),
        tier = match crate::isa::target().isa() {
            crate::isa::Isa::Neon => "Neon",
            crate::isa::Isa::Avx2 => "Avx2",
            crate::isa::Isa::Avx512 => "Avx512",
        }
    )?;
    let mut offset = 0;
    for kernel in kernels {
        text.write_all(&kernel)?;
        writeln!(
            source,
            "pixelflow_codegen::__static_text!(TEXT.split_at({offset}).1.first_chunk::<{}>().unwrap()),",
            kernel.len()
        )?;
        offset += kernel.len();
    }
    writeln!(source, "];")?;
    Ok(offset)
}
