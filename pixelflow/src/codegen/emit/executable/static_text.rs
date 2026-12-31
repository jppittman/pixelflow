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
use pixelflow::__private::emit::StaticKernel;
const SLOT: usize = {slot};
const TIER: pixelflow::linker::IsaTag = pixelflow::linker::IsaTag::{tier};
const TEXT: &[u8] = include_bytes!("scene.text");
static CODE: &[StaticKernel] = &["#,
        os = std::env::consts::OS,
        arch = std::env::consts::ARCH,
        slot = crate::codegen::aot::host_slot(),
        tier = match crate::codegen::isa::target().isa() {
            crate::codegen::isa::Isa::Neon => "Neon",
            crate::codegen::isa::Isa::Avx2 => "Avx2",
            crate::codegen::isa::Isa::Avx512 => "Avx512",
        }
    )?;
    let mut offset = 0;
    for kernel in kernels {
        text.write_all(&kernel)?;
        writeln!(
            source,
            "pixelflow::__static_text!(TEXT.split_at({offset}).1.first_chunk::<{}>().unwrap()),",
            kernel.len()
        )?;
        offset += kernel.len();
    }
    writeln!(source, "];")?;
    Ok(offset)
}
