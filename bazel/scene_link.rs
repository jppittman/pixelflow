//! Runtime half of a scene library. The exporter appends the manifest.
use pixelflow_codegen::{aot, emit::StaticKernel};
use pixelflow_graphics::render::scene::SceneLibrary;

// Keep the original byte stream out of the runtime table dictionary.
// Each kernel has its own aligned executable page in the final binary.
const TEXT: &[u8] = include_bytes!("scene.text");
macro_rules! entry {
    ($offset:literal, $len:literal) => {{ pixelflow_codegen::__static_text!(TEXT.split_at($offset).1.first_chunk::<$len>().unwrap()) }};
}

/// Link once at startup. Retain the library across changes of loop bounds.
///
/// # Errors
/// Rejects a different native CPU tier before resolving any code.
pub fn link() -> Result<SceneLibrary<INPUTS>, &'static str> {
    if aot::host_slot() != SLOT {
        return Err("scene built for another CPU tier");
    }
    let (layout, tables) = include_bytes!("scene.bin").split_at(LAYOUT_LEN);
    // SAFETY: the trusted build wrote this layout, table dictionary and
    // ordered kernel text together. The CPU tier was checked above.
    Ok(unsafe {
        SceneLibrary::link([(EXTENT, layout)], tables, |index, count| {
            aot::resident(SLOT, CODE[index], count)
        })
    })
}
